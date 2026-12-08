"""Parameterized SPICE netlist generator and ngspice environment detector."""

from __future__ import annotations

import math
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


COMMON_NGSPICE_PATHS = [
    r"D:\ngspice-45.2_64\Spice64\bin\ngspice_con.exe",
    r"C:\Spice64\bin\ngspice_con.exe",
    r"C:\Program Files\Spice64\bin\ngspice_con.exe",
]


def detect_ngspice() -> dict[str, Any]:
    """Detect local batch ngspice executable and return version info."""
    candidates: list[str] = []
    env_bin = os.environ.get("NGSPICE_BIN")
    if env_bin:
        candidates.append(env_bin)
    for name in ("ngspice_con", "ngspice"):
        found = shutil.which(name)
        if found:
            candidates.append(found)
    candidates.extend(COMMON_NGSPICE_PATHS)

    seen: set[str] = set()
    for exe in candidates:
        norm = str(Path(exe))
        if norm in seen or not Path(norm).exists():
            continue
        seen.add(norm)
        try:
            proc = subprocess.run(
                [norm, "--version"],
                capture_output=True,
                text=True,
                timeout=10,
                encoding="utf-8",
                errors="replace",
            )
            if proc.returncode == 0:
                lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
                ver_line = next((ln for ln in lines if "ngspice" in ln.lower()), lines[0] if lines else "ngspice")
                return {
                    "available": True,
                    "executable": norm,
                    "version": ver_line,
                }
        except Exception:
            continue

    return {
        "available": False,
        "executable": None,
        "version": None,
        "setup_hint": (
            "Install ngspice (Windows: winget install ngspice or extract Spice64) "
            "and ensure ngspice_con.exe is on PATH or NGSPICE_BIN."
        ),
    }


@dataclass
class AfeCircuitParams:
    """Complete physical parameters for op-amp AFE + SAR ADC / capacitive load SPICE netlists."""

    name: str = "AFE_Default"
    # Op-amp macromodel parameters
    opamp_part: str = "LMV358IDR"
    opamp_lcsc: str = "C7972"
    opamp_footprint: str = "SOIC-8"
    gbw_hz: float = 1.0e6
    rout_ohm: float = 120.0
    slew_rate_vus: float = 0.5
    iout_limit_ma: float = 5.0
    a0_dc: float = 1.0e5
    fp2_ratio: float = 2.2
    vcc: float = 5.0
    vee: float = -5.0

    # Optional input anti-aliasing RC stage
    r_in_aa_ohm: float | None = None
    c_in_aa_f: float | None = None

    # Closed-loop gain network
    target_gain: float = 10.0
    unity_gain: bool = False
    rg_ohm: float = 2000.0
    rf_ohm: float = 18000.0
    c_fb_f: float | None = None

    # Isolation / charge-bucket / cable load stage
    r_iso_ohm: float = 0.01
    c_filt_f: float | None = None
    c_load_f: float | None = None

    # SAR ADC switched-capacitor dynamic load
    adc_enabled: bool = True
    vref: float = 3.3
    adc_bits: int = 12
    sample_rate_hz: float = 100e3
    acq_time_s: float = 1.0e-6
    c_sh_f: float = 15e-12
    r_sw_ohm: float = 200.0
    vin_dc: float = 0.25
    n_cycles: int = 10

    # Step transient mode (for capacitive stability / cable ringing tests)
    step_test: bool = False
    v_step_low: float = 1.0
    v_step_high: float = 2.0
    t_step_delay: float = 2.0e-6
    t_step_stop: float = 25.0e-6

    # Optional component metadata emitted as * @COMP lines for guardrail inspection
    bom_components: list[dict[str, str]] = field(default_factory=list)


def build_opamp_subckt(params: AfeCircuitParams) -> str:
    """Generate a convergent behavioral op-amp macromodel with finite GBW, SR, Rout, and Iout limit."""
    rp1 = 1.0e6
    fp1 = params.gbw_hz / params.a0_dc
    cp1 = 1.0 / (2.0 * math.pi * rp1 * fp1)
    imax = (params.slew_rate_vus * 1.0e6) * cp1
    gm = params.a0_dc / rp1
    vt = imax / gm

    fp2 = params.gbw_hz * params.fp2_ratio
    rp2 = 1.0e3
    cp2 = 1.0 / (2.0 * math.pi * rp2 * fp2)

    ilim = params.iout_limit_ma * 1.0e-3
    v_clamp_scale = max(0.05, params.rout_ohm * ilim)

    return "\n".join(
        [
            f"* Op-amp macromodel: {params.opamp_part} (GBW={params.gbw_hz/1e6:.2f}MHz, "
            f"Rout={params.rout_ohm:.1f}ohm, SR={params.slew_rate_vus:.2f}V/us, Ilim={params.iout_limit_ma:.2f}mA)",
            ".subckt OPAMP_AFE inp inn out vcc vee",
            "Rin inp inn 10Meg",
            f"Bgm 0 n1 I = {imax:.6e} * tanh((v(inp) - v(inn)) / {vt:.6e})",
            f"Rp1 n1 0 {rp1:.6e}",
            f"Cp1 n1 0 {cp1:.6e}",
            "Ebuf2 n2 0 n1 0 1",
            f"Rp2 n2 n3 {rp2:.6e}",
            f"Cp2 n3 0 {cp2:.6e}",
            "Bclamp n4 0 V = min(max(v(n3), v(vee)+0.05), v(vcc)-0.05)",
            f"Bout n4 out I = {ilim:.6e} * tanh((v(n4) - v(out)) / {v_clamp_scale:.6e})",
            ".ends OPAMP_AFE",
        ]
    )


def build_netlist(
    params: AfeCircuitParams,
    ac_data_path: str | Path,
    tran_data_path: str | Path,
) -> str:
    """Build complete dual-mode (.ac + .tran) ngspice netlist with wrdata outputs."""
    ac_posix = Path(ac_data_path).resolve().as_posix()
    tran_posix = Path(tran_data_path).resolve().as_posix()

    lines: list[str] = [f"* SenseGuard-Agent SPICE Netlist: {params.name}"]
    for comp in params.bom_components:
        des = comp.get("designator", "")
        fp = comp.get("footprint", "")
        lcsc = comp.get("lcsc", "")
        val = comp.get("value", "")
        lines.append(f"* @COMP designator={des} footprint={fp} lcsc={lcsc} value={val}")

    lines.append(build_opamp_subckt(params))
    lines.append(f"Vcc vcc 0 {params.vcc:.6g}")
    lines.append(f"Vee vee 0 {params.vee:.6g}")

    # Input source
    if params.step_test:
        lines.append(
            f"Vin vin 0 PULSE({params.v_step_low:.6g} {params.v_step_high:.6g} "
            f"{params.t_step_delay:.6e} 20n 20n {params.t_step_stop:.6e} {2*params.t_step_stop:.6e}) AC 1"
        )
    else:
        lines.append(f"Vin vin 0 {params.vin_dc:.6g} AC 1")

    # Optional input anti-aliasing RC filter
    if params.r_in_aa_ohm and params.r_in_aa_ohm > 0:
        lines.append(f"Rin_aa vin vin_f {params.r_in_aa_ohm:.6g}")
        if params.c_in_aa_f and params.c_in_aa_f > 0:
            lines.append(f"Cin_aa vin_f 0 {params.c_in_aa_f:.6e}")
        inp_node = "vin_f"
    else:
        inp_node = "vin"

    # Op-amp topology
    if params.unity_gain:
        lines.append(f"X1 {inp_node} opout opout vcc vee OPAMP_AFE")
    else:
        lines.append(f"X1 {inp_node} fb opout vcc vee OPAMP_AFE")
        lines.append(f"Rg fb 0 {params.rg_ohm:.6g}")
        lines.append(f"Rf opout fb {params.rf_ohm:.6g}")
        if params.c_fb_f and params.c_fb_f > 0:
            lines.append(f"Cfb opout fb {params.c_fb_f:.6e}")

    # Output isolation & charge bucket / capacitive load
    r_iso_val = max(0.01, float(params.r_iso_ohm))
    lines.append(f"Riso opout adc_in {r_iso_val:.6g}")
    if params.c_filt_f and params.c_filt_f > 0:
        lines.append(f"Cfilt adc_in 0 {params.c_filt_f:.6e}")
    if params.c_load_f and params.c_load_f > 0:
        lines.append(f"Cload adc_in 0 {params.c_load_f:.6e}")

    # SAR ADC switched-capacitor dynamic load
    if params.adc_enabled:
        t_s = 1.0 / params.sample_rate_hz
        t_rst_delay = t_s + params.acq_time_s + 1.0e-6
        t_rst_width = max(0.5e-6, min(2.0e-6, t_s - params.acq_time_s - 2.0e-6))
        t_stop = (params.n_cycles + 0.5) * t_s
        lines.extend(
            [
                f".model SW_ACQ sw(vt=0.5 vh=0.05 ron={params.r_sw_ohm:.6g} roff=1G)",
                ".model SW_RST sw(vt=0.5 vh=0.05 ron=50 roff=1G)",
                f"Vclk_acq clk_acq 0 PULSE(0 1 {t_s:.6e} 5n 5n {params.acq_time_s:.6e} {t_s:.6e})",
                f"Vclk_rst clk_rst 0 PULSE(0 1 {t_rst_delay:.6e} 5n 5n {t_rst_width:.6e} {t_s:.6e})",
                "S_acq adc_in v_csh clk_acq 0 SW_ACQ",
                "S_rst v_csh 0 clk_rst 0 SW_RST",
                f"Csh v_csh 0 {params.c_sh_f:.6e}",
                ".ic v(v_csh)=0",
            ]
        )
        tran_cmd = f"tran 5n {t_stop:.6e}"
        tran_vecs = "v(opout) v(adc_in) v(v_csh)"
    else:
        # Non-ADC capacitive stability test: keep v_csh node aliased via 1G dummy resistor if needed,
        # or write v(opout) and v(adc_in).
        tran_cmd = f"tran 10n {params.t_step_stop:.6e}"
        tran_vecs = "v(opout) v(adc_in)"

    lines.extend(
        [
            ".control",
            "set wr_singlescale",
            "set wr_vecnames",
            "ac dec 60 100 10Meg",
            f"wrdata {ac_posix} vdb(adc_in) vp(adc_in)",
            tran_cmd,
            f"wrdata {tran_posix} {tran_vecs}",
            "quit",
            ".endc",
            ".end",
        ]
    )
    return "\n".join(lines) + "\n"
