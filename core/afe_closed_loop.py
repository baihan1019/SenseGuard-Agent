"""Closed-loop AI healing solver for op-amp AFE + SAR ADC kickback & capacitive stability."""

from __future__ import annotations

import argparse
import copy
import json
import math
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from sim.afe_analyzer import SimulationAuditResult, SpecLimits, run_ngspice_simulation
from sim.netlist_builder import AfeCircuitParams

DEFAULT_LIB_PATH = Path(__file__).resolve().parent / "lcsc_library.json"


class LCSCLibrary:
    """Loader and component-selection engine backed by JLCEDA/LCSC basic parts."""

    def __init__(self, lib_path: str | Path = DEFAULT_LIB_PATH) -> None:
        self.lib_path = Path(lib_path)
        self.data = json.loads(self.lib_path.read_text(encoding="utf-8"))
        self.resistors: list[dict[str, Any]] = sorted(
            self.data["resistors_e96"], key=lambda x: float(x["value_ohm"])
        )
        self.capacitors: list[dict[str, Any]] = sorted(
            self.data["capacitors_c0g"], key=lambda x: float(x["value_f"])
        )
        self.opamps: list[dict[str, Any]] = list(self.data["opamps"])

    def select_e96_resistor(self, target_ohm: float, min_ohm: float = 0.0) -> dict[str, Any]:
        """Select closest E96 resistor >= min_ohm from the LCSC library."""
        pool = [r for r in self.resistors if float(r["value_ohm"]) >= min_ohm] or self.resistors
        return min(pool, key=lambda r: abs(float(r["value_ohm"]) - target_ohm))

    def select_e96_gain_pair(self, target_gain: float) -> tuple[dict[str, Any], dict[str, Any], float]:
        """Find (Rg, Rf) E96 pair in [1k..100k] minimizing non-inverting gain error."""
        pool = [r for r in self.resistors if 1000.0 <= float(r["value_ohm"]) <= 100000.0]
        best: tuple[dict[str, Any], dict[str, Any], float] | None = None
        best_err = float("inf")
        for rg in pool:
            for rf in pool:
                g = 1.0 + float(rf["value_ohm"]) / float(rg["value_ohm"])
                err = abs(g - target_gain) / max(target_gain, 1e-6)
                # Slight preference for moderate 2k..20k values when ties occur
                tie_bias = 1e-6 * abs(float(rg["value_ohm"]) - 2000.0)
                score = err + tie_bias
                if score < best_err:
                    best_err = score
                    best = (rg, rf, g)
        assert best is not None
        return best

    def select_c0g_capacitor(self, min_f: float, preferred_f: float | None = None) -> dict[str, Any]:
        """Select a C0G/NP0 dielectric capacitor >= min_f."""
        pool = [c for c in self.capacitors if float(c["value_f"]) >= min_f * 0.999]
        if not pool:
            return self.capacitors[-1]
        if preferred_f is not None:
            return min(pool, key=lambda c: abs(float(c["value_f"]) - preferred_f))
        return pool[0]

    def get_opamp(self, part_name: str) -> dict[str, Any] | None:
        for op in self.opamps:
            if op["part"].lower() == part_name.lower():
                return op
        return None

    def build_verified_bom(self, params: AfeCircuitParams) -> list[dict[str, Any]]:
        """Assemble a complete verified BOM with non-empty Footprint and LCSC C-code."""
        bom: list[dict[str, Any]] = []
        op_info = self.get_opamp(params.opamp_part)
        bom.append(
            {
                "designator": "U1",
                "comment": params.opamp_part,
                "value": params.opamp_part,
                "footprint": op_info["footprint"] if op_info else params.opamp_footprint,
                "lcsc": op_info["lcsc"] if op_info else params.opamp_lcsc,
                "basic_library": op_info["basic_library"] if op_info else True,
                "spec": f"GBW={params.gbw_hz/1e6:.1f}MHz, Rout={params.rout_ohm:.0f}R",
                "quantity": 1,
            }
        )

        if params.r_in_aa_ohm and params.r_in_aa_ohm > 0:
            r_in = self.select_e96_resistor(params.r_in_aa_ohm)
            bom.append(
                {
                    "designator": "R_AA",
                    "comment": r_in["part"],
                    "value": r_in["display"],
                    "footprint": r_in["footprint"],
                    "lcsc": r_in["lcsc"],
                    "basic_library": r_in["basic_library"],
                    "spec": f"E96 {r_in['tolerance']}",
                    "quantity": 1,
                }
            )
        if params.c_in_aa_f and params.c_in_aa_f > 0:
            c_in = self.select_c0g_capacitor(0.0, preferred_f=params.c_in_aa_f)
            bom.append(
                {
                    "designator": "C_AA",
                    "comment": c_in["part"],
                    "value": f"{c_in['display']} C0G",
                    "footprint": c_in["footprint"],
                    "lcsc": c_in["lcsc"],
                    "basic_library": c_in["basic_library"],
                    "spec": f"{c_in['dielectric']} {c_in['voltage']}",
                    "quantity": 1,
                }
            )

        if not params.unity_gain:
            rg = self.select_e96_resistor(params.rg_ohm)
            rf = self.select_e96_resistor(params.rf_ohm)
            bom.append(
                {
                    "designator": "RG",
                    "comment": rg["part"],
                    "value": rg["display"],
                    "footprint": rg["footprint"],
                    "lcsc": rg["lcsc"],
                    "basic_library": rg["basic_library"],
                    "spec": f"E96 {rg['tolerance']}",
                    "quantity": 1,
                }
            )
            bom.append(
                {
                    "designator": "RF",
                    "comment": rf["part"],
                    "value": rf["display"],
                    "footprint": rf["footprint"],
                    "lcsc": rf["lcsc"],
                    "basic_library": rf["basic_library"],
                    "spec": f"E96 {rf['tolerance']}",
                    "quantity": 1,
                }
            )
            if params.c_fb_f and params.c_fb_f > 0:
                cfb = self.select_c0g_capacitor(0.0, preferred_f=params.c_fb_f)
                bom.append(
                    {
                        "designator": "C_FB",
                        "comment": cfb["part"],
                        "value": f"{cfb['display']} C0G",
                        "footprint": cfb["footprint"],
                        "lcsc": cfb["lcsc"],
                        "basic_library": cfb["basic_library"],
                        "spec": f"{cfb['dielectric']} {cfb['voltage']}",
                        "quantity": 1,
                    }
                )

        if params.r_iso_ohm >= 1.0:
            r_iso = self.select_e96_resistor(params.r_iso_ohm)
            bom.append(
                {
                    "designator": "R_ISO",
                    "comment": r_iso["part"],
                    "value": r_iso["display"],
                    "footprint": r_iso["footprint"],
                    "lcsc": r_iso["lcsc"],
                    "basic_library": r_iso["basic_library"],
                    "spec": f"E96 {r_iso['tolerance']} Charge-Bucket Isolation",
                    "quantity": 1,
                }
            )

        if params.c_filt_f and params.c_filt_f > 0:
            c_filt = self.select_c0g_capacitor(0.0, preferred_f=params.c_filt_f)
            bom.append(
                {
                    "designator": "C_FILT",
                    "comment": c_filt["part"],
                    "value": f"{c_filt['display']} C0G",
                    "footprint": c_filt["footprint"],
                    "lcsc": c_filt["lcsc"],
                    "basic_library": c_filt["basic_library"],
                    "spec": f"{c_filt['dielectric']} {c_filt['voltage']} Charge-Bucket",
                    "quantity": 1,
                }
            )

        return bom


@dataclass
class SolverIteration:
    iteration: int
    action: str
    r_iso_ohm: float
    c_filt_f: float | None
    rg_ohm: float
    rf_ohm: float
    c_fb_f: float | None
    r_in_aa_ohm: float | None
    c_in_aa_f: float | None
    passed: bool
    failure_codes: list[str]
    ac_metrics: dict[str, float]
    tran_metrics: dict[str, float]


@dataclass
class SolverResult:
    case_name: str
    healed: bool
    iterations_run: int
    initial_params: AfeCircuitParams
    final_params: AfeCircuitParams
    initial_audit: SimulationAuditResult
    final_audit: SimulationAuditResult
    iteration_history: list[SolverIteration]
    final_bom: list[dict[str, Any]]

    def to_report_dict(self) -> dict[str, Any]:
        return {
            "case_name": self.case_name,
            "healed": self.healed,
            "iterations_run": self.iterations_run,
            "initial_metrics": {
                "passed": self.initial_audit.passed,
                "failure_codes": self.initial_audit.failure_codes,
                "ac": self.initial_audit.ac_metrics,
                "tran": self.initial_audit.tran_metrics,
            },
            "final_metrics": {
                "passed": self.final_audit.passed,
                "failure_codes": self.final_audit.failure_codes,
                "ac": self.final_audit.ac_metrics,
                "tran": self.final_audit.tran_metrics,
            },
            "final_topology": {
                "opamp_part": self.final_params.opamp_part,
                "rg_ohm": self.final_params.rg_ohm,
                "rf_ohm": self.final_params.rf_ohm,
                "c_fb_f": self.final_params.c_fb_f,
                "r_in_aa_ohm": self.final_params.r_in_aa_ohm,
                "c_in_aa_f": self.final_params.c_in_aa_f,
                "r_iso_ohm": self.final_params.r_iso_ohm,
                "c_filt_f": self.final_params.c_filt_f,
                "c_load_f": self.final_params.c_load_f,
            },
            "iteration_history": [asdict(it) for it in self.iteration_history],
            "final_bom": self.final_bom,
        }


class SenseGuardSolver:
    """Closed-loop diagnosis & repair agent driven strictly by real ngspice feedback."""

    def __init__(self, library: LCSCLibrary | None = None) -> None:
        self.lib = library or LCSCLibrary()

    def _record_step(
        self,
        iteration: int,
        action: str,
        params: AfeCircuitParams,
        audit: SimulationAuditResult,
    ) -> SolverIteration:
        return SolverIteration(
            iteration=iteration,
            action=action,
            r_iso_ohm=params.r_iso_ohm,
            c_filt_f=params.c_filt_f,
            rg_ohm=params.rg_ohm,
            rf_ohm=params.rf_ohm,
            c_fb_f=params.c_fb_f,
            r_in_aa_ohm=params.r_in_aa_ohm,
            c_in_aa_f=params.c_in_aa_f,
            passed=audit.passed,
            failure_codes=list(audit.failure_codes),
            ac_metrics=dict(audit.ac_metrics),
            tran_metrics=dict(audit.tran_metrics),
        )

    def solve(
        self,
        initial_params: AfeCircuitParams,
        limits: SpecLimits | None = None,
        max_iterations: int = 8,
        work_dir: str | Path | None = None,
    ) -> SolverResult:
        limits = limits or SpecLimits()
        base_work = Path(work_dir) if work_dir else Path(tempfile.mkdtemp(prefix="sg_solver_"))
        base_work.mkdir(parents=True, exist_ok=True)

        current = copy.deepcopy(initial_params)
        initial_audit = run_ngspice_simulation(
            current, limits=limits, work_dir=base_work / "iter_01_initial"
        )
        history = [
            self._record_step(1, "Round 1: Baseline unhealed SPICE verification", current, initial_audit)
        ]

        latest_audit = initial_audit
        # Candidate R_iso / C_filt schedules informed by op-amp Rout and C_sh
        kickback_candidates: list[tuple[float, float]] = [
            (100.0, max(1.0e-9, 20.0 * current.c_sh_f)),
            (68.0, max(1.0e-9, 20.0 * current.c_sh_f)),
            (150.0, max(1.0e-9, 20.0 * current.c_sh_f)),
            (47.0, max(2.2e-9, 20.0 * current.c_sh_f)),
            (220.0, max(1.0e-9, 20.0 * current.c_sh_f)),
            (33.0, max(2.2e-9, 20.0 * current.c_sh_f)),
        ]
        kb_idx = 0

        cap_riso_candidates = [47.0, 68.0, 100.0, 150.0, 220.0, 330.0]
        cap_idx = 0

        for it in range(2, max_iterations + 1):
            if latest_audit.passed:
                break

            codes = set(latest_audit.failure_codes)
            actions: list[str] = []

            # 1. Fix closed-loop gain error using E96 precision resistors
            if "GAIN_ERROR_OUT_OF_SPEC" in codes and not current.unity_gain:
                rg_part, rf_part, actual_g = self.lib.select_e96_gain_pair(current.target_gain)
                current.rg_ohm = float(rg_part["value_ohm"])
                current.rf_ohm = float(rf_part["value_ohm"])
                actions.append(
                    f"Retune gain to E96 Rg={rg_part['display']}({rg_part['lcsc']}), "
                    f"Rf={rf_part['display']}({rf_part['lcsc']}) [G={actual_g:.4f}]"
                )

            # 2. Fix 500kHz noise attenuation via 2nd-order Butterworth-damped LPF (C0G caps)
            if "NOISE_ATTENUATION_INSUFFICIENT" in codes:
                r_aa = self.lib.select_e96_resistor(1500.0)
                c_aa = self.lib.select_c0g_capacitor(0.0, preferred_f=10.0e-9)
                current.r_in_aa_ohm = float(r_aa["value_ohm"])
                current.c_in_aa_f = float(c_aa["value_f"])
                action_str = (
                    f"Insert input anti-aliasing LPF R_AA={r_aa['display']}({r_aa['lcsc']}), "
                    f"C_AA={c_aa['display']} C0G({c_aa['lcsc']})"
                )
                if not current.unity_gain:
                    # Target feedback pole ~8.8kHz (Rf=18k -> 1nF C0G)
                    target_cfb = 1.0 / (2.0 * math.pi * current.rf_ohm * 8800.0)
                    c_fb = self.lib.select_c0g_capacitor(0.0, preferred_f=target_cfb)
                    current.c_fb_f = float(c_fb["value_f"])
                    action_str += f" + C_FB={c_fb['display']} C0G({c_fb['lcsc']})"
                actions.append(action_str)

            # 3. Fix ADC kickback settling error via charge-bucket C_filt >= 20*C_sh + E96 R_iso
            if "ADC_KICKBACK_SETTLING_FAIL" in codes:
                min_c_filt = 20.0 * current.c_sh_f
                if kb_idx < len(kickback_candidates):
                    r_target, c_target = kickback_candidates[kb_idx]
                    kb_idx += 1
                else:
                    r_target, c_target = 100.0, max(2.2e-9, min_c_filt)
                c_part = self.lib.select_c0g_capacitor(min_c_filt, preferred_f=c_target)
                r_part = self.lib.select_e96_resistor(r_target)
                current.c_filt_f = float(c_part["value_f"])
                current.r_iso_ohm = float(r_part["value_ohm"])
                actions.append(
                    f"Insert/tune charge-bucket R_ISO={r_part['display']}({r_part['lcsc']}) + "
                    f"C_FILT={c_part['display']} C0G({c_part['lcsc']}) [>=20*C_sh={min_c_filt*1e12:.0f}pF]"
                )

            # 4. Fix capacitive load oscillation / passband peaking via isolation zero R_iso
            if ("OPAMP_CAPACITIVE_RINGING" in codes or "PASSBAND_PEAKING_EXCEEDED" in codes) and (
                "ADC_KICKBACK_SETTLING_FAIL" not in codes
            ):
                c_tot = (current.c_load_f or 0.0) + (current.c_filt_f or 0.0)
                c_tot = max(c_tot, 100.0e-12)
                if cap_idx == 0:
                    r_analytical = 1.0 / (2.0 * math.pi * 0.35 * current.gbw_hz * c_tot)
                    r_analytical = min(max(r_analytical, 47.0), 330.0)
                    r_part = self.lib.select_e96_resistor(r_analytical)
                    # Advance index past chosen resistance so next iteration steps up monotonically
                    while cap_idx < len(cap_riso_candidates) and cap_riso_candidates[cap_idx] <= float(r_part["value_ohm"]):
                        cap_idx += 1
                elif cap_idx < len(cap_riso_candidates):
                    r_part = self.lib.select_e96_resistor(cap_riso_candidates[cap_idx])
                    cap_idx += 1
                else:
                    r_part = self.lib.select_e96_resistor(330.0)
                current.r_iso_ohm = float(r_part["value_ohm"])
                actions.append(
                    f"Insert/increase isolation R_ISO={r_part['display']}({r_part['lcsc']}) "
                    f"to damp {c_tot*1e12:.0f}pF capacitive load"
                )

            if not actions:
                break

            current.name = f"{initial_params.name}_iter_{it:02d}"
            current.bom_components = self.lib.build_verified_bom(current)
            latest_audit = run_ngspice_simulation(
                current, limits=limits, work_dir=base_work / f"iter_{it:02d}"
            )
            history.append(self._record_step(it, " | ".join(actions), current, latest_audit))

        current.bom_components = self.lib.build_verified_bom(current)
        return SolverResult(
            case_name=initial_params.name,
            healed=latest_audit.passed,
            iterations_run=len(history),
            initial_params=initial_params,
            final_params=current,
            initial_audit=initial_audit,
            final_audit=latest_audit,
            iteration_history=history,
            final_bom=current.bom_components,
        )


def _run_demo() -> int:
    out_dir = Path("evidence/solver")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Micropower 10x AFE driving 100kSPS 12-bit SAR ADC without R_iso / C_filt
    initial = AfeCircuitParams(
        name="demo_sar_adc_kickback",
        opamp_part="MCP6001T-I/OT",
        opamp_lcsc="C116492",
        opamp_footprint="SOT-23-5",
        gbw_hz=1.0e6,
        rout_ohm=120.0,
        slew_rate_vus=0.14,
        iout_limit_ma=1.1,
        r_in_aa_ohm=1500.0,
        c_in_aa_f=10.0e-9,
        target_gain=10.0,
        rg_ohm=2000.0,
        rf_ohm=18000.0,
        c_fb_f=1.0e-9,
        r_iso_ohm=0.01,
        c_filt_f=None,
        vin_dc=0.25,
        adc_enabled=True,
    )

    solver = SenseGuardSolver()
    res = solver.solve(initial)
    report = res.to_report_dict()
    (out_dir / "closed_loop_trace.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lines = [
        f"Case: {res.case_name} | Healed: {res.healed} | Total iterations: {res.iterations_run}",
    ]
    for step in res.iteration_history:
        lines.append(
            f"[Iter {step.iteration}] passed={step.passed} codes={step.failure_codes} | "
            f"R_iso={step.r_iso_ohm}R C_filt={step.c_filt_f}F | "
            f"settling_lsb={step.tran_metrics.get('settling_error_lsb')} | "
            f"atten_500k={step.ac_metrics.get('atten_500khz_db')}dB | action={step.action}"
        )
    lines.append("Verified BOM:")
    for item in res.final_bom:
        lines.append(
            f"  - {item['designator']}: {item['value']} ({item['comment']}) | "
            f"Footprint={item['footprint']} | LCSC={item['lcsc']} | Basic={item['basic_library']}"
        )
    log_text = "\n".join(lines) + "\n"
    (out_dir / "closed_loop_demo.log").write_text(log_text, encoding="utf-8")
    print(log_text)
    return 0 if res.healed else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="SenseGuard-Agent Closed-Loop Solver")
    parser.add_argument("--demo", action="store_true", help="Run closed-loop healing demo")
    args = parser.parse_args()
    if args.demo:
        raise SystemExit(_run_demo())
    parser.print_help()


if __name__ == "__main__":
    main()
