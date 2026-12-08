"""Dual-mode ngspice AC/TRAN runner and AFE + SAR ADC kickback waveform analyzer."""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from sim.netlist_builder import AfeCircuitParams, build_netlist, detect_ngspice


@dataclass
class SpecLimits:
    """Pass/fail electrical verification thresholds."""

    max_gain_error_pct: float = 1.0
    min_atten_500khz_db: float = 40.0
    check_atten_500khz: bool = True
    max_peaking_db: float = 0.5
    max_settling_lsb: float = 0.5
    max_overshoot_pct: float = 10.0
    max_ringing_cycles: int = 1


@dataclass
class SimulationAuditResult:
    """Structured simulation result parsed strictly from real ngspice outputs."""

    circuit_name: str
    passed: bool
    failure_codes: list[str]
    ac_metrics: dict[str, float]
    tran_metrics: dict[str, float]
    limits: dict[str, Any]
    ngspice_version: str
    ngspice_executable: str
    netlist_path: str
    waveforms: dict[str, list[float]] = field(default_factory=dict)

    def summary_dict(self, include_waveforms: bool = False) -> dict[str, Any]:
        d = asdict(self)
        if not include_waveforms:
            d.pop("waveforms", None)
        return d


def _parse_wrdata_table(path: Path) -> tuple[list[str], np.ndarray]:
    """Parse ngspice wrdata ASCII output written with wr_singlescale + wr_vecnames."""
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    if not lines:
        raise ValueError(f"Empty ngspice output file: {path}")

    headers: list[str] = []
    data_rows: list[list[float]] = []
    for ln in lines:
        tokens = ln.split()
        try:
            row = [float(tok) for tok in tokens]
            data_rows.append(row)
        except ValueError:
            if not headers:
                headers = tokens

    if not data_rows:
        raise ValueError(f"No numeric rows in ngspice output file: {path}")

    arr = np.asarray(data_rows, dtype=float)
    if not headers:
        headers = [f"col_{i}" for i in range(arr.shape[1])]
    return headers, arr


def _count_ringing_cycles(v_post: np.ndarray, v_final: float, step_amp: float) -> int:
    """Count significant underdamped oscillation cycles after first crossing v_final."""
    if step_amp <= 1e-9 or len(v_post) < 10:
        return 0
    err = v_post - v_final
    # Start counting only after the waveform first crosses or reaches within 2% of v_final
    initial_sign = 1.0 if err[0] >= 0 else -1.0
    crossed_idx = None
    for idx in range(1, len(err)):
        if (err[idx] * initial_sign <= 0) or abs(err[idx]) < 0.02 * step_amp:
            crossed_idx = idx
            break
    if crossed_idx is None:
        return 0

    tail = err[crossed_idx:]
    threshold = 0.015 * step_amp  # 1.5% step amplitude threshold
    signs = np.sign(tail)
    crossings = 0
    last_sign = 0.0
    seg_peak = 0.0
    for val, s in zip(tail, signs):
        seg_peak = max(seg_peak, abs(val))
        if s != 0 and last_sign != 0 and s != last_sign:
            if seg_peak >= threshold:
                crossings += 1
            seg_peak = abs(val)
        if s != 0:
            last_sign = s
    return max(0, crossings // 2)


def run_ngspice_simulation(
    params: AfeCircuitParams,
    limits: SpecLimits | None = None,
    work_dir: str | Path | None = None,
) -> SimulationAuditResult:
    """Generate SPICE netlist, run ``ngspice_con -b -n``, and audit AC/TRAN metrics."""
    limits = limits or SpecLimits()
    ng = detect_ngspice()
    if not ng["available"] or not ng["executable"]:
        raise RuntimeError(f"ngspice executable unavailable: {ng.get('setup_hint')}")

    cleanup_tmp = False
    if work_dir is None:
        wdir = Path(tempfile.mkdtemp(prefix="sg_ngspice_"))
        cleanup_tmp = False  # preserve netlist path in audit record inside temp
    else:
        wdir = Path(work_dir)
        wdir.mkdir(parents=True, exist_ok=True)

    ac_path = wdir / f"{params.name}_ac.dat"
    tran_path = wdir / f"{params.name}_tran.dat"
    cir_path = wdir / f"{params.name}.cir"

    netlist_text = build_netlist(params, ac_path, tran_path)
    cir_path.write_text(netlist_text, encoding="utf-8")

    proc = subprocess.run(
        [ng["executable"], "-b", "-n", str(cir_path)],
        capture_output=True,
        text=True,
        timeout=30,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0 or not ac_path.exists() or not tran_path.exists():
        raise RuntimeError(
            f"ngspice simulation failed (rc={proc.returncode}) for {cir_path}.\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    # Parse AC response
    _, ac_arr = _parse_wrdata_table(ac_path)
    freq = ac_arr[:, 0]
    mag_db = ac_arr[:, 1]
    phase_deg = ac_arr[:, 2] if ac_arr.shape[1] > 2 else np.zeros_like(freq)

    gain_100hz_db = float(np.interp(100.0, freq, mag_db))
    gain_500khz_db = float(np.interp(500.0e3, freq, mag_db))
    gain_100hz_linear = float(10.0 ** (gain_100hz_db / 20.0))
    gain_error_pct = float((gain_100hz_linear - params.target_gain) / params.target_gain * 100.0)
    atten_500khz_db = float(gain_100hz_db - gain_500khz_db)

    peak_idx = int(np.argmax(mag_db))
    passband_peaking_db = float(max(0.0, float(mag_db[peak_idx]) - gain_100hz_db))
    peak_freq_hz = float(freq[peak_idx])

    ac_metrics = {
        "gain_100hz_db": round(gain_100hz_db, 4),
        "gain_100hz_linear": round(gain_100hz_linear, 4),
        "target_gain": round(params.target_gain, 4),
        "gain_error_pct": round(gain_error_pct, 4),
        "gain_500khz_db": round(gain_500khz_db, 4),
        "atten_500khz_db": round(atten_500khz_db, 4),
        "passband_peaking_db": round(passband_peaking_db, 4),
        "peak_freq_hz": round(peak_freq_hz, 2),
    }

    # Parse TRAN response
    _, tr_arr = _parse_wrdata_table(tran_path)
    t_s = tr_arr[:, 0]
    v_opout = tr_arr[:, 1]
    v_adc_in = tr_arr[:, 2]
    v_csh = tr_arr[:, 3] if tr_arr.shape[1] > 3 else v_adc_in

    tran_metrics: dict[str, float] = {}
    failure_codes: list[str] = []

    if abs(gain_error_pct) > limits.max_gain_error_pct:
        failure_codes.append("GAIN_ERROR_OUT_OF_SPEC")
    if limits.check_atten_500khz and atten_500khz_db < limits.min_atten_500khz_db:
        failure_codes.append("NOISE_ATTENUATION_INSUFFICIENT")
    if passband_peaking_db > limits.max_peaking_db:
        failure_codes.append("PASSBAND_PEAKING_EXCEEDED")

    if params.adc_enabled:
        t_period = 1.0 / params.sample_rate_hz
        t_acq_start = params.n_cycles * t_period
        t_acq_end = t_acq_start + params.acq_time_s
        v_ideal = params.vin_dc * params.target_gain
        lsb_mv = (params.vref / (2 ** params.adc_bits)) * 1000.0

        v_csh_end = float(np.interp(t_acq_end - 5.0e-9, t_s, v_csh))
        settling_error_signed_mv = (v_csh_end - v_ideal) * 1000.0
        settling_error_mv = abs(settling_error_signed_mv)
        settling_error_lsb = settling_error_mv / lsb_mv

        win_mask = (t_s >= t_acq_start) & (t_s <= t_acq_end)
        v_adc_win = v_adc_in[win_mask] if np.any(win_mask) else v_adc_in
        v_adc_min = float(np.min(v_adc_win))
        kickback_droop_mv = max(0.0, (v_ideal - v_adc_min) * 1000.0)
        kickback_droop_lsb = kickback_droop_mv / lsb_mv

        tran_metrics.update(
            {
                "v_ideal_v": round(v_ideal, 6),
                "v_csh_end_v": round(v_csh_end, 6),
                "lsb_mv": round(lsb_mv, 4),
                "settling_error_signed_mv": round(settling_error_signed_mv, 4),
                "settling_error_mv": round(settling_error_mv, 4),
                "settling_error_lsb": round(settling_error_lsb, 3),
                "kickback_droop_mv": round(kickback_droop_mv, 3),
                "kickback_droop_lsb": round(kickback_droop_lsb, 2),
                "acq_window_start_us": round(t_acq_start * 1e6, 3),
                "acq_window_end_us": round(t_acq_end * 1e6, 3),
            }
        )
        if settling_error_lsb > limits.max_settling_lsb:
            failure_codes.append("ADC_KICKBACK_SETTLING_FAIL")

    if params.step_test:
        post_mask = t_s >= (params.t_step_delay + 50.0e-9)
        v_post = v_adc_in[post_mask] if np.any(post_mask) else v_adc_in
        step_amp = abs(params.v_step_high - params.v_step_low)
        tail_len = max(10, len(v_post) // 10)
        v_final = float(np.mean(v_post[-tail_len:]))
        v_peak = float(np.max(v_post))
        overshoot_pct = max(0.0, (v_peak - v_final) / step_amp * 100.0) if step_amp > 1e-9 else 0.0
        ringing_cycles = _count_ringing_cycles(v_post, v_final, step_amp)

        tran_metrics.update(
            {
                "v_step_final_v": round(v_final, 6),
                "v_step_peak_v": round(v_peak, 6),
                "overshoot_pct": round(overshoot_pct, 3),
                "ringing_cycles": float(ringing_cycles),
            }
        )
        if (
            overshoot_pct > limits.max_overshoot_pct
            or ringing_cycles > limits.max_ringing_cycles
            or passband_peaking_db > limits.max_peaking_db
        ):
            if "OPAMP_CAPACITIVE_RINGING" not in failure_codes:
                failure_codes.append("OPAMP_CAPACITIVE_RINGING")

    waveforms = {
        "freq_hz": freq.tolist(),
        "mag_db": mag_db.tolist(),
        "phase_deg": phase_deg.tolist(),
        "time_s": t_s.tolist(),
        "v_opout": v_opout.tolist(),
        "v_adc_in": v_adc_in.tolist(),
        "v_csh": v_csh.tolist(),
    }

    return SimulationAuditResult(
        circuit_name=params.name,
        passed=len(failure_codes) == 0,
        failure_codes=failure_codes,
        ac_metrics=ac_metrics,
        tran_metrics=tran_metrics,
        limits=asdict(limits),
        ngspice_version=str(ng["version"]),
        ngspice_executable=str(ng["executable"]),
        netlist_path=str(cir_path),
        waveforms=waveforms,
    )


def _run_self_check() -> int:
    """Run baseline unisolated vs R_iso+C_filt ngspice self-check and save evidence."""
    out_dir = Path("evidence/sim")
    out_dir.mkdir(parents=True, exist_ok=True)

    unisolated = AfeCircuitParams(
        name="baseline_unisolated",
        gbw_hz=1.0e6,
        rout_ohm=120.0,
        slew_rate_vus=0.5,
        iout_limit_ma=5.0,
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

    isolated = AfeCircuitParams(
        name="baseline_isolated_100R_1nF",
        gbw_hz=1.0e6,
        rout_ohm=120.0,
        slew_rate_vus=0.5,
        iout_limit_ma=5.0,
        r_in_aa_ohm=1500.0,
        c_in_aa_f=10.0e-9,
        target_gain=10.0,
        rg_ohm=2000.0,
        rf_ohm=18000.0,
        c_fb_f=1.0e-9,
        r_iso_ohm=100.0,
        c_filt_f=1.0e-9,
        vin_dc=0.25,
        adc_enabled=True,
    )

    with tempfile.TemporaryDirectory(prefix="sg_sim_check_") as tmp:
        res_bad = run_ngspice_simulation(unisolated, work_dir=Path(tmp) / "bad")
        res_good = run_ngspice_simulation(isolated, work_dir=Path(tmp) / "good")

    payload = {
        "ngspice": detect_ngspice(),
        "unisolated": res_bad.summary_dict(include_waveforms=False),
        "isolated": res_good.summary_dict(include_waveforms=False),
    }
    (out_dir / "baseline_metrics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    log_lines = [
        f"ngspice detected: {payload['ngspice']}",
        "--- Baseline 1: Unisolated Direct ADC Drive ---",
        f"PASSED: {res_bad.passed} | FAIL_CODES: {res_bad.failure_codes}",
        f"AC  : {res_bad.ac_metrics}",
        f"TRAN: {res_bad.tran_metrics}",
        "--- Baseline 2: Isolated Charge-Bucket (R_iso=100 ohm, C_filt=1 nF) ---",
        f"PASSED: {res_good.passed} | FAIL_CODES: {res_good.failure_codes}",
        f"AC  : {res_good.ac_metrics}",
        f"TRAN: {res_good.tran_metrics}",
    ]
    log_text = "\n".join(log_lines) + "\n"
    (out_dir / "baseline_self_check.log").write_text(log_text, encoding="utf-8")
    print(log_text)
    return 0 if (not res_bad.passed and res_good.passed) else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="SenseGuard ngspice AFE & ADC Kickback Analyzer")
    parser.add_argument("--self-check", action="store_true", help="Run baseline ngspice verification")
    args = parser.parse_args()
    if args.self_check:
        raise SystemExit(_run_self_check())
    parser.print_help()


if __name__ == "__main__":
    main()
