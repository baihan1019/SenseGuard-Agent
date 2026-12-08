"""One-click benchmark runner for SenseGuard-Agent verification cases."""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from core.afe_closed_loop import SenseGuardSolver, SolverResult
from eda_bridge.sync_afe_project import sync_afe_to_eda
from scripts.guardrail import GuardrailRollbackError, run_guarded_write
from sim.afe_analyzer import SpecLimits
from sim.netlist_builder import AfeCircuitParams

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def _verify_guardrail_rollback_on_copy(source_json: Path) -> dict[str, Any]:
    """Verify destructive Footprint deletion triggers automatic guardrail rollback."""
    with tempfile.TemporaryDirectory(prefix="sg_case_guard_") as tmp:
        tmp_path = Path(tmp)
        test_copy = tmp_path / source_json.name
        shutil.copy2(source_json, test_copy)
        orig_bytes = test_copy.read_bytes()

        def wipe_u1_footprint(path: Path) -> None:
            data = json.loads(path.read_text(encoding="utf-8"))
            data["components"][0]["footprint"] = ""
            path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

        try:
            run_guarded_write(test_copy, wipe_u1_footprint, backup_root=tmp_path / ".backup")
        except GuardrailRollbackError as exc:
            restored_ok = test_copy.read_bytes() == orig_bytes
            return {
                "guardrail_verified": restored_ok,
                "rollback_triggered": True,
                "restored_byte_for_byte": restored_ok,
                "violations": exc.violations,
            }
    return {"guardrail_verified": False, "rollback_triggered": False}


def _plot_transient_comparison(
    case_title: str,
    res: SolverResult,
    out_png: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=160)
    fig.suptitle(f"SenseGuard-Agent 瞬态波形对比 | {case_title}", fontsize=13, fontweight="bold", y=0.98)

    configs = [
        ("修复前 (FAIL)", res.initial_audit, axes[0], "#D32F2F", "#FFF5F5"),
        ("修复后 (PASS)", res.final_audit, axes[1], "#2E7D32", "#F4FBF4"),
    ]

    is_adc = res.initial_params.adc_enabled
    for label, audit, ax, border_color, bg_color in configs:
        t_us = np.asarray(audit.waveforms["time_s"]) * 1e6
        v_adc = np.asarray(audit.waveforms["v_adc_in"])
        v_csh = np.asarray(audit.waveforms["v_csh"])
        v_op = np.asarray(audit.waveforms["v_opout"])

        ax.set_facecolor(bg_color)
        for spine in ax.spines.values():
            spine.set_edgecolor(border_color)
            spine.set_linewidth(2.2)

        if is_adc:
            t0 = audit.tran_metrics["acq_window_start_us"]
            t1 = audit.tran_metrics["acq_window_end_us"]
            v_ideal = audit.tran_metrics["v_ideal_v"]
            lsb_v = audit.tran_metrics["lsb_mv"] * 1e-3
            mask = (t_us >= t0 - 0.15) & (t_us <= t1 + 0.15)
            ax.plot(t_us[mask], v_op[mask], "--", color="#607D8B", linewidth=1.3, label="V(opout)")
            ax.plot(t_us[mask], v_adc[mask], "-", color="#1565C0", linewidth=1.8, label="V(adc_in)")
            ax.plot(t_us[mask], v_csh[mask], "-", color=border_color, linewidth=2.2, label="V(C_sh)")
            ax.axhline(v_ideal, color="#37474F", linestyle=":", linewidth=1.1, label=f"Ideal {v_ideal:.3f}V")
            ax.axhspan(v_ideal - 0.5 * lsb_v, v_ideal + 0.5 * lsb_v, color="#81C784", alpha=0.25, label="±0.5 LSB 容差带")
            ax.axvspan(t0, t1, color="#CFD8DC", alpha=0.25)
            err_lsb = audit.tran_metrics["settling_error_lsb"]
            droop_mv = audit.tran_metrics["kickback_droop_mv"]
            badge = "PASS" if audit.passed else "FAIL"
            ax.set_title(
                f"{label}\n末点建立误差: {err_lsb:.3f} LSB | 反冲跌落: {droop_mv:.1f} mV",
                fontsize=10.5,
                color=border_color,
                fontweight="bold",
            )
            ax.text(
                0.03,
                0.06,
                f"[{badge}] {', '.join(audit.failure_codes) if audit.failure_codes else 'All Specs Met (<0.5 LSB)'}",
                transform=ax.transAxes,
                fontsize=8.5,
                fontweight="bold",
                color=border_color,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=border_color),
            )
        else:
            t_del = res.initial_params.t_step_delay * 1e6
            mask = (t_us >= max(0.0, t_del - 0.5)) & (t_us <= min(float(t_us[-1]), t_del + 10.0))
            v_final = audit.tran_metrics["v_step_final_v"]
            ov = audit.tran_metrics["overshoot_pct"]
            rings = int(audit.tran_metrics["ringing_cycles"])
            ax.plot(t_us[mask], v_op[mask], "--", color="#607D8B", linewidth=1.3, label="V(opout)")
            ax.plot(t_us[mask], v_adc[mask], "-", color=border_color, linewidth=2.2, label="V(C_load=470pF)")
            ax.axhline(v_final, color="#37474F", linestyle=":", linewidth=1.1, label=f"Steady {v_final:.3f}V")
            badge = "PASS" if audit.passed else "FAIL"
            ax.set_title(
                f"{label}\n过冲: {ov:.2f}% | 振铃周期: {rings} | 谐振尖峰: {audit.ac_metrics['passband_peaking_db']:.2f} dB",
                fontsize=10.5,
                color=border_color,
                fontweight="bold",
            )
            ax.text(
                0.03,
                0.06,
                f"[{badge}] {', '.join(audit.failure_codes) if audit.failure_codes else 'Damped & Stable'}",
                transform=ax.transAxes,
                fontsize=8.5,
                fontweight="bold",
                color=border_color,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=border_color),
            )

        ax.set_xlabel("时间 (us)", fontsize=9.5)
        ax.set_ylabel("电压 (V)", fontsize=9.5)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="lower right" if is_adc else "upper right", fontsize=8.0)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def _plot_ac_bode_comparison(
    case_title: str,
    res: SolverResult,
    limits: SpecLimits,
    out_png: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=160)
    f_before = np.asarray(res.initial_audit.waveforms["freq_hz"])
    m_before = np.asarray(res.initial_audit.waveforms["mag_db"])
    f_after = np.asarray(res.final_audit.waveforms["freq_hz"])
    m_after = np.asarray(res.final_audit.waveforms["mag_db"])

    ax.semilogx(
        f_before,
        m_before,
        "--",
        color="#D32F2F",
        linewidth=2.0,
        label=(
            f"修复前 (Peak={res.initial_audit.ac_metrics['passband_peaking_db']:.2f} dB, "
            f"500kHz Atten={res.initial_audit.ac_metrics['atten_500khz_db']:.1f} dB)"
        ),
    )
    ax.semilogx(
        f_after,
        m_after,
        "-",
        color="#2E7D32",
        linewidth=2.3,
        label=(
            f"修复后 (Peak={res.final_audit.ac_metrics['passband_peaking_db']:.2f} dB, "
            f"500kHz Atten={res.final_audit.ac_metrics['atten_500khz_db']:.1f} dB)"
        ),
    )

    g100 = res.final_audit.ac_metrics["gain_100hz_db"]
    ax.axhline(g100 + limits.max_peaking_db, color="#FB8C00", linestyle=":", linewidth=1.2, label=f"+{limits.max_peaking_db} dB 谐振上限")
    if limits.check_atten_500khz:
        ax.axvline(500e3, color="#546E7A", linestyle="--", linewidth=1.1)
        target_500k = g100 - limits.min_atten_500khz_db
        ax.axhline(target_500k, color="#00838F", linestyle=":", linewidth=1.2, label=f"500kHz -{limits.min_atten_500khz_db:.0f} dB 要求线")
        ax.scatter([500e3], [res.final_audit.ac_metrics["gain_500khz_db"]], color="#2E7D32", zorder=5, s=45)

    ax.set_title(f"SenseGuard-Agent AC 频响波特图对比 | {case_title}", fontsize=12, fontweight="bold")
    ax.set_xlabel("频率 (Hz)", fontsize=10)
    ax.set_ylabel("增益幅度 (dB)", fontsize=10)
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend(loc="best", fontsize=8.5)
    plt.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def run_single_case(case_path: Path) -> dict[str, Any]:
    cfg = json.loads(case_path.read_text(encoding="utf-8"))
    case_id = cfg["case_id"]
    case_title = cfg["title"]
    params = AfeCircuitParams(**cfg["circuit_params"])
    limits = SpecLimits(**cfg["spec_limits"])

    out_dir = Path("evidence") / case_id
    out_dir.mkdir(parents=True, exist_ok=True)

    solver = SenseGuardSolver()
    solved = solver.solve(params, limits=limits, work_dir=out_dir / "sim_tmp")

    eda_dir = out_dir / "eda_sync"
    sync_res = sync_afe_to_eda(
        project_name=params.name,
        solver_result=solved,
        output_dir=eda_dir,
        bom_csv_path=eda_dir / "verified_bom.csv",
    )

    guardrail_check: dict[str, Any] = {"guardrail_verified": True}
    if cfg.get("verify_guardrail", False):
        guardrail_check = _verify_guardrail_rollback_on_copy(Path(sync_res["artifacts"]["project_sync_json"]))

    tran_png = out_dir / "transient_comparison.png"
    bode_png = out_dir / "ac_bode_comparison.png"
    _plot_transient_comparison(case_title, solved, tran_png)
    _plot_ac_bode_comparison(case_title, solved, limits, bode_png)

    # Remove intermediate ngspice ASCII files inside sim_tmp to keep evidence clean & compact
    shutil.rmtree(out_dir / "sim_tmp", ignore_errors=True)

    audit_payload = {
        "case_id": case_id,
        "title": case_title,
        "description": cfg["description"],
        **solved.to_report_dict(),
        "eda_sync": {
            "sync_mode": sync_res["sync_mode"],
            "cli_installed": sync_res["cli_probe"]["installed"],
            "cli_connected": sync_res["cli_probe"]["connected"],
            "backup_dir": sync_res["backup_dir"],
            "validated_components": sync_res["validated_components"],
        },
        "guardrail_destructive_test": guardrail_check,
        "artifacts": {
            "transient_comparison_png": tran_png.as_posix(),
            "ac_bode_comparison_png": bode_png.as_posix(),
            "verified_bom_csv": Path(sync_res["artifacts"]["bom_csv"]).as_posix(),
        },
    }
    (out_dir / "audit.json").write_text(
        json.dumps(audit_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    log_lines = [
        f"=== {case_id}: {case_title} ===",
        f"Healed: {solved.healed} | Iterations: {solved.iterations_run}",
        f"Initial FAIL codes: {solved.initial_audit.failure_codes}",
        f"Initial AC  : {solved.initial_audit.ac_metrics}",
        f"Initial TRAN: {solved.initial_audit.tran_metrics}",
        f"Final   AC  : {solved.final_audit.ac_metrics}",
        f"Final   TRAN: {solved.final_audit.tran_metrics}",
        f"Guardrail   : {guardrail_check}",
        f"Plots       : {tran_png.as_posix()}, {bode_png.as_posix()}",
    ]
    log_text = "\n".join(log_lines) + "\n"
    (out_dir / "run.log").write_text(log_text, encoding="utf-8")
    print(log_text)
    return audit_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="SenseGuard-Agent One-Click Case Runner")
    parser.add_argument("case_file", nargs="?", help="Path to a case JSON file")
    parser.add_argument("--all", action="store_true", help="Run all benchmark cases in cases/")
    args = parser.parse_args()

    if args.all:
        case_files = sorted(Path("cases").glob("case*.json"))
    elif args.case_file:
        case_files = [Path(args.case_file)]
    else:
        parser.print_help()
        raise SystemExit(1)

    all_ok = True
    for cf in case_files:
        res = run_single_case(cf)
        if not res["healed"] or not res["guardrail_destructive_test"].get("guardrail_verified", True):
            all_ok = False
    raise SystemExit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
