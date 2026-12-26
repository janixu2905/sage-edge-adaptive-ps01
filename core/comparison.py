"""Fair end-to-end experimental comparison across identical datasets & workloads.

Compares:
1. Static FP32 (`mlp_full_fp32`)
2. Fixed Compression (`mlp_prune35_fp32`)
3. Fixed Precision (`mlp_full_int8_channel`)
4. SAGE-EDGE Adaptive (`balanced`)

Every mode executes REAL `.npz` forward passes on the exact same frozen test split
and timed 6-phase workload sequence, separating model loading time from inference time
and exporting CSV, JSON, and comparison plots (PNG via matplotlib when available + SVG).
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import tracemalloc
from typing import Any

import numpy as np

from core.controller import AdaptiveController, PROFILES
from core.energy import EnergyMeter, probe_energy_sensor
from core.inference_engine import InferenceEngine
from core.telemetry import TelemetryCollector, detect_host_profile


DEFAULT_SEQUENCE_KEYS: tuple[str, ...] = (
    "normal",
    "memory_constrained",
    "strict_deadline",
    "low_energy",
    "extreme_infeasible",
    "recovery_normal",
)


def _eval_mode_on_workload(
    project_root: Path,
    telemetry: TelemetryCollector,
    x_test: np.ndarray,
    y_test: np.ndarray,
    sequence: list[dict[str, Any]],
    mode_name: str,
    fixed_candidate_id: str | None = None,
    policy_id: str = "balanced",
    repeats_per_phase: int = 10,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run one mode through the exact same workload phases using actual inference."""
    engine = InferenceEngine(
        project_root,
        device_id=telemetry.host_profile["target_label"],
        max_batch_size=max(512, int(len(x_test))),
    )
    ctrl = AdaptiveController(project_root, telemetry, engine=engine)
    meter = EnergyMeter(telemetry.host_profile)

    if not ctrl.candidates:
        raise RuntimeError("No verified candidates available in manifest.")

    def _get_cand(cid: str) -> dict[str, Any]:
        found = ctrl.registry.get(cid)
        return found if found is not None else ctrl.candidates[0]

    phase_records: list[dict[str, Any]] = []
    all_latencies_ms: list[float] = []
    total_correct = 0
    total_samples = 0
    deadline_misses = 0
    feasible_phase_misses = 0
    feasible_phase_count = 0
    mem_violations = 0
    feasible_mem_violations = 0
    auto_switches = 0
    total_switch_time_ms = 0.0
    total_load_time_ms = 0.0
    total_energy_mj = 0.0
    prev_cid: str | None = None
    peak_mem_mb = 0.0
    max_tensor_kb = 0.0

    # Fixed mode loads model once up front (load time separated from inference time)
    if fixed_candidate_id is not None:
        fixed_cand = _get_cand(fixed_candidate_id)
        load_ms = engine.load_candidate(fixed_cand)
        total_load_time_ms += load_ms
        prev_cid = fixed_cand["candidate_id"]
    else:
        fixed_cand = None

    tracemalloc.start()
    for phase_idx, prof in enumerate(sequence):
        is_infeasible_test = str(prof["profile_id"]) == "extreme_infeasible"
        if not is_infeasible_test:
            feasible_phase_count += 1

        switch_ms = 0.0
        if fixed_cand is None:
            t_sw0 = time.perf_counter()
            res = ctrl.step(prof, policy_id=policy_id, log_event=False)
            switch_ms = round((time.perf_counter() - t_sw0) * 1000.0, 4)
            cand = res["selected_candidate"]
            if prev_cid is not None and cand["candidate_id"] != prev_cid:
                auto_switches += 1
                total_switch_time_ms += switch_ms
                if engine.last_load_time_ms:
                    total_load_time_ms += float(engine.last_load_time_ms)
            prev_cid = cand["candidate_id"]
            switch_reason = res["event"]["switch_reason"]
        else:
            cand = fixed_cand
            switch_reason = f"fixed({cand['candidate_id']})"

        # Warmup once per phase
        _ = engine.predict(x_test[:16], input_reference=f"warmup_{prof['profile_id']}", standardize=False)

        # Measure real inference across repeats_per_phase on full frozen x_test
        phase_lats: list[float] = []
        meter.start()
        last_preds = None
        for r in range(repeats_per_phase):
            rec = engine.predict(
                x_test,
                input_reference=f"cmp_{prof['profile_id']}_r{r}",
                standardize=False,
            )
            if rec.status != "ok" or rec.latency_ms is None:
                raise RuntimeError(
                    f"Fair comparison inference failed for {mode_name} ({cand['candidate_id']}): {rec.error_message}"
                )
            phase_lats.append(float(rec.latency_ms))
            last_preds = np.asarray(rec.prediction, dtype=np.int64)
        phase_total_inf_ms = float(np.sum(phase_lats))
        e_read = meter.stop(
            num_inferences=max(1, len(phase_lats)),
            override_latency_ms=phase_total_inf_ms if meter.sensor["energy_source"] == "estimated" else None,
        )

        # Accuracy on this phase
        if last_preds is not None:
            corr = int(np.sum(last_preds == y_test))
            total_correct += corr
            total_samples += len(y_test)
            phase_acc = round((corr / len(y_test)) * 100.0, 2)
        else:
            phase_acc = 0.0

        phase_p50 = round(float(np.median(phase_lats)), 4) if phase_lats else 0.0
        phase_p95 = round(float(np.percentile(phase_lats, 95)), 4) if phase_lats else 0.0
        all_latencies_ms.extend(phase_lats)

        dl_miss = phase_p95 > float(prof["deadline_ms"])
        mem_viol = float(cand["tensor_memory_kb"]) > float(prof["memory_budget_kb"])
        if dl_miss:
            deadline_misses += 1
            if not is_infeasible_test:
                feasible_phase_misses += 1
        if mem_viol:
            mem_violations += 1
            if not is_infeasible_test:
                feasible_mem_violations += 1

        total_energy_mj += float(e_read.energy_mj)
        peak_mem_mb = max(peak_mem_mb, float(cand.get("peak_memory_mb", 0.0)))
        max_tensor_kb = max(max_tensor_kb, float(cand["tensor_memory_kb"]))

        phase_records.append(
            {
                "mode": mode_name,
                "phase_idx": phase_idx + 1,
                "profile_id": prof["profile_id"],
                "candidate_id": cand["candidate_id"],
                "precision": cand["precision"],
                "deadline_ms": float(prof["deadline_ms"]),
                "memory_budget_kb": float(prof["memory_budget_kb"]),
                "energy_budget_mj": float(prof["energy_budget_mj"]),
                "test_accuracy_pct": phase_acc,
                "p50_latency_ms": phase_p50,
                "p95_latency_ms": phase_p95,
                "tensor_memory_kb": float(cand["tensor_memory_kb"]),
                "energy_mj_per_inf": round(float(e_read.energy_mj), 4),
                "energy_source": e_read.energy_source,
                "deadline_met": not dl_miss,
                "memory_ok": not mem_viol,
                "switch_time_ms": switch_ms,
                "switch_reason": switch_reason,
            }
        )

    _, traced_peak_b = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    n_phases = max(1, len(sequence))
    avg_acc = round((total_correct / max(1, total_samples)) * 100.0, 2)
    overall_p50 = round(float(np.median(all_latencies_ms)), 4) if all_latencies_ms else 0.0
    overall_p95 = round(float(np.percentile(all_latencies_ms, 95)), 4) if all_latencies_ms else 0.0
    total_med_lat = round(sum(p["p50_latency_ms"] for p in phase_records), 4)
    compliance_all = round(((n_phases - deadline_misses) / n_phases) * 100.0, 1)
    compliance_feas = round(((feasible_phase_count - feasible_phase_misses) / max(1, feasible_phase_count)) * 100.0, 1)

    summary = {
        "strategy": mode_name,
        "fixed_candidate_id": fixed_candidate_id or "adaptive",
        "avg_test_accuracy_pct": avg_acc,
        "p50_latency_ms": overall_p50,
        "p95_latency_ms": overall_p95,
        "total_median_latency_ms": total_med_lat,
        "deadline_misses": deadline_misses,
        "deadline_compliance_pct": compliance_all,
        "feasible_phases_deadline_misses": feasible_phase_misses,
        "feasible_phases_compliance_pct": compliance_feas,
        "memory_violations": mem_violations,
        "feasible_phases_mem_violations": feasible_mem_violations,
        "max_tensor_memory_kb": round(max_tensor_kb, 3),
        "model_peak_memory_mb": round(peak_mem_mb, 4),
        "run_peak_alloc_mb": round(traced_peak_b / (1024 * 1024), 4),
        "auto_switches": auto_switches,
        "total_switch_time_ms": round(total_switch_time_ms, 4),
        "total_load_time_ms": round(total_load_time_ms, 4),
        "total_energy_mj": round(total_energy_mj, 4),
        "avg_energy_per_inf_mj": round(total_energy_mj / n_phases, 4),
        "energy_source": meter.sensor["energy_source"],
    }
    return summary, phase_records


def _write_svg_bar_comparison(svg_path: Path, rows: list[dict[str, Any]], energy_source: str) -> None:
    """Zero-dependency SVG 4-panel comparison chart (fallback & vector export)."""
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    metrics = [
        ("avg_test_accuracy_pct", "Test Accuracy (%)", 100.0, "#43C98B"),
        ("total_median_latency_ms", "Total p50 Latency (ms)", None, "#7BA8E0"),
        ("feasible_phases_compliance_pct", "Feasible Deadline Compliance (%)", 100.0, "#A3B86A"),
        ("total_energy_mj", f"Total Energy (mJ, {energy_source})", None, "#E9AD48"),
    ]
    w, h = 920, 420
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" style="background:#0A0D0C;font-family:Segoe UI,Arial,sans-serif">',
        '<text x="20" y="28" fill="#E8EEE9" font-size="16" font-weight="bold">SAGE-EDGE Fair Experimental Comparison (Identical Dataset &amp; 6-Phase Workload)</text>',
    ]
    for p_idx, (key, title, fixed_max, color) in enumerate(metrics):
        gx = 20 + (p_idx % 2) * 450
        gy = 48 + (p_idx // 2) * 180
        pw, ph = 420, 155
        parts.append(f'<rect x="{gx}" y="{gy}" width="{pw}" height="{ph}" rx="6" fill="#111815" stroke="#2B322F"/>')
        parts.append(f'<text x="{gx+12}" y="{gy+22}" fill="#E8EEE9" font-size="12" font-weight="600">{title}</text>')
        vals = [float(r[key]) for r in rows]
        vmax = fixed_max if fixed_max else max(max(vals, default=1.0), 1e-6) * 1.15
        bar_w = 240
        for i, r in enumerate(rows):
            y = gy + 38 + i * 26
            lbl = str(r["strategy"]).replace(" (balanced)", "")[:20]
            val = float(r[key])
            bw = max(2.0, (val / vmax) * bar_w)
            fill = "#A3B86A" if "Adaptive" in r["strategy"] else color
            parts.append(f'<text x="{gx+12}" y="{y+13}" fill="#8D9990" font-size="10">{lbl}</text>')
            parts.append(f'<rect x="{gx+130}" y="{y+3}" width="{bw:.1f}" height="14" rx="2" fill="{fill}"/>')
            parts.append(f'<text x="{gx+135+bw:.1f}" y="{y+13}" fill="#E8EEE9" font-size="10">{val:.2f}</text>')
    parts.append("</svg>")
    svg_path.write_text("\n".join(parts), encoding="utf-8")


def _export_plots(
    plots_dir: Path,
    rows: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    energy_source: str,
) -> dict[str, str]:
    """Generate comparison & Pareto plots (PNG via matplotlib if available, always SVG)."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    svg_cmp = plots_dir / "fair_comparison.svg"
    _write_svg_bar_comparison(svg_cmp, rows, energy_source)
    exported: dict[str, str] = {"comparison_svg": str(svg_cmp.as_posix())}

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        labels = [r["strategy"].replace(" (balanced)", "").replace("Fixed ", "Fix.\n") for r in rows]
        colors = ["#7BA8E0", "#8D9990", "#43C98B", "#A3B86A"][: len(rows)]

        fig, axes = plt.subplots(2, 2, figsize=(12, 8), facecolor="#0A0D0C")
        fig.subplots_adjust(hspace=0.42, wspace=0.25, top=0.90, bottom=0.10, left=0.08, right=0.96)
        fig.suptitle(
            f"SAGE-EDGE Fair 4-Mode Comparison (Energy: {energy_source})",
            color="#E8EEE9",
            fontsize=13,
            fontweight="bold",
        )
        panels = [
            (axes[0, 0], "avg_test_accuracy_pct", "Avg Test Accuracy (%)", (85, 101)),
            (axes[0, 1], "total_median_latency_ms", "Total p50 Latency (ms, lower better)", None),
            (axes[1, 0], "feasible_phases_compliance_pct", "Feasible Deadline Compliance (%)", (0, 110)),
            (axes[1, 1], "total_energy_mj", f"Total Energy (mJ, {energy_source})", None),
        ]
        for ax, key, title, ylim in panels:
            ax.set_facecolor("#111815")
            vals = [float(r[key]) for r in rows]
            bars = ax.bar(labels, vals, color=colors, edgecolor="#2B322F")
            ax.set_title(title, color="#E8EEE9", fontsize=10)
            ax.tick_params(colors="#8D9990", labelsize=8)
            for spine in ax.spines.values():
                spine.set_color("#2B322F")
            if ylim:
                ax.set_ylim(*ylim)
            for b, v in zip(bars, vals):
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    v,
                    f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    color="#E8EEE9",
                    fontsize=8,
                )
        png_cmp = plots_dir / "fair_comparison.png"
        fig.savefig(png_cmp, dpi=140, facecolor="#0A0D0C")
        plt.close(fig)
        exported["comparison_png"] = str(png_cmp.as_posix())

        # Pareto Frontier: Tensor Memory (KB) vs Test Accuracy (%), colored by precision
        prec_colors = {"fp32": "#7BA8E0", "fp16": "#E9AD48", "int8": "#43C98B", "mixed": "#A3B86A"}
        fig2, ax2 = plt.subplots(figsize=(9, 5.2), facecolor="#0A0D0C")
        ax2.set_facecolor("#111815")
        for c in candidates:
            col = prec_colors.get(c["precision"], "#E8EEE9")
            ax2.scatter(
                float(c["tensor_memory_kb"]),
                float(c["test_accuracy_pct"]),
                s=max(40.0, 160.0 / max(0.15, float(c["median_latency_ms"]))),
                color=col,
                alpha=0.9,
                edgecolors="#E8EEE9",
                linewidths=0.6,
            )
            ax2.annotate(
                c["candidate_id"].replace("mlp_", ""),
                (float(c["tensor_memory_kb"]), float(c["test_accuracy_pct"])),
                textcoords="offset points",
                xytext=(5, 4),
                fontsize=7,
                color="#E8EEE9",
            )
        ax2.set_xlabel("Tensor Memory Footprint (KB) — lower is smaller", color="#8D9990")
        ax2.set_ylabel("Held-Out Test Accuracy (%)", color="#8D9990")
        ax2.set_title("SAGE-EDGE Accuracy vs Memory Pareto Landscape (bubble size ∝ 1/latency)", color="#E8EEE9")
        ax2.tick_params(colors="#8D9990")
        ax2.grid(True, color="#2B322F", linestyle="--", alpha=0.5)
        for spine in ax2.spines.values():
            spine.set_color("#2B322F")
        plt.tight_layout()
        png_par = plots_dir / "pareto_frontier.png"
        fig2.savefig(png_par, dpi=140, facecolor="#0A0D0C")
        plt.close(fig2)
        exported["pareto_png"] = str(png_par.as_posix())
    except Exception:
        pass

    return exported


def run_fair_comparison(
    project_root: Path,
    sequence_keys: tuple[str, ...] = DEFAULT_SEQUENCE_KEYS,
    policy_id: str = "balanced",
    repeats_per_phase: int = 10,
    export_files: bool = True,
) -> dict[str, Any]:
    """Execute identical dataset & workload across all 4 modes and export CSV, JSON, plots."""
    split_path = project_root / "artifacts" / "digits_eval_split.npz"
    if not split_path.exists():
        raise FileNotFoundError(f"Missing frozen dataset split: {split_path}")
    split = np.load(split_path)
    x_test = split["x_test"].astype(np.float32)
    y_test = split["y_test"].astype(np.int64)

    host = detect_host_profile()
    energy_probe = probe_energy_sensor(host)
    telemetry = TelemetryCollector(refresh_ms=500)
    telemetry.collect_once()

    sequence = [PROFILES[k] for k in sequence_keys if k in PROFILES]
    modes = [
        ("Static FP32", "mlp_full_fp32"),
        ("Fixed Compression (Pruned FP32)", "mlp_prune35_fp32"),
        ("Fixed Precision (Full INT8)", "mlp_full_int8_channel"),
        (f"SAGE-EDGE Adaptive ({policy_id})", None),
    ]

    summary_rows: list[dict[str, Any]] = []
    all_phases: list[dict[str, Any]] = []
    for label, fixed_id in modes:
        s, phases = _eval_mode_on_workload(
            project_root=project_root,
            telemetry=telemetry,
            x_test=x_test,
            y_test=y_test,
            sequence=sequence,
            mode_name=label,
            fixed_candidate_id=fixed_id,
            policy_id=policy_id,
            repeats_per_phase=repeats_per_phase,
        )
        summary_rows.append(s)
        all_phases.extend(phases)

    ctrl = AdaptiveController(project_root, telemetry)
    results_dir = project_root / "results"
    plots_dir = results_dir / "plots"
    exported: dict[str, str] = {}

    if export_files:
        results_dir.mkdir(parents=True, exist_ok=True)
        csv_path = results_dir / "fair_comparison.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)
        exported["csv"] = str(csv_path.as_posix())

        exported.update(
            _export_plots(plots_dir, summary_rows, ctrl.candidates, energy_probe["energy_source"])
        )

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "host_profile": host,
        "dataset": "sklearn load_digits frozen test split (artifacts/digits_eval_split.npz)",
        "test_samples": int(len(x_test)),
        "repeats_per_phase": repeats_per_phase,
        "profile_sequence": [p["profile_id"] for p in sequence],
        "energy_model": energy_probe,
        "summary": summary_rows,
        "phases": all_phases,
        "exports": exported,
        "provenance": {
            "accuracy": "measured",
            "latency": "measured",
            "memory": "measured",
            "deadline_compliance": "measured_against_simulated_profile_deadlines",
            "energy": energy_probe["energy_source"],
        },
    }
    if export_files:
        json_path = results_dir / "fair_comparison.json"
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        exported["json"] = str(json_path.as_posix())
        payload["exports"] = exported

    return payload
