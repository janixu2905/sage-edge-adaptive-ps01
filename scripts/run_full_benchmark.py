"""Reproducible full benchmark suite for PC and Raspberry Pi 4 Model B (ARM64).

Separates model loading time from inference time, measures batch=1 and batch=eval
p50/p95 latency, throughput, memory, temperature, energy provenance, concurrent
EDF workload scheduling, 4-mode fair comparison (CSV/JSON/PNG/SVG), and the
non-combat remote generator health-monitoring scenario.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys
import time
import tracemalloc

import numpy as np
import psutil

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.comparison import run_fair_comparison
from core.controller import AdaptiveController, PROFILES
from core.energy import EnergyMeter, probe_energy_sensor
from core.generator_scenario import run_generator_health_demo
from core.inference_engine import InferenceEngine
from core.models import forward_artifact, load_artifact
from core.registry import CandidateRegistry
from core.scheduler import WorkloadScheduler
from core.telemetry import (
    TelemetryCollector,
    _read_cpu_temperature_c,
    detect_host_profile,
    read_pi_throttled_flags,
)


def _software_versions() -> dict[str, str]:
    vers = {
        "python": platform.python_version(),
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "numpy": np.__version__,
        "psutil": psutil.__version__,
    }
    try:
        import sklearn
        vers["scikit_learn"] = sklearn.__version__
    except Exception:
        vers["scikit_learn"] = "unavailable"
    return vers


def benchmark_candidates_detailed(
    project_root: Path,
    warmup_runs: int = 5,
    timed_runs: int = 40,
) -> list[dict]:
    reg = CandidateRegistry(project_root)
    split = np.load(project_root / "artifacts" / "digits_eval_split.npz")
    x_val = split["x_val"].astype(np.float32)
    y_val = split["y_val"].astype(np.int64)
    x_test = split["x_test"].astype(np.float32)
    y_test = split["y_test"].astype(np.int64)
    x_one = x_test[:1]
    proc = psutil.Process()
    meter = EnergyMeter()

    rows: list[dict] = []
    for cand in reg.verified_candidates():
        art_path = project_root / cand["artifact_path"]
        temp_start, temp_prov = _read_cpu_temperature_c()
        rss_before = proc.memory_info().rss / (1024 * 1024)

        # 1. Separate model load time measurement (3 reloads, median)
        load_times = []
        for _ in range(3):
            t_l0 = time.perf_counter()
            art = load_artifact(art_path)
            load_times.append((time.perf_counter() - t_l0) * 1000.0)
        load_ms = round(float(np.median(load_times)), 4)
        rss_after = proc.memory_info().rss / (1024 * 1024)

        # 2. Batch=1 single-sample latency
        for _ in range(warmup_runs):
            _ = forward_artifact(art, x_one)
        b1_lats = []
        for _ in range(timed_runs):
            t0 = time.perf_counter()
            _ = forward_artifact(art, x_one)
            b1_lats.append((time.perf_counter() - t0) * 1000.0)

        # 3. Full eval batch latency + peak memory + energy
        for _ in range(warmup_runs):
            _ = forward_artifact(art, x_val)
        eval_lats = []
        tracemalloc.start()
        meter.start()
        for _ in range(timed_runs):
            t0 = time.perf_counter()
            val_logits = forward_artifact(art, x_val)
            eval_lats.append((time.perf_counter() - t0) * 1000.0)
        _, peak_b = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        e_eval = meter.stop(
            num_inferences=timed_runs,
            override_latency_ms=float(np.sum(eval_lats)) if meter.sensor["energy_source"] == "estimated" else None,
        )

        test_logits = forward_artifact(art, x_test)
        val_acc = round(float(np.mean(np.argmax(val_logits, axis=1) == y_val) * 100.0), 2)
        test_acc = round(float(np.mean(np.argmax(test_logits, axis=1) == y_test) * 100.0), 2)
        eval_p50 = round(float(np.median(eval_lats)), 4)
        eval_p95 = round(float(np.percentile(eval_lats, 95)), 4)
        b1_p50 = round(float(np.median(b1_lats)), 4)
        b1_p95 = round(float(np.percentile(b1_lats, 95)), 4)
        throughput = round(len(x_val) / max(eval_p50 / 1000.0, 1e-6), 1)
        temp_end, _ = _read_cpu_temperature_c()

        rows.append(
            {
                "candidate_id": cand["candidate_id"],
                "precision": cand["precision"],
                "quant_granularity": cand["quant_granularity"],
                "compression_method": cand["compression_method"],
                "artifact_size_kb": float(cand["artifact_size_kb"]),
                "tensor_memory_kb": float(cand["tensor_memory_kb"]),
                "mac_count": int(cand["mac_count"]),
                "val_accuracy_pct": val_acc,
                "test_accuracy_pct": test_acc,
                "load_time_ms": load_ms,
                "batch1_p50_ms": b1_p50,
                "batch1_p95_ms": b1_p95,
                "eval_batch_size": int(len(x_val)),
                "eval_p50_ms": eval_p50,
                "eval_p95_ms": eval_p95,
                "eval_throughput_samples_s": throughput,
                "peak_alloc_mb": round(peak_b / (1024 * 1024), 4),
                "rss_delta_mb": round(max(0.0, rss_after - rss_before), 3),
                "cpu_temp_start_c": temp_start,
                "cpu_temp_end_c": temp_end,
                "temp_provenance": temp_prov,
                "energy_per_eval_mj": e_eval.energy_mj,
                "energy_source": e_eval.energy_source,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="SAGE-EDGE Reproducible Full Benchmark")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--trials", type=int, default=40)
    parser.add_argument("--repeats-per-phase", type=int, default=10)
    parser.add_argument("--skip-generator", action="store_true")
    args = parser.parse_args()

    host = detect_host_profile()
    throttled_hex, throttled_flags, throttled_prov = read_pi_throttled_flags()
    energy_probe = probe_energy_sensor(host)
    print(f"[benchmark] Host: {host['target_label']} | Energy sensor: {energy_probe['sensor_name']} ({energy_probe['energy_source']})")

    cand_rows = benchmark_candidates_detailed(PROJECT_ROOT, warmup_runs=args.warmup, timed_runs=args.trials)
    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / "benchmark_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(cand_rows[0].keys()))
        writer.writeheader()
        writer.writerows(cand_rows)
    print(f"[benchmark] Wrote {len(cand_rows)} candidate rows -> {csv_path}")

    # Fair 4-mode comparison with real inference + plots
    cmp = run_fair_comparison(
        PROJECT_ROOT,
        repeats_per_phase=args.repeats_per_phase,
        export_files=True,
    )
    print("[benchmark] Fair 4-mode comparison complete:")
    for r in cmp["summary"]:
        print(
            f"  {r['strategy']:34s} | acc={r['avg_test_accuracy_pct']:5.2f}% | "
            f"p50_sum={r['total_median_latency_ms']:6.3f}ms | "
            f"feas_comp={r['feasible_phases_compliance_pct']:5.1f}% | "
            f"mem_viol={r['memory_violations']} | "
            f"switches={r['auto_switches']} | "
            f"eng={r['total_energy_mj']:6.2f}mJ ({r['energy_source']})"
        )

    # Concurrent EDF workload scheduling demo with controller response hook
    tel = TelemetryCollector(refresh_ms=500)
    tel.start()
    try:
        ctrl = AdaptiveController(PROJECT_ROOT, tel)
        ctrl.step(PROFILES["normal"], policy_id="balanced", log_event=False)
        sched = WorkloadScheduler(ctrl.engine, tel, max_queue_size=64)
        split = np.load(PROJECT_ROOT / "artifacts" / "digits_eval_split.npz")
        x_test = split["x_test"].astype(np.float32)

        def _hook(q_depth: int, misses_so_far: int) -> dict | None:
            if q_depth >= 4 or misses_so_far >= 2:
                dec = ctrl.step(PROFILES["strict_deadline"], policy_id="latency_first", log_event=False)
                return {
                    "trigger": f"queue={q_depth},misses={misses_so_far}",
                    "selected": dec["event"]["selected_candidate_id"],
                    "switch_reason": dec["event"]["switch_reason"],
                }
            return None

        conc = sched.run_concurrent_workload(
            x_test, num_tasks=24, arrival_interval_ms=0.5, controller_hook=_hook, seed=42
        )
        print(
            f"[benchmark] Concurrent EDF: {conc['tasks_executed']} tasks | "
            f"misses={conc['deadline_miss_count']} ({conc['deadline_compliance_pct']}% compliant) | "
            f"tput={conc['throughput_tasks_s']} tasks/s | "
            f"p50={conc['p50_inference_ms']}ms p95={conc['p95_inference_ms']}ms | "
            f"ctrl_responses={len(conc['controller_responses'])}"
        )
    finally:
        tel.stop()

    gen_result = None
    if not args.skip_generator:
        gen_result = run_generator_health_demo(PROJECT_ROOT, seed=42, save_artifacts=True)
        print(f"[benchmark] Generator demo complete ({len(gen_result['models'])} models, {len(gen_result['timeline'])} phases).")

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "host_profile": host,
        "software_versions": _software_versions(),
        "pi_throttled": {
            "hex": throttled_hex,
            "flags": throttled_flags,
            "provenance": throttled_prov,
        },
        "energy_model": energy_probe,
        "hardware_validation_status": (
            "verified_on_raspberry_pi_4" if host.get("is_raspberry_pi") else "pending_physical_pi4_run"
        ),
        "candidates": cand_rows,
        "fair_comparison_summary": cmp["summary"],
        "fair_comparison_exports": cmp["exports"],
        "concurrent_edf": {k: v for k, v in conc.items() if k != "tasks"},
        "generator_demo_summary": (
            {"models": gen_result["models"], "timeline": gen_result["timeline"]}
            if gen_result
            else None
        ),
    }
    report_path = results_dir / "benchmark_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[benchmark] Full report saved -> {report_path}")


if __name__ == "__main__":
    main()
