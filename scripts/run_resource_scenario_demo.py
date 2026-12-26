"""Reproducible 7-part competition evidence demo for independent CPU, RAM & System adaptation.

Scenario sequence (simulated resource profiles with clearly labelled provenance,
evaluated with REAL .npz inference on the frozen digits test split):
1. Normal operation
2. CPU pressure (RAM sufficient)
3. RAM pressure (CPU normal)
4. Combined resource pressure (CPU + RAM + energy)
5. Automatic model selection & trade-off explanation
6. Recovery to normal conditions
7. Head-to-head comparison against fixed Static FP32 baseline

Exports:
- results/resource_scenario_evidence.csv
- results/resource_scenario_evidence.json
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.controller import AdaptiveController, PROFILES
from core.energy import probe_energy_sensor
from core.inference_engine import InferenceEngine
from core.telemetry import TelemetryCollector, detect_host_profile


SCENARIO_STEPS: tuple[dict, ...] = (
    {
        "step": 1,
        "name": "Normal operation",
        "profile_id": "normal",
        "sample": {"cpu_percent": 18.0, "ram_percent": 42.0, "request_queue_length": 1, "cpu_temp_c": "unavailable"},
        "provenance": "simulated_inputs",
    },
    {
        "step": 2,
        "name": "CPU pressure (RAM sufficient)",
        "profile_id": "cpu_pressure",
        "sample": {"cpu_percent": 88.0, "ram_percent": 45.0, "request_queue_length": 8, "cpu_temp_c": "unavailable"},
        "provenance": "simulated_inputs",
    },
    {
        "step": 3,
        "name": "Recovery to normal (post-CPU)",
        "profile_id": "recovery_normal",
        "sample": {"cpu_percent": 18.0, "ram_percent": 42.0, "request_queue_length": 1, "cpu_temp_c": "unavailable"},
        "provenance": "simulated_inputs",
    },
    {
        "step": 4,
        "name": "RAM pressure (CPU normal)",
        "profile_id": "memory_constrained",
        "sample": {"cpu_percent": 25.0, "ram_percent": 91.0, "request_queue_length": 2, "cpu_temp_c": "unavailable"},
        "provenance": "simulated_inputs",
    },
    {
        "step": 5,
        "name": "Recovery to normal (post-RAM)",
        "profile_id": "recovery_normal",
        "sample": {"cpu_percent": 18.0, "ram_percent": 42.0, "request_queue_length": 1, "cpu_temp_c": "unavailable"},
        "provenance": "simulated_inputs",
    },
    {
        "step": 6,
        "name": "Combined CPU + RAM pressure",
        "profile_id": "combined_pressure",
        "sample": {"cpu_percent": 90.0, "ram_percent": 92.0, "request_queue_length": 10, "cpu_temp_c": 79.0},
        "provenance": "simulated_inputs",
    },
    {
        "step": 7,
        "name": "Tight deadline adaptive selection",
        "profile_id": "strict_deadline",
        "sample": {"cpu_percent": 82.0, "ram_percent": 50.0, "request_queue_length": 9, "cpu_temp_c": "unavailable"},
        "provenance": "simulated_inputs",
    },
)


def run_resource_scenario_evidence(
    project_root: Path = PROJECT_ROOT,
    results_dir: Path | None = None,
) -> dict:
    host = detect_host_profile()
    energy_probe = probe_energy_sensor(host)
    split = np.load(project_root / "artifacts" / "digits_eval_split.npz")
    x_test = split["x_test"].astype(np.float32)
    y_test = split["y_test"].astype(np.int64)

    tel = TelemetryCollector(refresh_ms=500)
    tel.collect_once()

    # Adaptive run
    adapt_eng = InferenceEngine(project_root, device_id=host["target_label"], max_batch_size=max(512, len(x_test)))
    ctrl = AdaptiveController(project_root, tel, engine=adapt_eng, cooldown_steps=0, min_score_delta=0.01)

    # Fixed baseline run (Static FP32)
    fixed_eng = InferenceEngine(project_root, device_id=host["target_label"], max_batch_size=max(512, len(x_test)))
    fp32_cand = ctrl.registry.get("mlp_full_fp32") or ctrl.candidates[0]
    fixed_load_ms = fixed_eng.load_candidate(fp32_cand)

    rows: list[dict] = []
    explanations: list[dict] = []
    adapt_dl_misses = 0
    adapt_mem_viols = 0
    fixed_dl_misses = 0
    fixed_mem_viols = 0
    adapt_switches = 0
    prev_cid = None

    for item in SCENARIO_STEPS:
        prof = dict(PROFILES[item["profile_id"]])
        prof["telemetry_mode"] = "simulated"
        res = ctrl.step(prof, policy_id="balanced", log_event=False)
        exp = res["explanation"]
        cand = res["selected_candidate"]
        explanations.append(exp)
        if prev_cid is not None and cand["candidate_id"] != prev_cid:
            adapt_switches += 1
        prev_cid = cand["candidate_id"]

        # Run real inference on identical x_test for BOTH Adaptive and Fixed FP32
        a_rec = adapt_eng.predict(x_test, input_reference=f"scen_adapt_{item['step']}")
        f_rec = fixed_eng.predict(x_test, input_reference=f"scen_fixed_{item['step']}")
        a_acc = round(float(np.mean(np.asarray(a_rec.prediction) == y_test) * 100.0), 2) if a_rec.status == "ok" else 0.0
        f_acc = round(float(np.mean(np.asarray(f_rec.prediction) == y_test) * 100.0), 2) if f_rec.status == "ok" else 0.0

        dl = float(prof["deadline_ms"])
        mem_kb = float(prof["memory_budget_kb"])
        a_dl_miss = float(cand["p95_latency_ms"]) > dl
        a_mem_viol = float(cand["tensor_memory_kb"]) > mem_kb
        f_dl_miss = float(fp32_cand["p95_latency_ms"]) > dl
        f_mem_viol = float(fp32_cand["tensor_memory_kb"]) > mem_kb
        adapt_dl_misses += int(a_dl_miss)
        adapt_mem_viols += int(a_mem_viol)
        fixed_dl_misses += int(f_dl_miss)
        fixed_mem_viols += int(f_mem_viol)

        rows.append(
            {
                "step": item["step"],
                "scenario": item["name"],
                "profile_id": item["profile_id"],
                "triggering_constraints": "|".join(exp["triggering_constraint"]),
                "deadline_ms": dl,
                "memory_budget_kb": mem_kb,
                "energy_budget_mj": float(prof["energy_budget_mj"]),
                "adaptive_model": cand["candidate_id"],
                "adaptive_precision": cand["precision"],
                "adaptive_test_acc_pct": a_acc,
                "adaptive_p95_ms": float(cand["p95_latency_ms"]),
                "adaptive_tensor_kb": float(cand["tensor_memory_kb"]),
                "adaptive_switch_ms": exp["switching_time_ms"],
                "adaptive_deadline_met": not a_dl_miss,
                "adaptive_mem_ok": not a_mem_viol,
                "adaptive_verification": exp["verification_result"],
                "fixed_fp32_acc_pct": f_acc,
                "fixed_fp32_p95_ms": float(fp32_cand["p95_latency_ms"]),
                "fixed_fp32_tensor_kb": float(fp32_cand["tensor_memory_kb"]),
                "fixed_fp32_deadline_met": not f_dl_miss,
                "fixed_fp32_mem_ok": not f_mem_viol,
                "energy_source": energy_probe["energy_source"],
                "inputs_provenance": item["provenance"],
            }
        )

    target_results_dir = results_dir or (project_root / "results")
    target_results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = target_results_dir / "resource_scenario_evidence.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "adaptive": {
            "auto_switches": adapt_switches,
            "deadline_misses": adapt_dl_misses,
            "memory_violations": adapt_mem_viols,
            "avg_test_accuracy_pct": round(float(np.mean([r["adaptive_test_acc_pct"] for r in rows])), 2),
        },
        "fixed_fp32": {
            "auto_switches": 0,
            "initial_load_time_ms": fixed_load_ms,
            "deadline_misses": fixed_dl_misses,
            "memory_violations": fixed_mem_viols,
            "avg_test_accuracy_pct": round(float(np.mean([r["fixed_fp32_acc_pct"] for r in rows])), 2),
        },
    }

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "host_profile": host,
        "dataset": "sklearn load_digits frozen test split (315 samples)",
        "energy_model": energy_probe,
        "provenance": {
            "scenario_inputs": "simulated",
            "model_inference_and_accuracy": "measured",
            "switching_time": "measured",
            "energy": energy_probe["energy_source"],
        },
        "summary": summary,
        "steps": rows,
        "explanations": explanations,
        "exports": {
            "csv": str(csv_path.as_posix()),
            "json": str((target_results_dir / "resource_scenario_evidence.json").as_posix()),
        },
    }
    json_path = target_results_dir / "resource_scenario_evidence.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    res = run_resource_scenario_evidence(PROJECT_ROOT)
    print("=== SAGE-EDGE 7-PART RESOURCE SCENARIO EVIDENCE ===")
    for r in res["steps"]:
        print(
            f"[{r['step']}] {r['scenario']:32s} -> {r['adaptive_model']:25s} "
            f"| acc={r['adaptive_test_acc_pct']:5.2f}% | dl_ok={r['adaptive_deadline_met']} "
            f"| mem_ok={r['adaptive_mem_ok']} | fp32_dl={r['fixed_fp32_deadline_met']} fp32_mem={r['fixed_fp32_mem_ok']}"
        )
    s = res["summary"]
    print(
        f"\nAdaptive:   switches={s['adaptive']['auto_switches']} | dl_miss={s['adaptive']['deadline_misses']} "
        f"| mem_viol={s['adaptive']['memory_violations']} | avg_acc={s['adaptive']['avg_test_accuracy_pct']}%"
    )
    print(
        f"Fixed FP32: switches=0 | dl_miss={s['fixed_fp32']['deadline_misses']} "
        f"| mem_viol={s['fixed_fp32']['memory_violations']} | avg_acc={s['fixed_fp32']['avg_test_accuracy_pct']}%"
    )
    print(f"Exported: {res['exports']['csv']} and {res['exports']['json']}")


if __name__ == "__main__":
    main()
