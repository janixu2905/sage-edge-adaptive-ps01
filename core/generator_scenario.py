"""Non-combat defense-support demo: Remote Diesel Generator Condition Monitoring.

Generates a deterministic, physically motivated synthetic telemetry dataset (clearly
labelled ``provenance = "synthetic"``) representing a remote base power generator
monitored by an edge node. Trains compact FP32, FP16, INT8, and Pruned+INT8 MLP
classifiers and runs a multi-phase resource-constrained adaptation scenario
(normal -> RAM contention -> load surge -> solar reserve -> recovery) while verifying
fault-detection accuracy is preserved.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from core.energy import probe_energy_sensor
from core.models import build_candidate_artifact, forward_artifact, load_artifact, train_mlp_fp32
from core.telemetry import detect_host_profile


GENERATOR_FEATURES: tuple[str, ...] = (
    "vibration_rms_mms",
    "oil_temp_c",
    "coolant_temp_c",
    "rpm_jitter_pct",
    "exhaust_temp_c",
    "battery_voltage_v",
    "load_factor_pct",
    "acoustic_kurtosis",
)

GENERATOR_CLASSES: tuple[str, ...] = (
    "healthy",
    "bearing_wear",
    "thermal_derate",
    "fuel_injector_drift",
)


def generate_synthetic_generator_dataset(
    n_per_class: int = 320, seed: int = 42
) -> dict[str, Any]:
    """Synthesize physically grounded remote generator sensor snapshots (seed-reproducible)."""
    rng = np.random.default_rng(seed)
    xs: list[np.ndarray] = []
    ys: list[int] = []

    for label_idx, cls_name in enumerate(GENERATOR_CLASSES):
        n = n_per_class
        load = rng.uniform(35.0, 85.0, size=n)
        if cls_name == "healthy":
            vib = rng.normal(2.2, 0.45, n)
            oil = rng.normal(82.0, 4.0, n) + 0.08 * (load - 50)
            coolant = rng.normal(86.0, 3.5, n) + 0.06 * (load - 50)
            rpm_j = np.abs(rng.normal(0.35, 0.14, n))
            exhaust = rng.normal(380.0, 22.0, n) + 1.1 * (load - 50)
            batt = rng.normal(27.4, 0.35, n)
            kurt = rng.normal(3.1, 0.35, n)
        elif cls_name == "bearing_wear":
            vib = rng.normal(5.8, 0.9, n)
            oil = rng.normal(92.0, 5.0, n) + 0.08 * (load - 50)
            coolant = rng.normal(88.0, 4.0, n)
            rpm_j = np.abs(rng.normal(0.85, 0.25, n))
            exhaust = rng.normal(390.0, 24.0, n) + 1.0 * (load - 50)
            batt = rng.normal(27.1, 0.4, n)
            kurt = rng.normal(5.6, 0.65, n)
        elif cls_name == "thermal_derate":
            vib = rng.normal(2.8, 0.6, n)
            oil = rng.normal(112.0, 6.0, n) + 0.12 * (load - 50)
            coolant = rng.normal(109.0, 5.0, n) + 0.10 * (load - 50)
            rpm_j = np.abs(rng.normal(0.55, 0.2, n))
            exhaust = rng.normal(465.0, 28.0, n) + 1.2 * (load - 50)
            batt = rng.normal(26.4, 0.5, n)
            kurt = rng.normal(3.5, 0.45, n)
        else:  # fuel_injector_drift
            vib = rng.normal(3.4, 0.7, n)
            oil = rng.normal(86.0, 5.0, n)
            coolant = rng.normal(89.0, 4.5, n)
            rpm_j = np.abs(rng.normal(1.65, 0.40, n))
            exhaust = rng.normal(325.0, 32.0, n) + 0.8 * (load - 50)
            batt = rng.normal(26.8, 0.45, n)
            kurt = rng.normal(4.1, 0.55, n)

        mat = np.column_stack([vib, oil, coolant, rpm_j, exhaust, batt, load, kurt]).astype(np.float32)
        xs.append(mat)
        ys.extend([label_idx] * n)

    X = np.vstack(xs)
    y = np.asarray(ys, dtype=np.int64)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.35, random_state=seed, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=seed, stratify=y_temp
    )
    scaler = StandardScaler().fit(X_train)
    return {
        "x_train": scaler.transform(X_train).astype(np.float32),
        "y_train": y_train,
        "x_val": scaler.transform(X_val).astype(np.float32),
        "y_val": y_val,
        "x_test": scaler.transform(X_test).astype(np.float32),
        "y_test": y_test,
        "raw_test": X_test.astype(np.float32),
        "scaler_mean": scaler.mean_.astype(np.float32),
        "scaler_scale": scaler.scale_.astype(np.float32),
    }


def run_generator_health_demo(
    project_root: Path,
    seed: int = 42,
    save_artifacts: bool = True,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Train compact generator health classifiers & simulate adaptive monitoring."""
    data = generate_synthetic_generator_dataset(n_per_class=320, seed=seed)
    host = detect_host_profile()
    energy_probe = probe_energy_sensor(host)
    watts = float(energy_probe["active_power_watts_baseline"])

    out_root = output_dir or project_root
    gen_dir = out_root / "artifacts" / "generator"
    if save_artifacts:
        gen_dir.mkdir(parents=True, exist_ok=True)

    # Train base compact MLP (8 inputs -> (48, 24) -> 4 fault classes)
    base_w, base_b = train_mlp_fp32(
        data["x_train"],
        data["y_train"],
        hidden_layers=(48, 24),
        max_iter=350,
        seed=seed,
    )

    specs = [
        {"id": "gen_fp32", "precision": "fp32", "gran": "none", "prune": 0.0, "ft": 0},
        {"id": "gen_fp16", "precision": "fp16", "gran": "none", "prune": 0.0, "ft": 0},
        {"id": "gen_int8_channel", "precision": "int8", "gran": "per_channel", "prune": 0.0, "ft": 0},
        {"id": "gen_prune35_int8", "precision": "int8", "gran": "per_channel", "prune": 0.35, "ft": 15},
    ]

    models_info: list[dict[str, Any]] = []
    loaded_arts: dict[str, dict[str, Any]] = {}
    for s in specs:
        art_path = gen_dir / f"{s['id']}.npz"
        built = build_candidate_artifact(
            base_weights=base_w,
            base_biases=base_b,
            architecture_id="generator_mlp_48_24",
            prune_ratio=s["prune"],
            precision=s["precision"],
            quant_granularity=s["gran"],
            svd_rank=None,
            fine_tune_epochs=s["ft"],
            x_train=data["x_train"],
            y_train=data["y_train"],
            artifact_path=art_path,
            compression_method=f"structured_l1_prune_{int(s['prune']*100)}" if s["prune"] > 0 else "none",
        )
        art = load_artifact(art_path)
        loaded_arts[s["id"]] = art
        _ = forward_artifact(art, data["x_test"])
        lats = []
        for _ in range(25):
            t0 = time.perf_counter()
            logits = forward_artifact(art, data["x_test"])
            lats.append((time.perf_counter() - t0) * 1000.0)
        preds = np.argmax(logits, axis=1)
        acc = round(float(np.mean(preds == data["y_test"]) * 100.0), 2)
        # Fault recall (class != 0 "healthy")
        fault_mask = data["y_test"] != 0
        fault_recall = round(float(np.mean((preds[fault_mask] != 0)) * 100.0), 2)
        med_ms = round(float(np.median(lats)), 4)
        p95_ms = round(float(np.percentile(lats, 95)), 4)
        models_info.append(
            {
                "candidate_id": s["id"],
                "precision": s["precision"],
                "quant_granularity": s["gran"],
                "prune_ratio": s["prune"],
                "tensor_memory_kb": float(built["tensor_memory_kb"]),
                "artifact_size_kb": float(built["artifact_size_kb"]),
                "test_accuracy_pct": acc,
                "fault_recall_pct": fault_recall,
                "median_latency_ms": med_ms,
                "p95_latency_ms": p95_ms,
                "energy_per_inference_mj": round(watts * med_ms, 4),
                "energy_source": energy_probe["energy_source"],
            }
        )

    # 5-phase non-combat remote generator maintenance scenario
    phases = [
        {"phase": "nominal_base_load", "label": "Nominal Base Load", "memory_budget_kb": 10.0, "deadline_ms": 1.0, "energy_budget_mj": 10.0},
        {"phase": "multi_sensor_logging", "label": "Multi-Sensor Logging (RAM Tight)", "memory_budget_kb": 3.0, "deadline_ms": 1.0, "energy_budget_mj": 8.0},
        {"phase": "load_transfer_surge", "label": "Load Transfer Surge (Strict Latency)", "memory_budget_kb": 4.0, "deadline_ms": 0.45, "energy_budget_mj": 6.0},
        {"phase": "solar_battery_reserve", "label": "Off-Grid Solar / Battery Reserve", "memory_budget_kb": 2.5, "deadline_ms": 0.80, "energy_budget_mj": 4.5},
        {"phase": "recovery_nominal", "label": "Post-Surge Recovery (Nominal)", "memory_budget_kb": 10.0, "deadline_ms": 1.0, "energy_budget_mj": 10.0},
    ]

    timeline: list[dict[str, Any]] = []
    for idx, ph in enumerate(phases):
        feasible = [
            m for m in models_info
            if m["tensor_memory_kb"] <= ph["memory_budget_kb"]
            and m["p95_latency_ms"] <= ph["deadline_ms"]
            and m["energy_per_inference_mj"] <= ph["energy_budget_mj"]
        ]
        if feasible:
            chosen = max(feasible, key=lambda m: (m["fault_recall_pct"], m["test_accuracy_pct"], -m["tensor_memory_kb"]))
            reason = f"Best feasible model under mem<={ph['memory_budget_kb']}KB, p95<={ph['deadline_ms']}ms, eng<={ph['energy_budget_mj']}mJ"
            feasible_ok = True
        else:
            chosen = min(models_info, key=lambda m: m["tensor_memory_kb"] + m["p95_latency_ms"])
            reason = f"No candidate met all budgets; selected minimum-footprint fallback ({chosen['candidate_id']})"
            feasible_ok = False

        # Run real sample prediction for a faulty generator snapshot in each phase
        sample_idx = int((idx * 17) % len(data["x_test"]))
        x_one = data["x_test"][sample_idx : sample_idx + 1]
        raw_one = data["raw_test"][sample_idx]
        logits = forward_artifact(loaded_arts[chosen["candidate_id"]], x_one)
        pred_idx = int(np.argmax(logits[0]))
        true_idx = int(data["y_test"][sample_idx])
        probs = np.exp(logits[0] - np.max(logits[0]))
        conf = round(float(probs[pred_idx] / np.sum(probs)) * 100.0, 1)

        timeline.append(
            {
                "step": idx + 1,
                "phase": ph["phase"],
                "label": ph["label"],
                "selected_candidate_id": chosen["candidate_id"],
                "precision": chosen["precision"],
                "feasible": feasible_ok,
                "reason": reason,
                "test_accuracy_pct": chosen["test_accuracy_pct"],
                "fault_recall_pct": chosen["fault_recall_pct"],
                "tensor_memory_kb": chosen["tensor_memory_kb"],
                "p95_latency_ms": chosen["p95_latency_ms"],
                "sample_prediction": {
                    "true_state": GENERATOR_CLASSES[true_idx],
                    "predicted_state": GENERATOR_CLASSES[pred_idx],
                    "correct": pred_idx == true_idx,
                    "confidence_pct": conf,
                    "sensors": {
                        GENERATOR_FEATURES[i]: round(float(raw_one[i]), 2)
                        for i in range(len(GENERATOR_FEATURES))
                    },
                },
            }
        )

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "scenario": "Remote Diesel Generator Health Monitoring (Non-Combat Defense-Support)",
        "provenance": {
            "dataset": "synthetic",
            "profile_constraints": "simulated",
            "accuracy_and_latency": "measured",
            "energy": energy_probe["energy_source"],
        },
        "features": list(GENERATOR_FEATURES),
        "classes": list(GENERATOR_CLASSES),
        "dataset_summary": {
            "seed": seed,
            "train_samples": int(len(data["x_train"])),
            "val_samples": int(len(data["x_val"])),
            "test_samples": int(len(data["x_test"])),
        },
        "models": models_info,
        "timeline": timeline,
    }
    out_path = out_root / "results" / "generator_demo.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
