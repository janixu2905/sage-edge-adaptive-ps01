"""Bounded hardware-aware neural architecture search (reproducible, fixed seed)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import time
import tracemalloc
from typing import Any

import numpy as np

from core.benchmarks import (
    append_experiment_ledger,
    benchmark_candidate_artifact,
    estimate_active_power_watts,
    save_manifest,
)
from core.compression import convert_mlp_to_precision
from core.models import (
    build_candidate_artifact,
    compute_mac_count,
    forward_artifact,
    load_artifact,
    prepare_frozen_digits_split,
    train_mlp_fp32,
)
from core.telemetry import detect_host_profile


BOUNDED_SEARCH_SPACE: list[dict[str, Any]] = [
    {"arch_id": "mlp_tiny_32", "hidden_layers": (32,)},
    {"arch_id": "mlp_narrow_64", "hidden_layers": (64,)},
    {"arch_id": "mlp_pyramid_64_32", "hidden_layers": (64, 32)},
    {"arch_id": "mlp_mid_96_48", "hidden_layers": (96, 48)},
    {"arch_id": "mlp_full_128_64", "hidden_layers": (128, 64)},
    {"arch_id": "mlp_deep_48_24_16", "hidden_layers": (48, 24, 16)},
]


def run_bounded_arch_search(
    project_root: Path,
    max_latency_ms: float = 1.5,
    max_memory_kb: float = 55.0,
    min_val_acc_pct: float = 95.0,
    seed: int = 42,
    timed_runs: int = 20,
    output_path: Path | None = None,
    register_best: bool = False,
    manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Evaluate <= 6 compact architectures on frozen split, filter, rank, persist,
    and optionally register the best feasible candidate into candidate_manifest.json.
    """
    split = prepare_frozen_digits_split(project_root / "artifacts" / "digits_eval_split.npz", seed=seed)
    host = detect_host_profile()
    watts = estimate_active_power_watts(host)

    evaluated: list[dict[str, Any]] = []
    trained_map: dict[str, tuple[list[np.ndarray], list[np.ndarray], tuple[int, ...]]] = {}
    for spec in BOUNDED_SEARCH_SPACE:
        layers = tuple(spec["hidden_layers"])
        ws, bs = train_mlp_fp32(
            split["x_train"],
            split["y_train"],
            hidden_layers=layers,
            max_iter=400,
            seed=seed,
        )
        trained_map[spec["arch_id"]] = (ws, bs, layers)
        bundle = convert_mlp_to_precision(ws, bs, precision="fp32", quant_granularity="none")
        art = {
            "metadata": {"layers_meta": bundle["layers_meta"]},
            "arrays": bundle["arrays"],
        }

        # Warmup + timed latency
        _ = forward_artifact(art, split["x_val"])
        times: list[float] = []
        tracemalloc.start()
        for _ in range(timed_runs):
            t0 = time.perf_counter()
            logits = forward_artifact(art, split["x_val"])
            times.append((time.perf_counter() - t0) * 1000.0)
        _, peak_b = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        val_acc = round(float(np.mean(np.argmax(logits, axis=1) == split["y_val"]) * 100.0), 2)
        med_ms = round(float(np.median(times)), 4)
        p95_ms = round(float(np.percentile(times, 95)), 4)
        mem_kb = float(bundle["tensor_memory_kb"])
        macs = compute_mac_count(bundle["layers_meta"], bundle["arrays"])
        est_energy_mj = round(watts * med_ms, 4)

        reject_reasons: list[str] = []
        if p95_ms > max_latency_ms:
            reject_reasons.append(f"p95({p95_ms})>{max_latency_ms}ms")
        if mem_kb > max_memory_kb:
            reject_reasons.append(f"mem({mem_kb})>{max_memory_kb}KB")
        if val_acc < min_val_acc_pct:
            reject_reasons.append(f"val_acc({val_acc})<{min_val_acc_pct}%")

        feasible = len(reject_reasons) == 0
        # Objective: higher val_acc, lower latency & memory
        score = round(val_acc - 4.0 * med_ms - 0.05 * mem_kb, 4) if feasible else -999.0

        evaluated.append(
            {
                "arch_id": spec["arch_id"],
                "hidden_layers": list(layers),
                "mac_count": macs,
                "tensor_memory_kb": mem_kb,
                "validation_accuracy_pct": val_acc,
                "median_latency_ms": med_ms,
                "p95_latency_ms": p95_ms,
                "peak_memory_mb": round(peak_b / (1024 * 1024), 4),
                "energy_per_inference_mj": est_energy_mj,
                "energy_source": "estimated",
                "feasible": feasible,
                "reject_reasons": reject_reasons,
                "objective_score": score,
            }
        )

    evaluated.sort(key=lambda r: (r["feasible"], r["objective_score"]), reverse=True)
    best_arch_id = evaluated[0]["arch_id"] if evaluated and evaluated[0]["feasible"] else None
    registered_candidate: dict[str, Any] | None = None

    if register_best and best_arch_id is not None:
        m_path = manifest_path or (project_root / "artifacts" / "candidate_manifest.json")
        manifest_data = json.loads(m_path.read_text(encoding="utf-8")) if m_path.exists() else {"candidates": []}
        candidates = list(manifest_data.get("candidates", []))
        cid = f"nas_{best_arch_id}_int8_channel"

        ws, bs, _layers = trained_map[best_arch_id]
        rel_art = f"artifacts/models/{cid}.npz"
        abs_art = project_root / rel_art
        built = build_candidate_artifact(
            base_weights=ws,
            base_biases=bs,
            architecture_id=best_arch_id,
            prune_ratio=0.0,
            precision="int8",
            quant_granularity="per_channel",
            svd_rank=None,
            fine_tune_epochs=0,
            x_train=split["x_train"],
            y_train=split["y_train"],
            artifact_path=abs_art,
            compression_method="bounded_arch_search",
        )
        baseline = next((c for c in candidates if c["candidate_id"] == "mlp_full_fp32"), None)
        base_tensor_kb = float(baseline["tensor_memory_kb"]) if baseline else float(built["tensor_memory_kb"])
        ref_logits = (
            forward_artifact(load_artifact(project_root / baseline["artifact_path"]), split["x_val"])
            if baseline and (project_root / baseline["artifact_path"]).exists()
            else None
        )
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        meta = {
            "candidate_id": cid,
            "architecture_id": best_arch_id,
            "compression_level": "nas_quantized",
            "compression_method": "bounded_arch_search",
            "precision": "int8",
            "quant_granularity": "per_channel",
            "fine_tuned": built["fine_tuned"],
            "artifact_path": rel_art,
            "artifact_size_kb": built["artifact_size_kb"],
            "tensor_memory_kb": built["tensor_memory_kb"],
            "mac_count": built["mac_count"],
            "sha256_short": built["sha256_short"],
            "saturation_pct": built["saturation_pct"],
        }
        rec, _, _ = benchmark_candidate_artifact(
            candidate_meta=meta,
            artifact_path=abs_art,
            x_val=split["x_val"],
            y_val=split["y_val"],
            x_test=split["x_test"],
            y_test=split["y_test"],
            ref_val_logits=ref_logits,
            fp32_baseline_tensor_kb=base_tensor_kb,
            benchmark_run_id=run_id,
            warmup_runs=3,
            timed_runs=max(10, timed_runs),
        )
        registered_candidate = rec.to_dict()
        # Replace if already registered with same ID, else append
        candidates = [c for c in candidates if c["candidate_id"] != cid]
        candidates.append(registered_candidate)
        save_manifest(m_path, candidates, host)
        if manifest_path is None:
            append_experiment_ledger(
                project_root / "results" / "experiment_ledger.csv",
                run_id=run_id,
                record=registered_candidate,
                baseline_record=baseline,
                notes=f"Auto-registered from bounded arch search ({best_arch_id})",
            )

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "host_profile": host["target_label"],
        "constraints": {
            "max_latency_ms": max_latency_ms,
            "max_memory_kb": max_memory_kb,
            "min_val_acc_pct": min_val_acc_pct,
        },
        "search_space_size": len(BOUNDED_SEARCH_SPACE),
        "best_arch_id": best_arch_id,
        "registered_candidate": registered_candidate,
        "results": evaluated,
    }
    out_path = output_path or (project_root / "results" / "arch_search_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
