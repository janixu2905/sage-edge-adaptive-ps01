"""Repeatable Raspberry Pi 4 benchmark script writing candidate_manifest_pi4.json.

Never overwrites PC/Windows candidate_manifest.json and never labels PC timings as Pi results.
Measures:
- Warmup + repeated trials for BOTH batch=1 and batch=32
- Separate model load_time_ms vs inference latency (p50/p95)
- Accuracy on frozen artifacts/digits_eval_split.npz
- Peak allocation memory (tracemalloc)
- SoC temperature before and after
- Linux CPU scaling_governor & vcgencmd throttling flags
- Git commit, verified artifact SHA-256 hashes, and energy_source (estimated unless real meter attached)
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import tracemalloc
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.benchmarks import benchmark_candidate_artifact
from core.energy import EnergyMeter, probe_energy_sensor
from core.host_info import detect_host_info
from core.models import forward_artifact, load_artifact
from core.telemetry import _read_cpu_temperature_c, read_cpu_governor, read_pi_throttled_flags


def _git_commit(root: Path) -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        out = (proc.stdout or "").strip()
        return out if (proc.returncode == 0 and out) else "unavailable"
    except Exception:
        return "unavailable"


def _time_batch(art: dict[str, Any], x_batch: np.ndarray, warmup: int, trials: int) -> dict[str, float]:
    for _ in range(warmup):
        _ = forward_artifact(art, x_batch)
    lats: list[float] = []
    tracemalloc.start()
    for _ in range(trials):
        t0 = time.perf_counter()
        _ = forward_artifact(art, x_batch)
        lats.append((time.perf_counter() - t0) * 1000.0)
    _, peak_b = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    arr = np.asarray(lats, dtype=np.float64)
    return {
        "p50_ms": round(float(np.median(arr)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "peak_memory_mb": round(peak_b / (1024 * 1024), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="SAGE-EDGE Raspberry Pi 4 Benchmark Runner")
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--output-manifest", default=None, help="Override output manifest path")
    parser.add_argument(
        "--allow-non-pi-dry-run",
        action="store_true",
        help="Allow running script logic on non-Pi host into a separate dry-run file (NEVER writes candidate_manifest_pi4.json).",
    )
    args = parser.parse_args()

    host = detect_host_info(include_live_stats=True)
    if not host["is_raspberry_pi"] and not args.allow_non_pi_dry_run:
        print(
            f"[benchmark_pi4] Refusing to write candidate_manifest_pi4.json on non-Pi host: "
            f"{host['target_label']}.\n"
            "Run this script directly on Raspberry Pi 4 hardware, or pass --allow-non-pi-dry-run "
            "to smoke-test the script into a separate dry-run JSON."
        )
        raise SystemExit(2)

    out_manifest = (
        Path(args.output_manifest)
        if args.output_manifest
        else (
            PROJECT_ROOT / "artifacts" / "candidate_manifest_pi4.json"
            if host["is_raspberry_pi"]
            else PROJECT_ROOT / "results" / "pi4_script_dry_run.json"
        )
    )

    ref_manifest_path = PROJECT_ROOT / "artifacts" / "candidate_manifest_pi4.json"
    if not ref_manifest_path.exists():
        ref_manifest_path = PROJECT_ROOT / "artifacts" / "candidate_manifest.json"
    if not ref_manifest_path.exists():
        raise FileNotFoundError(f"Reference model list not found: {ref_manifest_path}")
    ref_manifest = json.loads(ref_manifest_path.read_text(encoding="utf-8"))
    split = np.load(PROJECT_ROOT / "artifacts" / "digits_eval_split.npz")
    x_val = split["x_val"].astype(np.float32)
    y_val = split["y_val"].astype(np.int64)
    x_test = split["x_test"].astype(np.float32)
    y_test = split["y_test"].astype(np.int64)
    x_b1 = x_test[:1]
    x_b32 = x_test[:32]

    governor, gov_prov = read_cpu_governor()
    throt_hex, throt_flags, throt_prov = read_pi_throttled_flags()
    energy_probe = probe_energy_sensor(host)
    git_commit = _git_commit(PROJECT_ROOT)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    temp_before, temp_prov = _read_cpu_temperature_c()

    baseline_meta = next((c for c in ref_manifest["candidates"] if c["candidate_id"] == "mlp_full_fp32"), ref_manifest["candidates"][0])
    fp32_tensor_kb = float(baseline_meta["tensor_memory_kb"])
    ref_logits = forward_artifact(load_artifact(PROJECT_ROOT / baseline_meta["artifact_path"]), x_val)

    candidates_out: list[dict[str, Any]] = []
    batch_details: list[dict[str, Any]] = []
    artifact_hashes: dict[str, str] = {}

    for meta in ref_manifest["candidates"]:
        art_path = PROJECT_ROOT / meta["artifact_path"]
        actual_sha = hashlib.sha256(art_path.read_bytes()).hexdigest()[:12]
        artifact_hashes[meta["candidate_id"]] = actual_sha
        if meta.get("sha256_short") and actual_sha != meta["sha256_short"]:
            raise ValueError(f"Hash mismatch for {meta['candidate_id']}: {actual_sha} != {meta['sha256_short']}")

        t_l0 = time.perf_counter()
        art = load_artifact(art_path)
        load_ms = round((time.perf_counter() - t_l0) * 1000.0, 4)

        b1 = _time_batch(art, x_b1, args.warmup, args.trials)
        b32 = _time_batch(art, x_b32, args.warmup, args.trials)
        rec, _, _ = benchmark_candidate_artifact(
            candidate_meta=meta,
            artifact_path=art_path,
            x_val=x_val,
            y_val=y_val,
            x_test=x_test,
            y_test=y_test,
            ref_val_logits=None if meta["candidate_id"] == baseline_meta["candidate_id"] else ref_logits,
            fp32_baseline_tensor_kb=fp32_tensor_kb,
            benchmark_run_id=run_id,
            warmup_runs=args.warmup,
            timed_runs=args.trials,
        )
        candidates_out.append(rec.to_dict())
        batch_details.append(
            {
                "candidate_id": meta["candidate_id"],
                "load_time_ms": load_ms,
                "batch1": b1,
                "batch32": b32,
                "test_accuracy_pct": rec.test_accuracy_pct,
                "energy_source": rec.energy_source,
            }
        )
        print(
            f"  {meta['candidate_id']:28s} | load={load_ms:6.3f}ms | "
            f"b1_p50={b1['p50_ms']:6.3f}ms b32_p50={b32['p50_ms']:6.3f}ms | "
            f"acc={rec.test_accuracy_pct:5.2f}% | energy={rec.energy_source}"
        )

    temp_after, _ = _read_cpu_temperature_c()
    payload = {
        "schema_version": "1.0.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "host_class": host["host_class"] if host["is_raspberry_pi"] else "dry_run_non_pi",
        "git_commit": git_commit,
        "host_profile": host,
        "cpu_governor": {"value": governor, "provenance": gov_prov},
        "thermal": {
            "temp_before_c": temp_before,
            "temp_after_c": temp_after,
            "provenance": temp_prov,
            "throttled_hex": throt_hex,
            "throttled_flags": throt_flags,
            "throttled_provenance": throt_prov,
        },
        "energy_model": energy_probe,
        "artifact_hashes": artifact_hashes,
        "batch_benchmarks": batch_details,
        "candidates": candidates_out,
    }
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[benchmark_pi4] Saved {len(candidates_out)} candidates -> {out_manifest}")


if __name__ == "__main__":
    main()
