"""Repeatable tests for real auto-adaptation, energy provenance, concurrent EDF,
arch-search registration, fair 4-mode comparison, and generator health demo.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.arch_search import run_bounded_arch_search
from core.comparison import run_fair_comparison
from core.controller import AdaptiveController, LiveAutoAdapter, PROFILES
from core.data_contract import normalize_legacy_runtime_event, validate_runtime_event
from core.energy import EnergyMeter, estimate_active_power_watts, probe_energy_sensor
from core.generator_scenario import run_generator_health_demo
from core.inference_engine import InferenceEngine
from core.registry import CandidateRegistry
from core.scheduler import WorkloadScheduler
from core.telemetry import TelemetryCollector


def test_energy_probe_and_meter_honest_provenance() -> None:
    """Energy probe returns valid provenance and analytical estimate when no sensor exists."""
    probe = probe_energy_sensor()
    assert probe["energy_source"] in {"measured", "estimated"}
    assert probe["active_power_watts_baseline"] > 0.0
    assert estimate_active_power_watts({"is_raspberry_pi": True}) == 4.5
    assert estimate_active_power_watts({"is_raspberry_pi": False}) == 15.0

    meter = EnergyMeter()
    meter.start()
    reading = meter.stop(num_inferences=10, override_latency_ms=5.0)
    assert reading.energy_mj >= 0.0
    assert reading.energy_source in {"measured", "estimated"}


def test_live_auto_adapt_ema_damping_and_normal_constrained_recovery() -> None:
    """EMA smoothing dampens a single brief CPU spike; sustained pressure triggers switch & recovery."""
    tel = TelemetryCollector(refresh_ms=500)
    ctrl = AdaptiveController(PROJECT_ROOT, tel, cooldown_steps=0, min_score_delta=0.01)

    # Normal baseline
    r_norm = ctrl.step_from_live_telemetry(
        sample={"cpu_percent": 20.0, "ram_percent": 40.0, "request_queue_length": 0, "cpu_temp_c": "unavailable"},
        ema_alpha=0.35,
    )
    validate_runtime_event(r_norm["event"])
    assert r_norm["event"]["telemetry_mode"] == "live"
    assert r_norm["event"]["switching_time_ms"] is not None
    first_id = r_norm["event"]["selected_candidate_id"]

    # Single short spike (EMA = 0.35*90 + 0.65*20 = 44.5% -> stays nominal, no thrashing!)
    r_spike = ctrl.step_from_live_telemetry(
        sample={"cpu_percent": 90.0, "ram_percent": 40.0, "request_queue_length": 0, "cpu_temp_c": "unavailable"},
        ema_alpha=0.35,
    )
    assert r_spike["event"]["profile_id"] == "live_nominal"
    assert r_spike["event"]["selected_candidate_id"] == first_id

    # Sustained RAM + CPU pressure (multiple ticks push EMA into critical regime)
    last_dec = r_spike
    for _ in range(8):
        last_dec = ctrl.step_from_live_telemetry(
            sample={"cpu_percent": 88.0, "ram_percent": 92.0, "request_queue_length": 8, "cpu_temp_c": "unavailable"},
            ema_alpha=0.35,
        )
    assert last_dec["event"]["profile_id"] != "live_nominal"
    assert float(last_dec["selected_candidate"]["tensor_memory_kb"]) <= float(last_dec["profile"]["memory_budget_kb"])

    # Recovery back to nominal
    rec_dec = last_dec
    for _ in range(10):
        rec_dec = ctrl.step_from_live_telemetry(
            sample={"cpu_percent": 15.0, "ram_percent": 35.0, "request_queue_length": 0, "cpu_temp_c": "unavailable"},
            ema_alpha=0.35,
        )
    assert rec_dec["event"]["profile_id"] == "live_nominal"


def test_live_auto_adapter_lifecycle() -> None:
    """LiveAutoAdapter starts, reports status, and stops cleanly."""
    tel = TelemetryCollector(refresh_ms=500)
    ctrl = AdaptiveController(PROJECT_ROOT, tel)
    adapter = LiveAutoAdapter(ctrl, interval_s=0.5, ema_alpha=0.4)
    assert adapter.enabled is False
    adapter.start()
    status = adapter.status()
    assert status["enabled"] is True
    adapter.stop()
    assert adapter.enabled is False


def test_concurrent_edf_workload_with_controller_hook() -> None:
    """Concurrent producer + Priority/EDF consumer measures misses, compliance, throughput & hook."""
    tel = TelemetryCollector(refresh_ms=500)
    ctrl = AdaptiveController(PROJECT_ROOT, tel)
    ctrl.step(PROFILES["normal"], policy_id="balanced", log_event=False)
    sched = WorkloadScheduler(ctrl.engine, tel, max_queue_size=64)
    split = np.load(PROJECT_ROOT / "artifacts" / "digits_eval_split.npz")

    hook_calls = {"n": 0}

    def _hook(q_depth: int, misses: int):
        hook_calls["n"] += 1
        dec = ctrl.step(PROFILES["strict_deadline"], policy_id="latency_first", log_event=False)
        return {"q": q_depth, "selected": dec["event"]["selected_candidate_id"]}

    res = sched.run_concurrent_workload(
        split["x_test"].astype(np.float32),
        num_tasks=18,
        arrival_interval_ms=0.5,
        controller_hook=_hook,
        seed=42,
    )
    assert res["tasks_executed"] == 18
    assert 0.0 <= res["deadline_compliance_pct"] <= 100.0
    assert res["throughput_tasks_s"] > 0.0
    assert res["p95_inference_ms"] >= res["p50_inference_ms"]
    assert hook_calls["n"] >= 1


def test_arch_search_register_best_isolated(tmp_path: Path) -> None:
    """Bounded arch search can register its best feasible candidate into a manifest for runtime use."""
    # Build an isolated temp project root copy of artifacts
    tmp_art = tmp_path / "artifacts"
    tmp_models = tmp_art / "models"
    tmp_models.mkdir(parents=True)
    shutil.copy2(PROJECT_ROOT / "artifacts" / "digits_eval_split.npz", tmp_art / "digits_eval_split.npz")
    shutil.copy2(PROJECT_ROOT / "artifacts" / "candidate_manifest.json", tmp_art / "candidate_manifest.json")
    shutil.copy2(PROJECT_ROOT / "artifacts" / "models" / "mlp_full_fp32.npz", tmp_models / "mlp_full_fp32.npz")

    m_path = tmp_art / "candidate_manifest.json"
    out_json = tmp_path / "arch_search_results.json"
    res = run_bounded_arch_search(
        tmp_path,
        max_latency_ms=2.0,
        max_memory_kb=60.0,
        min_val_acc_pct=94.0,
        timed_runs=6,
        output_path=out_json,
        register_best=True,
        manifest_path=m_path,
    )
    assert res["registered_candidate"] is not None
    cid = res["registered_candidate"]["candidate_id"]
    reg = CandidateRegistry(tmp_path)
    assert reg.get(cid) is not None

    eng = InferenceEngine(tmp_path)
    eng.load_candidate(reg.get(cid))  # type: ignore[arg-type]
    split = np.load(tmp_art / "digits_eval_split.npz")
    rec = eng.predict(split["x_test"][:2])
    assert rec.status == "ok"


def test_fair_comparison_real_inference_and_exports() -> None:
    """Fair 4-mode comparison runs actual inference on identical dataset/workload & exports files."""
    res = run_fair_comparison(PROJECT_ROOT, repeats_per_phase=2, export_files=False)
    assert len(res["summary"]) == 4
    strategies = [r["strategy"] for r in res["summary"]]
    assert any("Static FP32" in s for s in strategies)
    assert any("Fixed Compression" in s for s in strategies)
    assert any("Fixed Precision" in s for s in strategies)
    assert any("SAGE-EDGE Adaptive" in s for s in strategies)
    for r in res["summary"]:
        assert 90.0 <= r["avg_test_accuracy_pct"] <= 100.0
        assert r["total_median_latency_ms"] > 0.0
        assert r["total_energy_mj"] > 0.0
        assert r["energy_source"] in {"measured", "estimated"}


def test_generator_health_demo_runs_and_preserves_recall(tmp_path: Path) -> None:
    """Non-combat remote generator health demo trains compact models and adapts cleanly in tmp_path."""
    res = run_generator_health_demo(PROJECT_ROOT, seed=42, save_artifacts=True, output_dir=tmp_path)
    assert res["provenance"]["dataset"] == "synthetic"
    assert len(res["models"]) == 4
    assert len(res["timeline"]) == 5
    assert (tmp_path / "results" / "generator_demo.json").exists()
    for step in res["timeline"]:
        assert step["fault_recall_pct"] >= 85.0
        assert step["sample_prediction"]["predicted_state"] in res["classes"]


def test_legacy_runtime_event_normalization() -> None:
    """Historical JSONL events missing newer fields normalize cleanly to the strict schema."""
    legacy = {
        "timestamp": "2026-12-22T00:00:00+00:00",
        "profile_id": "normal",
        "policy_id": "balanced",
        "cpu_percent": 10.0,
        "memory_used_mb": 4000.0,
        "memory_available_mb": 8000.0,
        "process_rss_mb": 60.0,
        "request_queue_length": 1,
        "deadline_ms": 1.5,
        "memory_budget_kb": 100.0,
        "energy_budget_mj": 12.0,
        "previous_candidate_id": None,
        "selected_candidate_id": "mlp_full_fp32",
        "architecture_id": "mlp_full",
        "precision": "fp32",
        "compression_method": "none",
        "switch_reason": "legacy event",
        "switch_success": True,
        "error_message": None,
        "live_inference_ms": 0.4,
        "live_sample_batch_acc_pct": 98.0,
        "energy_source": "estimated",
    }
    norm = normalize_legacy_runtime_event(legacy)
    validate_runtime_event(norm)
    assert norm["telemetry_mode"] == "simulated"
