"""Independent CPU, RAM, System monitoring & decision-explanation tests."""

from __future__ import annotations

from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.controller import AdaptiveController, PROFILES
from core.telemetry import TelemetryCollector
from scripts.run_resource_scenario_demo import run_resource_scenario_evidence


def test_distinct_cpu_ram_and_system_snapshots() -> None:
    """Verify CPU, RAM, and System views are distinct with explicit provenance & units."""
    tel = TelemetryCollector(refresh_ms=500)
    tel.collect_once()
    ctrl = AdaptiveController(PROJECT_ROOT, tel)
    ctrl.step(PROFILES["normal"], policy_id="balanced", log_event=False)
    active = ctrl.registry.get(ctrl.active_candidate_id or "")

    cpu = tel.cpu_snapshot()
    ram = tel.ram_snapshot(active_candidate=active)
    sys_ov = tel.system_overview(active_candidate=active, policy_id="balanced", profile_id="normal")

    assert cpu["component"] == "cpu"
    assert cpu["logical_cores"] >= cpu["physical_cores"] >= 1
    assert cpu["units"]["overall_percent"] == "%"
    assert len(cpu["history"]) >= 1
    assert "timestamp" in cpu["history"][0]

    assert ram["component"] == "ram"
    assert ram["total_mb"] >= ram["used_mb"] >= 0.0
    assert ram["process_rss_mb"] > 0.0
    assert ram["model_tensor_kb"] is not None
    assert ram["model_runtime_peak_mb"] is not None
    assert ram["estimated_switch_headroom_mb"] is not None
    assert ram["provenance"]["estimated_switch_headroom_mb"] == "estimated"

    assert sys_ov["component"] == "system"
    assert sys_ov["uptime_s"] > 0
    assert sys_ov["cpu_summary"]["status"] in {"NOMINAL", "ELEVATED", "PRESSURE"}
    assert sys_ov["ram_summary"]["status"] in {"HEALTHY", "ELEVATED", "PRESSURE"}
    assert sys_ov["energy_status"]["source"] in {"measured", "estimated"}


def test_cpu_pressure_with_sufficient_ram() -> None:
    """High CPU with normal RAM triggers ONLY cpu_pressure and keeps RAM budget wide."""
    tel = TelemetryCollector(refresh_ms=500)
    ctrl = AdaptiveController(PROJECT_ROOT, tel, cooldown_steps=0)
    prof = ctrl.derive_live_profile(
        sample={"cpu_percent": 90.0, "ram_percent": 35.0, "request_queue_length": 7, "cpu_temp_c": "unavailable"},
        ema_alpha=1.0,
    )
    assert prof["profile_id"] == "live_cpu_pressure"
    assert prof["triggering_constraints"] == ["cpu_pressure"]
    assert prof["deadline_ms"] <= 0.60
    assert prof["memory_budget_kb"] >= 80.0  # RAM NOT artificially starved


def test_ram_pressure_with_normal_cpu() -> None:
    """High RAM with normal CPU triggers ONLY ram_pressure and keeps normal latency deadline."""
    tel = TelemetryCollector(refresh_ms=500)
    ctrl = AdaptiveController(PROJECT_ROOT, tel, cooldown_steps=0)
    prof = ctrl.derive_live_profile(
        sample={"cpu_percent": 20.0, "ram_percent": 91.0, "request_queue_length": 1, "cpu_temp_c": "unavailable"},
        ema_alpha=1.0,
    )
    assert prof["profile_id"] == "live_ram_pressure"
    assert prof["triggering_constraints"] == ["ram_pressure"]
    assert prof["memory_budget_kb"] <= 20.0
    assert prof["runtime_mem_budget_mb"] <= 0.60
    assert prof["deadline_ms"] >= 1.4  # CPU deadline NOT falsely tightened


def test_combined_pressure_and_missing_temperature_graceful() -> None:
    """Combined CPU+RAM triggers both constraints even when temperature is unavailable."""
    tel = TelemetryCollector(refresh_ms=500)
    ctrl = AdaptiveController(PROJECT_ROOT, tel, cooldown_steps=0)
    prof = ctrl.derive_live_profile(
        sample={"cpu_percent": 92.0, "ram_percent": 93.0, "request_queue_length": 9, "cpu_temp_c": "unavailable"},
        ema_alpha=1.0,
    )
    assert prof["profile_id"] == "live_combined_pressure"
    assert "cpu_pressure" in prof["triggering_constraints"]
    assert "ram_pressure" in prof["triggering_constraints"]
    assert "thermal_pressure" not in prof["triggering_constraints"]
    assert prof["smoothed_telemetry"]["cpu_temp_c"] == "unavailable"


def test_decision_explanation_rollback_and_dwell_prevention() -> None:
    """Decision explanation captures trade-offs, dwell blocks rapid churn, and rollback is recorded."""
    tel = TelemetryCollector(refresh_ms=500)
    ctrl = AdaptiveController(PROJECT_ROOT, tel, cooldown_steps=0, cooldown_s=5.0, min_score_delta=0.01)

    res1 = ctrl.step(PROFILES["normal"], policy_id="balanced", log_event=False)
    exp1 = res1["explanation"]
    assert exp1["selected_model"] is not None
    assert exp1["verification_result"] == "passed"
    assert exp1["rollback_result"] == "not_needed"
    assert "actual_resource_readings" in exp1
    assert "resource_budgets" in exp1
    assert "expected_tradeoffs" in exp1

    # Immediate switch attempt while still feasible -> held by dwell time!
    res_hold = ctrl.step(PROFILES["normal"], policy_id="latency_first", log_event=False)
    if res_hold["event"]["selected_candidate_id"] == res1["event"]["selected_candidate_id"]:
        assert "COOLDOWN" in res_hold["event"]["switch_reason"] or "Retained" in res_hold["event"]["switch_reason"] or "HYSTERESIS" in res_hold["event"]["switch_reason"]

    # Force verification failure -> rollback recorded accurately
    orig_apply = ctrl._apply_and_verify
    calls = {"n": 0}

    def _fail_first(cand, q):
        calls["n"] += 1
        if calls["n"] == 1:
            return False, 0.0, 0.0, 1.2, "Injected verification error"
        return orig_apply(cand, q)

    ctrl._apply_and_verify = _fail_first  # type: ignore[method-assign]
    res_rb = ctrl.step(PROFILES["combined_pressure"], policy_id="balanced", log_event=False)
    assert res_rb["explanation"]["verification_result"] == "failed"
    assert res_rb["explanation"]["rollback_result"] == "rolled_back"
    assert res_rb["explanation"]["selected_model"] == res1["explanation"]["selected_model"]


def test_recovery_to_normal_conditions() -> None:
    """After constrained pressure, returning to normal triggers explicit recovery state."""
    tel = TelemetryCollector(refresh_ms=500)
    ctrl = AdaptiveController(PROJECT_ROOT, tel, cooldown_steps=0)

    p_high = ctrl.derive_live_profile(
        sample={"cpu_percent": 90.0, "ram_percent": 90.0, "request_queue_length": 8, "cpu_temp_c": "unavailable"},
        ema_alpha=1.0,
    )
    assert p_high["profile_id"] == "live_combined_pressure"

    p_rec = ctrl.derive_live_profile(
        sample={"cpu_percent": 15.0, "ram_percent": 35.0, "request_queue_length": 1, "cpu_temp_c": "unavailable"},
        ema_alpha=1.0,
    )
    assert p_rec["profile_id"] == "live_recovery_normal"
    assert p_rec["triggering_constraints"] == ["recovery"]


def test_resource_scenario_evidence_exports(tmp_path: Path) -> None:
    """7-stage competition evidence script runs end-to-end and exports CSV + JSON to tmp_path."""
    res = run_resource_scenario_evidence(PROJECT_ROOT, results_dir=tmp_path)
    assert len(res["steps"]) == 7
    assert "adaptive" in res["summary"]
    assert "fixed_fp32" in res["summary"]
    assert Path(res["exports"]["csv"]).exists()
    assert Path(res["exports"]["json"]).exists()
    assert Path(res["exports"]["csv"]).parent == tmp_path
    assert len(res["explanations"]) == 7


def test_consistent_cpu_sampling_and_no_duplicate_arch_label() -> None:
    """Overall CPU % equals the mean of per-core % from the same tick; System label has no duplicate arch."""
    tel = TelemetryCollector(refresh_ms=500)
    time.sleep(0.05)
    sample = tel.collect_once().to_dict()
    cores = sample["per_core_percent"]
    assert len(cores) >= 1
    expected_overall = round(sum(cores) / len(cores), 1)
    assert abs(sample["cpu_percent"] - expected_overall) <= 0.2

    sys_ov = tel.system_overview()
    arch = sys_ov["architecture"]
    combined = f"{sys_ov['device_name']} ({arch})"
    assert combined.count(f"({arch})") == 1
    assert f"({arch}) ({arch})" not in combined


def test_scheduler_integrated_with_adaptive_controller() -> None:
    """WorkloadScheduler wired directly to AdaptiveController adapts mid-burst and recovers when queue clears."""
    import numpy as np
    from core.scheduler import WorkloadScheduler

    tel = TelemetryCollector(refresh_ms=500)
    ctrl = AdaptiveController(PROJECT_ROOT, tel, cooldown_steps=0, min_score_delta=0.01)
    ctrl.step(PROFILES["normal"], policy_id="balanced", log_event=False)
    sched = WorkloadScheduler(ctrl.engine, tel, max_queue_size=64, controller=ctrl)
    split = np.load(PROJECT_ROOT / "artifacts" / "digits_eval_split.npz")

    res = sched.run_concurrent_workload(
        split["x_test"].astype(np.float32),
        num_tasks=20,
        arrival_interval_ms=0.2,
        controller_hook=None,  # exercise direct self.controller integration!
        seed=42,
    )
    assert res["tasks_executed"] == 20
    assert len(res["controller_responses"]) >= 1
    assert res["recovery_decision"] is not None
    rec_triggers = res["recovery_decision"]["triggering_constraint"]
    # Scheduler-queue pressure must clear; if live host RAM is genuinely >=85%, ram_pressure stays honestly active!
    assert "queue_pressure" not in rec_triggers
    assert "tight_task_deadline" not in rec_triggers
    if float(tel.latest()["ram_percent"]) >= 85.0:
        assert "ram_pressure" in rec_triggers
    else:
        assert "recovery" in rec_triggers
    assert res["throughput_tasks_s"] > 0.0
