"""Lightweight FastAPI + Uvicorn server for SAGE-EDGE Mission Control."""

from __future__ import annotations

from contextlib import asynccontextmanager
import csv
from datetime import datetime, timezone
import hmac
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any

# Ensure project root is on sys.path when launched as `python dashboard/server.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
from pydantic import BaseModel, Field
import uvicorn

from core.arch_search import run_bounded_arch_search
from core.comparison import run_fair_comparison
from core.benchmarks import (
    append_experiment_ledger,
    benchmark_candidate_artifact,
    save_manifest,
    write_raw_benchmark_csv,
    write_summary_csv,
)
from core.compression import run_precision_matrix_lab
from core.controller import AdaptiveController, LiveAutoAdapter, POLICIES, PROFILES
from core.data_contract import normalize_legacy_runtime_event
from core.energy import probe_energy_sensor
from core.generator_scenario import run_generator_health_demo
from core.models import (
    ARCHITECTURES,
    build_candidate_artifact,
    forward_artifact,
    load_artifact,
    prepare_frozen_digits_split,
    train_mlp_fp32,
)
from core.inference_engine import InferenceEngine
from core.runtime_proxy import RuntimeProxyManager
from core.scheduler import WorkloadScheduler
from core.telemetry import TelemetryCollector, read_load_avg, read_pi_throttled_flags
from core.test_reporting import fallback_error_report, read_junit_report

DASHBOARD_DIR = PROJECT_ROOT / "dashboard"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
RESULTS_DIR = PROJECT_ROOT / "results"
THEME_PATH = DASHBOARD_DIR / "theme_config.json"
CANDIDATE_ID_RE = re.compile(r"^[a-z0-9_-]{1,48}$")
HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
ALLOWED_PALETTE_KEYS: frozenset[str] = frozenset(
    {
        "bg_primary",
        "bg_surface",
        "bg_elevated",
        "border_subtle",
        "text_primary",
        "text_secondary",
        "accent_primary",
        "fp32_color",
        "fp16_color",
        "int8_color",
        "mixed_color",
        "measured_color",
        "estimated_color",
        "simulated_color",
        "unavailable_color",
        "danger_color",
    }
)


def _load_theme() -> dict[str, Any]:
    return json.loads(THEME_PATH.read_text(encoding="utf-8"))


theme_cfg = _load_theme()
telemetry = TelemetryCollector(refresh_ms=int(theme_cfg.get("refresh_ms", 1000)))
controller = AdaptiveController(PROJECT_ROOT, telemetry)
auto_adapter = LiveAutoAdapter(controller, interval_s=2.0, ema_alpha=0.35)
scheduler = WorkloadScheduler(controller.engine, telemetry, controller=controller)
runtime_proxy = RuntimeProxyManager(
    local_runtime_id=str(telemetry.host_profile.get("runtime_id", "local")),
    local_label=str(telemetry.host_profile.get("target_label", "Local Host")),
)
_SAGE_EDGE_TOKEN = os.environ.get("SAGE_EDGE_TOKEN", "").strip()
_last_controller_decision: dict[str, Any] = {}
_last_test_runs: dict[str, dict[str, Any]] = {}


@asynccontextmanager
async def _lifespan(_: FastAPI):
    global _last_controller_decision
    telemetry.start()
    if controller.candidates and controller.active_candidate_id is None:
        try:
            _last_controller_decision = controller.step(
                PROFILES["normal"], policy_id="balanced", log_event=False
            )
        except Exception:
            pass
    try:
        yield
    finally:
        auto_adapter.stop()
        telemetry.stop()


app = FastAPI(title="SAGE-EDGE Mission Control API", version="2.0.0", lifespan=_lifespan)


@app.middleware("http")
async def _optional_token_auth(request: Request, call_next):
    """When SAGE_EDGE_TOKEN env var is set, protect control endpoints (POST /api/*)."""
    if _SAGE_EDGE_TOKEN and request.method == "POST" and request.url.path.startswith("/api/"):
        # Localhost proxy control endpoints stay reachable only with the matching token
        supplied = request.headers.get("X-SAGE-Token", "").strip()
        if not supplied:
            auth = request.headers.get("Authorization", "")
            if auth.lower().startswith("bearer "):
                supplied = auth[7:].strip()
        if not supplied or not hmac.compare_digest(supplied, _SAGE_EDGE_TOKEN):
            return JSONResponse(
                status_code=401,
                content={"detail": "Unauthorized: valid X-SAGE-Token or Bearer token required."},
            )
    return await call_next(request)


class RuntimeSelectRequest(BaseModel):
    mode: str
    pi_base_url: str | None = None
    pi_token: str | None = None


class ProfileRequest(BaseModel):
    profile_id: str
    policy_id: str | None = None


class CustomConstraintRequest(BaseModel):
    profile_id: str = "custom"
    deadline_ms: float = Field(default=1.0, ge=0.01, le=100.0)
    memory_budget_kb: float = Field(default=40.0, ge=0.5, le=500.0)
    energy_budget_mj: float = Field(default=8.0, ge=0.01, le=500.0)
    min_val_acc_pct: float = Field(default=95.0, ge=0.0, le=100.0)
    request_queue_length: int = Field(default=2, ge=1, le=64)
    policy_id: str = "balanced"
    weights: dict[str, float] | None = None


class PolicyRequest(BaseModel):
    policy_id: str


class ThemeUpdateRequest(BaseModel):
    title: str | None = None
    subtitle: str | None = None
    badge_text: str | None = None
    refresh_ms: int | None = Field(default=None, ge=400, le=10000)
    density: str | None = None
    font_scale: float | None = Field(default=None, ge=0.8, le=1.3)
    preset: str | None = None
    palette: dict[str, str] | None = None


class MatrixLabRequest(BaseModel):
    size: int = Field(default=256, ge=32, le=1024)
    repeats: int = Field(default=20, ge=5, le=100)


class ExperimentBuildRequest(BaseModel):
    candidate_id: str
    architecture_id: str = "mlp_full"
    prune_ratio: float = Field(default=0.0, ge=0.0, le=0.8)
    svd_rank: int | None = Field(default=None, ge=0, le=128)
    precision: str = "int8"
    quant_granularity: str = "per_channel"
    fine_tune_epochs: int = Field(default=10, ge=0, le=40)


class InferRequest(BaseModel):
    sample_index: int | None = Field(default=0, ge=0, le=500)
    pixels: list[float] | None = None
    batch_size: int = Field(default=1, ge=1, le=64)
    standardize: bool = False
    compute_mode: str = "blas_fast"


class BurstRequest(BaseModel):
    num_tasks: int = Field(default=12, ge=2, le=48)
    deadline_ms: float = Field(default=5.0, ge=0.1, le=100.0)


class BenchmarkRunRequest(BaseModel):
    candidate_id: str
    warmup_runs: int = Field(default=5, ge=1, le=20)
    measured_runs: int = Field(default=30, ge=5, le=100)


class ArchSearchRequest(BaseModel):
    max_latency_ms: float = Field(default=1.5, ge=0.1, le=50.0)
    max_memory_kb: float = Field(default=55.0, ge=1.0, le=500.0)
    min_val_acc_pct: float = Field(default=95.0, ge=50.0, le=100.0)
    register_best: bool = False


class AutoAdaptToggleRequest(BaseModel):
    enabled: bool
    interval_s: float = Field(default=2.0, ge=0.5, le=30.0)
    ema_alpha: float = Field(default=0.35, ge=0.05, le=1.0)


class ConcurrentBurstRequest(BaseModel):
    num_tasks: int = Field(default=20, ge=4, le=60)
    arrival_interval_ms: float = Field(default=1.0, ge=0.0, le=50.0)
    enable_controller_hook: bool = True


class FairComparisonRequest(BaseModel):
    policy_id: str = "balanced"
    repeats_per_phase: int = Field(default=10, ge=2, le=50)


class TestRunRequest(BaseModel):
    test_id: str


class BoundedStressRequest(BaseModel):
    matrix_size: int = Field(default=256, ge=64, le=384)
    iterations: int = Field(default=12, ge=2, le=30)
    burst_tasks: int = Field(default=8, ge=0, le=24)
    deadline_ms: float = Field(default=2.0, ge=0.2, le=50.0)


ALLOWLISTED_TESTS: dict[str, dict[str, Any]] = {
    "smoke_test": {
        "test_id": "smoke_test",
        "name": "Host Smoke Test",
        "description": "Checks OS/CPU detection, psutil telemetry, quick MLP fit, and 7-path Matrix Lab.",
        "args": ["scripts/run_smoke_test.py"],
    },
    "adaptation_test": {
        "test_id": "adaptation_test",
        "name": "6-Step Adaptation & Baseline Audit",
        "description": "Runs scripted profile transitions (normal → memory → deadline → energy → infeasible → recovery) and compares baselines.",
        "args": ["scripts/run_adaptation_test.py"],
    },
    "pytest_suite": {
        "test_id": "pytest_suite",
        "name": "Pytest Acceptance & Contract Suite",
        "description": "Executes all unit, INT8 overflow-safety, pruning, SVD, rollback, EDF scheduler, arch search, and API tests.",
        "args": ["-m", "pytest", "tests/", "-v", "--tb=short"],
    },
}


def _parse_pytest_cases(output: str) -> list[dict[str, str]]:
    cases: list[dict[str, str]] = []
    pattern = re.compile(r"^(tests/[^\s:]+::[^\s]+)\s+(PASSED|FAILED|ERROR|SKIPPED)", re.MULTILINE)
    for m in pattern.finditer(output):
        cases.append({"name": m.group(1), "status": m.group(2)})
    return cases


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(DASHBOARD_DIR / "index.html")


@app.get("/api/health")
def api_health() -> dict[str, Any]:
    return {
        "status": "ok",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "host": telemetry.host_profile,
        "manifest_status": controller.registry.manifest_status,
        "manifest_filename": controller.registry.manifest_filename,
        "candidates_loaded": len(controller.candidates),
        "active_candidate_id": controller.active_candidate_id,
        "active_profile_id": controller.active_profile_id,
        "active_policy_id": controller.active_policy_id,
    }


@app.get("/api/runtime/status")
def api_runtime_status() -> dict[str, Any]:
    return runtime_proxy.status_snapshot()


@app.post("/api/runtime/select")
def api_runtime_select(req: RuntimeSelectRequest) -> dict[str, Any]:
    try:
        return runtime_proxy.select_mode(
            mode=req.mode,
            pi_base_url=req.pi_base_url,
            pi_token=req.pi_token,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/runtime/test")
def api_runtime_test() -> dict[str, Any]:
    return runtime_proxy.test_pi_connection()


@app.get("/api/theme")
def api_theme() -> dict[str, Any]:
    return _load_theme()


@app.post("/api/theme")
def api_update_theme(req: ThemeUpdateRequest) -> dict[str, Any]:
    current = _load_theme()
    if req.title is not None:
        current["title"] = req.title
    if req.subtitle is not None:
        current["subtitle"] = req.subtitle
    if req.badge_text is not None:
        current["badge_text"] = req.badge_text
    if req.refresh_ms is not None:
        current["refresh_ms"] = int(req.refresh_ms)
        telemetry.refresh_ms = int(req.refresh_ms)
    if req.density in {"compact", "comfortable"}:
        current["density"] = req.density
    if req.font_scale is not None:
        current["font_scale"] = round(float(req.font_scale), 2)
    if req.preset is not None:
        current["preset"] = req.preset
    if req.palette:
        filtered_palette = {
            k: v
            for k, v in req.palette.items()
            if k in ALLOWED_PALETTE_KEYS and isinstance(v, str) and HEX_COLOR_RE.match(v)
        }
        if filtered_palette:
            current.setdefault("palette", {}).update(filtered_palette)
    THEME_PATH.write_text(json.dumps(current, indent=2), encoding="utf-8")
    return current


@app.get("/api/telemetry")
def api_telemetry() -> dict[str, Any]:
    if runtime_proxy.mode == "raspberry_pi":
        return runtime_proxy.proxy_get("/api/telemetry")

    load_avg, load_prov = read_load_avg()
    throttled_hex, throttled_flags, throttled_prov = read_pi_throttled_flags()
    active_cand = controller.registry.get(controller.active_candidate_id) if controller.active_candidate_id else None
    latest = telemetry.latest()
    local_hist = runtime_proxy.record_local_sample(latest)
    return {
        "runtime": runtime_proxy.status_snapshot(),
        "connected": True,
        "stale": False,
        "fallback_used": False,
        "host": telemetry.host_profile,
        "manifest_status": controller.registry.manifest_status,
        "latest": latest,
        "history": local_hist,
        "cpu": telemetry.cpu_snapshot(),
        "ram": telemetry.ram_snapshot(active_candidate=active_cand),
        "system": telemetry.system_overview(
            active_candidate=active_cand,
            policy_id=controller.active_policy_id,
            profile_id=controller.active_profile_id,
        ),
        "active_candidate_id": controller.active_candidate_id,
        "active_profile_id": controller.active_profile_id,
        "active_policy_id": controller.active_policy_id,
        "controller_decision": _last_controller_decision,
        "last_explanation": controller._last_explanation,
        "transitions": controller.transition_history(20),
        "load_avg": load_avg,
        "load_avg_provenance": load_prov,
        "throttled_hex": throttled_hex,
        "throttled_flags": throttled_flags,
        "throttled_provenance": throttled_prov,
    }


@app.get("/api/cpu")
def api_cpu() -> dict[str, Any]:
    if runtime_proxy.mode == "raspberry_pi":
        return runtime_proxy.proxy_get("/api/cpu")
    return telemetry.cpu_snapshot()


@app.get("/api/ram")
def api_ram() -> dict[str, Any]:
    if runtime_proxy.mode == "raspberry_pi":
        return runtime_proxy.proxy_get("/api/ram")
    active_cand = controller.registry.get(controller.active_candidate_id) if controller.active_candidate_id else None
    return telemetry.ram_snapshot(active_candidate=active_cand)


@app.get("/api/system")
def api_system() -> dict[str, Any]:
    if runtime_proxy.mode == "raspberry_pi":
        return runtime_proxy.proxy_get("/api/system")
    active_cand = controller.registry.get(controller.active_candidate_id) if controller.active_candidate_id else None
    return telemetry.system_overview(
        active_candidate=active_cand,
        policy_id=controller.active_policy_id,
        profile_id=controller.active_profile_id,
    )


@app.get("/api/controller/transitions")
def api_controller_transitions(limit: int = 30) -> dict[str, Any]:
    return {
        "last_explanation": controller._last_explanation,
        "transitions": controller.transition_history(limit=limit),
    }


@app.get("/api/evidence/resource_scenario")
def api_resource_scenario_get() -> dict[str, Any]:
    p = RESULTS_DIR / "resource_scenario_evidence.json"
    if not p.exists():
        return {"available": False, "steps": [], "summary": {}}
    data = json.loads(p.read_text(encoding="utf-8"))
    data["available"] = True
    return data


@app.post("/api/evidence/resource_scenario/run")
def api_resource_scenario_run() -> dict[str, Any]:
    from scripts.run_resource_scenario_demo import run_resource_scenario_evidence

    data = run_resource_scenario_evidence(PROJECT_ROOT)
    data["available"] = True
    return data


@app.get("/api/hardware/twin")
def api_hardware_twin() -> dict[str, Any]:
    if runtime_proxy.mode == "raspberry_pi":
        return runtime_proxy.proxy_get("/api/hardware/twin")
    snap = telemetry.hardware_twin_snapshot()
    manifest_host = None
    manifest_path = controller.registry.manifest_path
    if manifest_path.exists():
        try:
            manifest_host = json.loads(manifest_path.read_text(encoding="utf-8")).get("host_profile")
        except Exception:
            pass
    snap["manifest_host_profile"] = manifest_host
    snap["manifest_status"] = controller.registry.manifest_status
    snap["manifest_filename"] = controller.registry.manifest_filename
    snap["active_candidate_id"] = controller.active_candidate_id
    snap["active_profile_id"] = controller.active_profile_id
    snap["active_policy_id"] = controller.active_policy_id
    return snap


@app.get("/api/processes")
def api_processes(limit: int = 30) -> dict[str, Any]:
    return {
        "host": telemetry.host_profile["target_label"],
        "processes": telemetry.list_processes(limit=limit),
        "scheduler": {
            "queue_length": scheduler.queue_length,
            "recent_completed": scheduler.recent_completed(20),
        },
        "provenance": "measured",
    }


@app.post("/api/stress/bounded")
def api_stress_bounded(req: BoundedStressRequest) -> dict[str, Any]:
    """Run a safe bounded matrix + optional scheduler burst to test adaptive response."""
    before = telemetry.collect_once().to_dict()
    t0 = time.perf_counter()
    rng = np.random.default_rng(42)
    a = rng.standard_normal((req.matrix_size, req.matrix_size), dtype=np.float32)
    b = rng.standard_normal((req.matrix_size, req.matrix_size), dtype=np.float32)
    acc = 0.0
    for _ in range(req.iterations):
        # Hard safety cap: never exceed ~2.0 seconds of bounded CPU work
        if time.perf_counter() - t0 > 2.0:
            break
        c = a @ b
        acc += float(c[0, 0])
    during = telemetry.collect_once().to_dict()

    burst_summary = None
    if req.burst_tasks > 0:
        split = prepare_frozen_digits_split(ARTIFACTS_DIR / "digits_eval_split.npz")
        for i in range(req.burst_tasks):
            idx = i % len(split["x_test"])
            prio = 1 if i % 3 == 0 else (2 if i % 3 == 1 else 3)
            scheduler.submit(
                payload=split["x_test"][idx : idx + 1],
                input_ref=f"stress_{i}_prio{prio}",
                priority=prio,
                deadline_ms=req.deadline_ms * (0.6 if prio == 1 else 1.5),
            )
        burst_summary = scheduler.drain(standardize=False)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    after = telemetry.collect_once().to_dict()
    return {
        "provenance": "simulated",
        "elapsed_ms": elapsed_ms,
        "matrix_size": req.matrix_size,
        "iterations": req.iterations,
        "checksum": round(acc, 4),
        "before": before,
        "during": during,
        "after": after,
        "burst": burst_summary,
    }


@app.get("/api/manifest")
def api_manifest() -> dict[str, Any]:
    if runtime_proxy.mode == "raspberry_pi":
        return runtime_proxy.proxy_get("/api/manifest")
    manifest_path = controller.registry.manifest_path
    if not manifest_path.exists():
        return {
            "candidates": [],
            "host_profile": telemetry.host_profile,
            "manifest_status": controller.registry.manifest_status,
            "manifest_filename": controller.registry.manifest_filename,
        }
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    reg_map = {c["candidate_id"]: c for c in controller.registry.all_candidates()}
    enriched = []
    for c in data.get("candidates", []):
        rc = reg_map.get(c["candidate_id"])
        item = dict(c)
        item["layers_meta"] = rc.get("layers_meta", []) if rc else []
        enriched.append(item)
    data["candidates"] = enriched
    data["manifest_status"] = controller.registry.manifest_status
    data["manifest_filename"] = controller.registry.manifest_filename
    return data


@app.get("/api/compression/report")
def api_compression_report() -> dict[str, Any]:
    candidates = controller.candidates
    baseline = next((c for c in candidates if c["candidate_id"] == "mlp_full_fp32"), None)
    if not baseline:
        return {"baseline_id": None, "rows": []}

    b_mem = float(baseline["tensor_memory_kb"])
    b_disk = float(baseline["artifact_size_kb"])
    b_mac = max(1.0, float(baseline["mac_count"]))
    b_lat = max(1e-6, float(baseline["median_latency_ms"]))
    b_peak = max(1e-6, float(baseline["peak_memory_mb"]))
    b_eng = max(1e-6, float(baseline["energy_per_inference_mj"]))

    rows = []
    for c in candidates:
        mem = float(c["tensor_memory_kb"])
        disk = float(c["artifact_size_kb"])
        mac = float(c["mac_count"])
        lat = float(c["median_latency_ms"])
        peak = float(c["peak_memory_mb"])
        eng = float(c["energy_per_inference_mj"])
        rows.append(
            {
                "candidate_id": c["candidate_id"],
                "precision": c["precision"],
                "quant_granularity": c["quant_granularity"],
                "compression_method": c["compression_method"],
                "tensor_memory_kb": mem,
                "tensor_reduction_pct": round((1.0 - mem / b_mem) * 100.0, 1),
                "compression_ratio_x": round(b_mem / max(mem, 1e-6), 2),
                "artifact_size_kb": disk,
                "disk_reduction_pct": round((1.0 - disk / b_disk) * 100.0, 1),
                "mac_count": int(mac),
                "mac_reduction_pct": round((1.0 - mac / b_mac) * 100.0, 1),
                "median_latency_ms": lat,
                "speedup_x": round(b_lat / max(lat, 1e-6), 2),
                "peak_memory_mb": peak,
                "peak_reduction_pct": round((1.0 - peak / b_peak) * 100.0, 1),
                "energy_per_inference_mj": eng,
                "energy_reduction_pct": round((1.0 - eng / b_eng) * 100.0, 1),
                "validation_accuracy_pct": float(c["validation_accuracy_pct"]),
                "test_accuracy_pct": float(c["test_accuracy_pct"]),
            }
        )
    return {"baseline_id": baseline["candidate_id"], "rows": rows}


@app.get("/api/events")
def api_events(limit: int = 80) -> dict[str, Any]:
    events_path = RESULTS_DIR / "runtime_events.jsonl"
    events: list[dict[str, Any]] = []
    if events_path.exists():
        lines = events_path.read_text(encoding="utf-8").splitlines()
        for line in lines[-max(1, min(limit, 500)) :]:
            line = line.strip()
            if line:
                events.append(normalize_legacy_runtime_event(json.loads(line)))
    active_cand = next(
        (c for c in controller.candidates if c["candidate_id"] == controller.active_candidate_id),
        None,
    )
    active_prof = _last_controller_decision.get("profile") or PROFILES.get(
        controller.active_profile_id, PROFILES["normal"]
    )
    matrix = controller.build_feasibility_matrix(active_prof, policy_id=controller.active_policy_id)
    return {
        "active_candidate": active_cand,
        "active_profile": active_prof,
        "active_policy_id": controller.active_policy_id,
        "policies": list(POLICIES),
        "profiles": PROFILES,
        "rejected_candidates": _last_controller_decision.get("rejected_candidates", []),
        "feasibility_matrix": matrix,
        "cooldown_state": _last_controller_decision.get("cooldown_state", {}),
        "inference_records": controller.engine.recent_records(25),
        "scheduler_history": scheduler.recent_completed(25),
        "events": list(reversed(events)),
    }


@app.get("/api/ledger")
def api_ledger() -> dict[str, Any]:
    ledger_path = RESULTS_DIR / "experiment_ledger.csv"
    if not ledger_path.exists():
        return {"rows": []}
    with ledger_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return {"rows": list(reversed(rows))}


@app.get("/api/baselines")
def api_baselines(policy_id: str = "balanced") -> dict[str, Any]:
    seq_keys = [
        "normal",
        "memory_constrained",
        "strict_deadline",
        "low_energy",
        "extreme_infeasible",
        "recovery_normal",
    ]
    seq = [PROFILES[k] for k in seq_keys]
    rows = controller.evaluate_baselines(seq, policy_id=policy_id)
    return {"policy_id": policy_id, "profile_sequence": seq_keys, "rows": rows}


@app.post("/api/profile")
def api_trigger_profile(req: ProfileRequest) -> dict[str, Any]:
    global _last_controller_decision
    if req.profile_id not in PROFILES:
        raise HTTPException(status_code=400, detail=f"Unknown profile_id: {req.profile_id}")
    _last_controller_decision = controller.step(
        PROFILES[req.profile_id], policy_id=req.policy_id, log_event=True
    )
    return _last_controller_decision


@app.post("/api/evaluate_constraints")
def api_evaluate_constraints(req: CustomConstraintRequest) -> dict[str, Any]:
    """Non-mutating what-if constraint evaluator for live sliders."""
    prof = {
        "profile_id": req.profile_id,
        "label": "Custom Constraints",
        "deadline_ms": req.deadline_ms,
        "memory_budget_kb": req.memory_budget_kb,
        "energy_budget_mj": req.energy_budget_mj,
        "request_queue_length": req.request_queue_length,
        "provenance": "simulated",
    }
    matrix = controller.build_feasibility_matrix(
        prof,
        policy_id=req.policy_id,
        custom_weights=req.weights,
        min_val_acc_pct=req.min_val_acc_pct,
    )
    recommended = next((r["candidate_id"] for r in matrix if r["feasible"]), None)
    return {
        "profile": prof,
        "recommended_candidate_id": recommended,
        "feasible_count": sum(1 for r in matrix if r["feasible"]),
        "total_candidates": len(matrix),
        "matrix": matrix,
    }


@app.post("/api/profile/custom")
def api_apply_custom_profile(req: CustomConstraintRequest) -> dict[str, Any]:
    """Apply user-tuned constraints directly to the live AdaptiveController."""
    global _last_controller_decision
    prof = {
        "profile_id": "custom_live",
        "label": "Custom Live Constraints",
        "deadline_ms": req.deadline_ms,
        "memory_budget_kb": req.memory_budget_kb,
        "energy_budget_mj": req.energy_budget_mj,
        "request_queue_length": req.request_queue_length,
        "provenance": "simulated",
    }
    _last_controller_decision = controller.step(
        prof,
        policy_id=req.policy_id,
        log_event=True,
        custom_weights=req.weights,
        min_val_acc_pct=req.min_val_acc_pct,
    )
    return _last_controller_decision


@app.post("/api/policy")
def api_set_policy(req: PolicyRequest) -> dict[str, Any]:
    global _last_controller_decision
    if req.policy_id not in POLICIES:
        raise HTTPException(status_code=400, detail=f"Unknown policy_id: {req.policy_id}")
    prof = _last_controller_decision.get("profile") or PROFILES.get(
        controller.active_profile_id, PROFILES["normal"]
    )
    _last_controller_decision = controller.step(prof, policy_id=req.policy_id, log_event=True)
    return _last_controller_decision


@app.post("/api/adaptation/run")
def api_run_adaptation_sequence() -> dict[str, Any]:
    global _last_controller_decision
    seq_keys = [
        "normal",
        "memory_constrained",
        "strict_deadline",
        "low_energy",
        "extreme_infeasible",
        "recovery_normal",
    ]
    steps = []
    for k in seq_keys:
        dec = controller.step(PROFILES[k], policy_id=controller.active_policy_id, log_event=True)
        _last_controller_decision = dec
        steps.append(dec)
    return {"steps": steps}


@app.get("/api/samples")
def api_samples(limit: int = 16) -> dict[str, Any]:
    split = prepare_frozen_digits_split(ARTIFACTS_DIR / "digits_eval_split.npz")
    mean = split.get("scaler_mean")
    scale = split.get("scaler_scale")
    n = min(limit, len(split["x_test"]))
    samples = []
    for idx in range(n):
        vec = split["x_test"][idx].astype(np.float32)
        if mean is not None and scale is not None:
            raw_vec = np.clip(vec * scale + mean, 0.0, 16.0)
        else:
            raw_vec = vec
        samples.append(
            {
                "index": idx,
                "true_label": int(split["y_test"][idx]),
                "features": [round(float(v), 4) for v in vec],
                "raw_grid_8x8": [[round(float(raw_vec[r * 8 + c]), 2) for c in range(8)] for r in range(8)],
                "raw_pixels": [round(float(v), 2) for v in raw_vec],
            }
        )
    return {"samples": samples}


@app.post("/api/infer")
def api_infer(req: InferRequest) -> dict[str, Any]:
    mode = req.compute_mode if req.compute_mode in {"blas_fast", "strict_low_prec"} else "blas_fast"
    if req.pixels is not None:
        arr = np.asarray(req.pixels, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        x_in = np.repeat(arr, req.batch_size, axis=0)
        ref = "custom_drawn_8x8"
        std = req.standardize
    else:
        split = prepare_frozen_digits_split(ARTIFACTS_DIR / "digits_eval_split.npz")
        idx = (req.sample_index or 0) % len(split["x_test"])
        row = split["x_test"][idx : idx + 1]
        x_in = np.repeat(row, req.batch_size, axis=0)
        ref = f"test_sample_{idx}_label_{int(split['y_test'][idx])}"
        std = False

    detail = controller.engine.predict_detailed(
        x_in, input_reference=ref, standardize=std, compute_mode=mode
    )
    return {
        "record": detail["record"].to_dict(),
        "input_stats": detail["input_stats"],
        "all_probs": detail["all_probs"],
        "top2_margin": detail["top2_margin"],
        "logits": detail.get("logits"),
        "compute_mode": detail["compute_mode"],
        "load_time_ms": detail.get("load_time_ms"),
        "active_candidate": controller.engine.active_candidate,
        "recent": controller.engine.recent_records(20),
    }


@app.post("/api/scheduler/burst")
def api_scheduler_burst(req: BurstRequest) -> dict[str, Any]:
    split = prepare_frozen_digits_split(ARTIFACTS_DIR / "digits_eval_split.npz")
    for i in range(req.num_tasks):
        idx = i % len(split["x_test"])
        prio = 1 if i % 3 == 0 else (2 if i % 3 == 1 else 3)
        dl = req.deadline_ms * (0.6 if prio == 1 else 1.5)
        scheduler.submit(
            payload=split["x_test"][idx : idx + 1],
            input_ref=f"burst_{i}_prio{prio}",
            priority=prio,
            deadline_ms=dl,
        )
    return scheduler.drain(standardize=False)


@app.post("/api/benchmark/run")
def api_benchmark_run(req: BenchmarkRunRequest) -> dict[str, Any]:
    cand = controller.registry.get(req.candidate_id)
    if not cand:
        raise HTTPException(status_code=404, detail=f"Candidate {req.candidate_id!r} not found")
    split = prepare_frozen_digits_split(ARTIFACTS_DIR / "digits_eval_split.npz")
    baseline = controller.registry.get("mlp_full_fp32")
    if baseline and (PROJECT_ROOT / baseline["artifact_path"]).exists():
        base_tensor_kb = float(baseline["tensor_memory_kb"])
        ref_logits = (
            None
            if cand["candidate_id"] == baseline["candidate_id"]
            else forward_artifact(load_artifact(PROJECT_ROOT / baseline["artifact_path"]), split["x_val"])
        )
    else:
        base_tensor_kb = float(cand["tensor_memory_kb"])
        ref_logits = None
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    rec, raw_rows, _ = benchmark_candidate_artifact(
        candidate_meta=cand,
        artifact_path=PROJECT_ROOT / cand["artifact_path"],
        x_val=split["x_val"],
        y_val=split["y_val"],
        x_test=split["x_test"],
        y_test=split["y_test"],
        ref_val_logits=ref_logits,
        fp32_baseline_tensor_kb=base_tensor_kb,
        benchmark_run_id=run_id,
        warmup_runs=req.warmup_runs,
        timed_runs=req.measured_runs,
    )
    return {"candidate": rec.to_dict(), "trials": raw_rows[:25]}


@app.post("/api/arch_search/run")
def api_arch_search(req: ArchSearchRequest) -> dict[str, Any]:
    res = run_bounded_arch_search(
        PROJECT_ROOT,
        max_latency_ms=req.max_latency_ms,
        max_memory_kb=req.max_memory_kb,
        min_val_acc_pct=req.min_val_acc_pct,
        register_best=req.register_best,
    )
    if req.register_best and res.get("registered_candidate"):
        controller.reload_manifest()
    return res


@app.get("/api/energy/probe")
def api_energy_probe() -> dict[str, Any]:
    return probe_energy_sensor(telemetry.host_profile)


@app.get("/api/autoadapt/status")
def api_autoadapt_status() -> dict[str, Any]:
    return {
        **auto_adapter.status(),
        "active_candidate_id": controller.active_candidate_id,
        "active_profile_id": controller.active_profile_id,
        "active_policy_id": controller.active_policy_id,
    }


@app.post("/api/autoadapt/toggle")
def api_autoadapt_toggle(req: AutoAdaptToggleRequest) -> dict[str, Any]:
    if req.enabled:
        auto_adapter.start(interval_s=req.interval_s, ema_alpha=req.ema_alpha)
    else:
        auto_adapter.stop()
    return api_autoadapt_status()


@app.post("/api/autoadapt/step")
def api_autoadapt_step() -> dict[str, Any]:
    global _last_controller_decision
    dec = controller.step_from_live_telemetry(log_event=True)
    _last_controller_decision = dec
    return dec


@app.post("/api/scheduler/concurrent")
def api_scheduler_concurrent(req: ConcurrentBurstRequest) -> dict[str, Any]:
    global _last_controller_decision
    split = prepare_frozen_digits_split(ARTIFACTS_DIR / "digits_eval_split.npz")
    x_test = split["x_test"].astype(np.float32)

    orig_ctrl = scheduler.controller
    scheduler.controller = controller if req.enable_controller_hook else None
    try:
        res = scheduler.run_concurrent_workload(
            x_test,
            num_tasks=req.num_tasks,
            arrival_interval_ms=req.arrival_interval_ms,
            controller_hook=None,
            seed=42,
        )
    finally:
        scheduler.controller = orig_ctrl

    if controller._last_explanation:
        _last_controller_decision = {
            **_last_controller_decision,
            "explanation": controller._last_explanation,
            "selected_candidate_id": controller.active_candidate_id,
        }
    return res


@app.get("/api/comparison/fair")
def api_fair_comparison_get() -> dict[str, Any]:
    p = RESULTS_DIR / "fair_comparison.json"
    if not p.exists():
        return {"available": False, "summary": [], "phases": [], "exports": {}}
    data = json.loads(p.read_text(encoding="utf-8"))
    data["available"] = True
    return data


@app.post("/api/comparison/fair/run")
def api_fair_comparison_run(req: FairComparisonRequest) -> dict[str, Any]:
    pol = req.policy_id if req.policy_id in POLICIES else "balanced"
    data = run_fair_comparison(
        PROJECT_ROOT,
        policy_id=pol,
        repeats_per_phase=req.repeats_per_phase,
        export_files=True,
    )
    data["available"] = True
    return data


@app.get("/api/generator/demo")
def api_generator_demo_get() -> dict[str, Any]:
    p = RESULTS_DIR / "generator_demo.json"
    if not p.exists():
        return {"available": False, "models": [], "timeline": []}
    data = json.loads(p.read_text(encoding="utf-8"))
    data["available"] = True
    return data


@app.post("/api/generator/run")
def api_generator_demo_run() -> dict[str, Any]:
    data = run_generator_health_demo(PROJECT_ROOT, seed=42, save_artifacts=True)
    data["available"] = True
    return data


@app.get("/api/benchmark/report")
def api_benchmark_report_get() -> dict[str, Any]:
    p = RESULTS_DIR / "benchmark_report.json"
    if not p.exists():
        return {"available": False}
    data = json.loads(p.read_text(encoding="utf-8"))
    data["available"] = True
    return data


@app.get("/api/tests/list")
def api_tests_list() -> dict[str, Any]:
    items = []
    for tid, meta in ALLOWLISTED_TESTS.items():
        items.append({**meta, "last_run": _last_test_runs.get(tid)})
    return {"tests": items}


@app.post("/api/tests/run")
def api_tests_run(req: TestRunRequest) -> dict[str, Any]:
    if req.test_id not in ALLOWLISTED_TESTS:
        raise HTTPException(status_code=400, detail=f"Unknown test_id: {req.test_id}")
    meta = ALLOWLISTED_TESTS[req.test_id]
    cmd = [sys.executable, *meta["args"]]
    report: dict[str, Any] = {"counts": None, "parsed_cases": [], "failures": []}
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="sage-test-") as temp_dir:
        xml_path = Path(temp_dir) / "pytest.xml"
        if req.test_id == "pytest_suite":
            cmd.extend(["--junitxml", str(xml_path), "-p", "no:cacheprovider"])
        try:
            proc = subprocess.run(
                cmd, cwd=str(PROJECT_ROOT), capture_output=True, text=True,
                timeout=90, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            )
        except subprocess.TimeoutExpired:
            proc = subprocess.CompletedProcess(cmd, 124, "", "Verification timed out after 90 seconds.")
        if req.test_id == "pytest_suite":
            if xml_path.exists():
                report = read_junit_report(xml_path)
            if proc.returncode != 0 and (
                report["counts"] is None
                or (report["counts"]["failed"] == 0 and report["counts"]["errored"] == 0)
            ):
                tail_err = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()
                report = fallback_error_report(
                    f"pytest exited with code {proc.returncode} without complete JUnit results.",
                    tail_err,
                )
    duration_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    combined = (proc.stdout or "") + ("\n--- STDERR ---\n" + proc.stderr if proc.stderr else "")
    counts = report["counts"]
    failures = report.get("failures", [])
    if req.test_id != "pytest_suite":
        passed = 1 if proc.returncode == 0 else 0
        failed = 0 if proc.returncode == 0 else 1
        counts = {"collected": 1, "passed": passed, "failed": failed, "skipped": 0, "errored": 0}
        if proc.returncode != 0:
            err_tail = ((proc.stderr or "") or (proc.stdout or "")).strip()
            failures = [
                {
                    "test_id": req.test_id,
                    "status": "FAILED",
                    "message": err_tail.splitlines()[-1] if err_tail else f"Exit code {proc.returncode}",
                    "traceback": err_tail[-2000:],
                }
            ]

    if proc.returncode == 0:
        status_label = "PASS"
    elif counts and counts.get("errored", 0) > 0:
        status_label = "ERROR"
    else:
        status_label = "FAIL"

    result = {
        "test_id": req.test_id,
        "name": meta["name"],
        "command": " ".join(cmd),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "exit_code": int(proc.returncode),
        "status": status_label,
        "duration_ms": duration_ms,
        "parsed_cases": report["parsed_cases"],
        "counts": counts,
        "failures": failures,
        "output": combined.strip(),
    }
    _last_test_runs[req.test_id] = result
    return result


@app.post("/api/reset")
def api_reset() -> dict[str, Any]:
    global _last_controller_decision
    events_path = RESULTS_DIR / "runtime_events.jsonl"
    if events_path.exists():
        events_path.unlink()
    controller.active_candidate_id = None
    controller._steps_since_switch = 999
    if controller.candidates:
        _last_controller_decision = controller.step(
            PROFILES["normal"], policy_id="balanced", log_event=True
        )
    return {"status": "reset_ok"}


@app.post("/api/lab/matrix")
def api_matrix_lab(req: MatrixLabRequest) -> dict[str, Any]:
    return run_precision_matrix_lab(size=req.size, repeats=req.repeats)


@app.post("/api/experiments/build")
def api_build_experiment(req: ExperimentBuildRequest) -> dict[str, Any]:
    cid = req.candidate_id.strip().lower().replace(" ", "_")
    if not cid or not CANDIDATE_ID_RE.match(cid):
        raise HTTPException(
            status_code=400,
            detail="candidate_id must match ^[a-z0-9_-]{1,48}$",
        )
    if req.architecture_id not in ARCHITECTURES:
        raise HTTPException(status_code=400, detail=f"Unknown architecture_id: {req.architecture_id}")
    if any(c["candidate_id"] == cid for c in controller.candidates):
        raise HTTPException(status_code=409, detail=f"Candidate {cid!r} already exists")

    split = prepare_frozen_digits_split(ARTIFACTS_DIR / "digits_eval_split.npz")
    base_w, base_b = train_mlp_fp32(
        split["x_train"],
        split["y_train"],
        hidden_layers=ARCHITECTURES[req.architecture_id],
    )

    # Read raw manifest records WITHOUT api_manifest()'s computed layers_meta enrichment
    manifest_path = controller.registry.manifest_path
    raw_candidates = (
        json.loads(manifest_path.read_text(encoding="utf-8")).get("candidates", [])
        if manifest_path.exists()
        else []
    )
    candidates = [{k: v for k, v in c.items() if k != "layers_meta"} for c in raw_candidates]
    baseline = next((c for c in candidates if c["candidate_id"] == "mlp_full_fp32"), None)
    base_tensor_kb = float(baseline["tensor_memory_kb"]) if baseline else 100.0
    ref_logits = (
        forward_artifact(load_artifact(PROJECT_ROOT / baseline["artifact_path"]), split["x_val"])
        if baseline
        else None
    )

    gran = req.quant_granularity if req.precision in {"int8", "mixed"} else "none"
    layer_precs = None
    if req.precision == "mixed":
        gran = "per_layer_mixed"
        layer_precs = {
            0: ("fp16", "none"),
            1: ("int8", "per_channel"),
            2: ("fp32", "none"),
        }
    svd_k = req.svd_rank if (req.svd_rank and req.svd_rank > 0) else None
    parts = []
    if req.prune_ratio > 0:
        parts.append(f"structured_l1_prune_{int(round(req.prune_ratio * 100))}")
    if svd_k:
        parts.append(f"low_rank_svd_k{svd_k}")
    if req.precision == "mixed":
        parts.append("per_layer_mixed_quant")
    comp_method = "+".join(parts) if parts else "none"
    comp_level = "custom" if parts or req.precision != "fp32" else "baseline"

    rel_artifact = f"artifacts/models/{cid}.npz"
    abs_artifact = PROJECT_ROOT / rel_artifact
    built = build_candidate_artifact(
        base_weights=base_w,
        base_biases=base_b,
        architecture_id=req.architecture_id,
        prune_ratio=req.prune_ratio,
        precision=req.precision,
        quant_granularity=gran,
        svd_rank=svd_k,
        fine_tune_epochs=req.fine_tune_epochs,
        x_train=split["x_train"],
        y_train=split["y_train"],
        artifact_path=abs_artifact,
        compression_method=comp_method,
        layer_precisions=layer_precs,
    )

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    meta = {
        "candidate_id": cid,
        "architecture_id": req.architecture_id,
        "compression_level": comp_level,
        "compression_method": comp_method,
        "precision": req.precision,
        "quant_granularity": gran,
        "fine_tuned": built["fine_tuned"],
        "artifact_path": rel_artifact,
        "artifact_size_kb": built["artifact_size_kb"],
        "tensor_memory_kb": built["tensor_memory_kb"],
        "mac_count": built["mac_count"],
        "sha256_short": built["sha256_short"],
        "saturation_pct": built["saturation_pct"],
    }

    record, raw_rows, _ = benchmark_candidate_artifact(
        candidate_meta=meta,
        artifact_path=abs_artifact,
        x_val=split["x_val"],
        y_val=split["y_val"],
        x_test=split["x_test"],
        y_test=split["y_test"],
        ref_val_logits=ref_logits,
        fp32_baseline_tensor_kb=base_tensor_kb,
        benchmark_run_id=run_id,
    )
    rec_dict = record.to_dict()
    write_raw_benchmark_csv(RESULTS_DIR / "raw" / f"bench_{cid}_{run_id}.csv", raw_rows)

    candidates = [c for c in candidates if c["candidate_id"] != cid]
    candidates.append(rec_dict)
    save_manifest(ARTIFACTS_DIR / "candidate_manifest.json", candidates, telemetry.host_profile)
    write_summary_csv(RESULTS_DIR / "summary.csv", candidates)
    append_experiment_ledger(
        RESULTS_DIR / "experiment_ledger.csv",
        run_id=run_id,
        record=rec_dict,
        baseline_record=baseline,
        notes="Built from Mission Control Studio",
    )
    controller.reload_manifest()
    return {"candidate": rec_dict}


@app.get("/api/download/{kind}")
def api_download(kind: str) -> FileResponse:
    mapping = {
        "manifest": ARTIFACTS_DIR / "candidate_manifest.json",
        "summary": RESULTS_DIR / "summary.csv",
        "events": RESULTS_DIR / "runtime_events.jsonl",
        "ledger": RESULTS_DIR / "experiment_ledger.csv",
        "fair_csv": RESULTS_DIR / "fair_comparison.csv",
        "fair_json": RESULTS_DIR / "fair_comparison.json",
        "fair_png": RESULTS_DIR / "plots" / "fair_comparison.png",
        "fair_svg": RESULTS_DIR / "plots" / "fair_comparison.svg",
        "pareto_png": RESULTS_DIR / "plots" / "pareto_frontier.png",
        "benchmark_csv": RESULTS_DIR / "benchmark_comparison.csv",
        "benchmark_json": RESULTS_DIR / "benchmark_report.json",
        "generator_json": RESULTS_DIR / "generator_demo.json",
        "scenario_csv": RESULTS_DIR / "resource_scenario_evidence.csv",
        "scenario_json": RESULTS_DIR / "resource_scenario_evidence.json",
    }
    if kind not in mapping:
        raise HTTPException(status_code=404, detail="Unknown download type")
    path = mapping[kind]
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"{path.name} not found")
    return FileResponse(path, filename=path.name)


app.mount("/static", StaticFiles(directory=str(DASHBOARD_DIR)), name="static")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="SAGE-EDGE Mission Control Server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (0.0.0.0 for LAN)")
    parser.add_argument("--port", type=int, default=8080, help="Bind port")
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
