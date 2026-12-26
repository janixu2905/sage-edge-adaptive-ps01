"""Self-adaptive, energy-aware runtime controller with verification, cooldown & fallback."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np

from core.data_contract import RuntimeEvent, validate_runtime_event
from core.energy import probe_energy_sensor
from core.inference_engine import InferenceEngine
from core.registry import CandidateRegistry
from core.telemetry import TelemetryCollector


POLICIES: tuple[str, ...] = (
    "balanced",
    "accuracy_first",
    "latency_first",
    "low_energy",
)

PROFILES: dict[str, dict[str, Any]] = {
    "normal": {
        "profile_id": "normal",
        "label": "Nominal Remote Generator",
        "node_condition": "Steady base-load generator monitoring — full battery, nominal thermal & RAM headroom",
        "triggering_constraints": ["nominal"],
        "deadline_ms": 1.5,
        "memory_budget_kb": 100.0,
        "runtime_mem_budget_mb": 1.5,
        "energy_budget_mj": 12.0,
        "request_queue_length": 1,
        "provenance": "simulated",
    },
    "cpu_pressure": {
        "profile_id": "cpu_pressure",
        "label": "CPU Pressure (RAM Sufficient)",
        "node_condition": "High CPU contention from concurrent diagnostics while RAM headroom remains sufficient",
        "triggering_constraints": ["cpu_pressure"],
        "deadline_ms": 0.55,
        "memory_budget_kb": 100.0,
        "runtime_mem_budget_mb": 1.5,
        "energy_budget_mj": 12.0,
        "request_queue_length": 7,
        "provenance": "simulated",
    },
    "memory_constrained": {
        "profile_id": "memory_constrained",
        "label": "RAM Pressure (CPU Normal)",
        "node_condition": "Multi-sensor logging competing for shared edge node RAM while CPU load is normal",
        "triggering_constraints": ["ram_pressure"],
        "deadline_ms": 1.5,
        "memory_budget_kb": 22.0,
        "runtime_mem_budget_mb": 0.55,
        "energy_budget_mj": 10.0,
        "request_queue_length": 2,
        "provenance": "simulated",
    },
    "thermal_pressure": {
        "profile_id": "thermal_pressure",
        "label": "Thermal Pressure (Enclosure Warm)",
        "node_condition": "High ambient enclosure temperature — tighten energy & latency to limit heat buildup",
        "triggering_constraints": ["thermal_pressure"],
        "deadline_ms": 0.80,
        "memory_budget_kb": 60.0,
        "runtime_mem_budget_mb": 1.0,
        "energy_budget_mj": 4.5,
        "request_queue_length": 2,
        "provenance": "simulated",
    },
    "strict_deadline": {
        "profile_id": "strict_deadline",
        "label": "Load Surge / Strict Deadline",
        "node_condition": "Rapid generator load-transfer transient requiring sub-millisecond p95 fault checks",
        "triggering_constraints": ["strict_deadline"],
        "deadline_ms": 0.40,
        "memory_budget_kb": 60.0,
        "runtime_mem_budget_mb": 1.0,
        "energy_budget_mj": 10.0,
        "request_queue_length": 8,
        "provenance": "simulated",
    },
    "low_energy": {
        "profile_id": "low_energy",
        "label": "Off-Grid Solar / Battery Reserve",
        "node_condition": "Remote forward-base infrastructure node running on depleted solar / battery reserve",
        "triggering_constraints": ["energy_budget"],
        "deadline_ms": 1.0,
        "memory_budget_kb": 40.0,
        "runtime_mem_budget_mb": 0.8,
        "energy_budget_mj": 4.5,
        "request_queue_length": 2,
        "provenance": "simulated",
    },
    "combined_pressure": {
        "profile_id": "combined_pressure",
        "label": "Combined CPU + RAM + Energy Pressure",
        "node_condition": "Simultaneous CPU surge, tight RAM logging, and depleted battery envelope",
        "triggering_constraints": ["cpu_pressure", "ram_pressure", "energy_budget"],
        "deadline_ms": 0.45,
        "memory_budget_kb": 15.0,
        "runtime_mem_budget_mb": 0.40,
        "energy_budget_mj": 4.0,
        "request_queue_length": 10,
        "provenance": "simulated",
    },
    "extreme_infeasible": {
        "profile_id": "extreme_infeasible",
        "label": "Critical Overload (Infeasible Test)",
        "node_condition": "Extreme diagnostic overload envelope — tests honest infeasible detection & safe fallback",
        "triggering_constraints": ["cpu_pressure", "ram_pressure", "energy_budget", "strict_deadline"],
        "deadline_ms": 0.05,
        "memory_budget_kb": 1.0,
        "runtime_mem_budget_mb": 0.05,
        "energy_budget_mj": 0.1,
        "request_queue_length": 16,
        "provenance": "simulated",
    },
    "recovery_normal": {
        "profile_id": "recovery_normal",
        "label": "Generator Recovery (Nominal)",
        "node_condition": "Post-transient recovery — verifies cooldown, hysteresis & oscillation-free return",
        "triggering_constraints": ["recovery"],
        "deadline_ms": 1.5,
        "memory_budget_kb": 100.0,
        "runtime_mem_budget_mb": 1.5,
        "energy_budget_mj": 12.0,
        "request_queue_length": 1,
        "provenance": "simulated",
    },
}


class AdaptiveController:
    """Selects optimal feasible candidate, verifies load/inference, and handles fallback."""

    def __init__(
        self,
        project_root: Path,
        telemetry: TelemetryCollector,
        engine: InferenceEngine | None = None,
        registry: CandidateRegistry | None = None,
        cooldown_steps: int = 1,
        min_score_delta: float = 0.02,
        cooldown_s: float = 0.0,
        switch_overhead_weight: float = 0.05,
        runtime_mem_weight: float = 0.05,
    ) -> None:
        self.project_root = project_root
        self.split_path = project_root / "artifacts" / "digits_eval_split.npz"
        self.events_path = project_root / "results" / "runtime_events.jsonl"
        self.telemetry = telemetry
        self.registry = registry or CandidateRegistry(
            project_root,
            host_class=str(telemetry.host_profile.get("host_class", "pc")),
        )
        self.engine = engine or InferenceEngine(
            project_root, device_id=telemetry.host_profile["target_label"]
        )
        self.cooldown_steps = max(0, int(cooldown_steps))
        self.cooldown_s = max(0.0, float(cooldown_s))
        self.min_score_delta = float(min_score_delta)
        self.switch_overhead_weight = float(switch_overhead_weight)
        self.runtime_mem_weight = float(runtime_mem_weight)

        self.active_candidate_id: str | None = None
        self.last_working_candidate_id: str | None = None
        self.active_policy_id: str = "balanced"
        self.active_profile_id: str = "normal"
        self._steps_since_switch: int = 999
        self._last_switch_mono: float = 0.0
        self._measured_load_ms: dict[str, float] = {}
        self._ema_state: dict[str, float] = {}
        self._lock = threading.Lock()
        self._energy_probe = probe_energy_sensor(telemetry.host_profile)
        self._transition_history: list[dict[str, Any]] = []
        self._last_explanation: dict[str, Any] | None = None
        self._prev_live_triggers: list[str] = []

        self._x_val: np.ndarray | None = None
        self._y_val: np.ndarray | None = None
        self.reload_manifest()

    def reload_manifest(self) -> None:
        """Refresh candidate registry and frozen eval split."""
        self.registry.refresh()
        if self.split_path.exists():
            split = np.load(self.split_path)
            self._x_val = split["x_val"]
            self._y_val = split["y_val"]

    @property
    def candidates(self) -> list[dict[str, Any]]:
        return self.registry.verified_candidates()

    def _host_budget_scales(self) -> tuple[float, float]:
        """Compute latency/energy budget scale factors for Raspberry Pi 4 ARM64 hosts.

        On PC hosts (host_class != 'pi4'), returns (1.0, 1.0) so existing PC budgets
        are preserved exactly. On Pi 4, scales non-extreme deadlines/energy budgets
        relative to the measured baseline (mlp_full_fp32) vs the PC reference so the
        exact same adaptation states and switches occur on ARM64 hardware.
        """
        host_class = str(self.telemetry.host_profile.get("host_class", "pc"))
        if host_class != "pi4" or not self.candidates:
            return 1.0, 1.0
        base = next(
            (c for c in self.candidates if c["candidate_id"] == "mlp_full_fp32"),
            None,
        )
        if base is not None:
            ref_lat = float(base["p95_latency_ms"])
            ref_eng = float(base["energy_per_inference_mj"])
        else:
            ref_lat = max(float(c["p95_latency_ms"]) for c in self.candidates)
            ref_eng = max(float(c["energy_per_inference_mj"]) for c in self.candidates)
        # Reference PC baseline measured on x86 (mlp_full_fp32)
        lat_scale = max(1.0, ref_lat / 0.4253)
        eng_scale = max(1.0, ref_eng / 4.8532)
        return round(lat_scale, 3), round(eng_scale, 3)

    def calibrate_profile(self, profile: dict[str, Any]) -> dict[str, Any]:
        """Return a host-calibrated copy of ``profile`` for Raspberry Pi 4 execution."""
        if profile.get("calibrated_for_host"):
            return dict(profile)
        pid = str(profile.get("profile_id", ""))
        if pid in {"extreme_infeasible", "custom", "custom_live"}:
            return dict(profile)
        lat_scale, eng_scale = self._host_budget_scales()
        if lat_scale == 1.0 and eng_scale == 1.0:
            return dict(profile)
        scaled = dict(profile)
        scaled["deadline_ms"] = round(float(profile["deadline_ms"]) * lat_scale, 4)
        scaled["energy_budget_mj"] = round(float(profile["energy_budget_mj"]) * eng_scale, 4)
        scaled["calibrated_for_host"] = "pi4"
        scaled["budget_scale"] = {"latency": lat_scale, "energy": eng_scale}
        return scaled

    @staticmethod
    def is_feasible(candidate: dict[str, Any], profile: dict[str, Any]) -> tuple[bool, list[str]]:
        violations: list[str] = []
        if float(candidate["p95_latency_ms"]) > float(profile["deadline_ms"]):
            violations.append(
                f"p95_latency_ms({candidate['p95_latency_ms']})>{profile['deadline_ms']}"
            )
        if float(candidate["tensor_memory_kb"]) > float(profile["memory_budget_kb"]):
            violations.append(
                f"tensor_memory_kb({candidate['tensor_memory_kb']})>{profile['memory_budget_kb']}"
            )
        if float(candidate["energy_per_inference_mj"]) > float(profile["energy_budget_mj"]):
            violations.append(
                f"energy_mj({candidate['energy_per_inference_mj']})>{profile['energy_budget_mj']}"
            )
        peak_budget_mb = profile.get("runtime_mem_budget_mb")
        if peak_budget_mb is not None:
            # Account for model runtime peak memory + switching overhead (loading new tensors)
            est_peak_with_switch_mb = float(candidate["peak_memory_mb"]) + (float(candidate["tensor_memory_kb"]) / 1024.0)
            if float(candidate["peak_memory_mb"]) > float(peak_budget_mb):
                violations.append(
                    f"peak_memory_mb({candidate['peak_memory_mb']})>{peak_budget_mb}"
                )
            elif est_peak_with_switch_mb > float(peak_budget_mb) * 1.15:
                violations.append(
                    f"switch_mem_mb({est_peak_with_switch_mb:.3f})>{float(peak_budget_mb)*1.15:.3f}"
                )
        return len(violations) == 0, violations

    def _effective_score(
        self,
        candidate: dict[str, Any],
        pool: list[dict[str, Any]],
        policy_id: str,
        custom_weights: dict[str, float] | None = None,
        active_candidate_id: str | None = None,
    ) -> dict[str, Any]:
        sc = self._score_components(candidate, pool, policy_id, custom_weights)
        peak_vals = [float(c.get("peak_memory_mb", 0.0)) for c in pool]
        p_lo, p_hi = min(peak_vals), max(peak_vals)
        peak_norm = 0.0 if (p_hi - p_lo < 1e-9) else (float(candidate.get("peak_memory_mb", 0.0)) - p_lo) / (p_hi - p_lo)
        # Account for switching overhead (model load time) when changing away from active candidate
        is_switch = active_candidate_id is not None and candidate["candidate_id"] != active_candidate_id
        est_load_ms = float(
            self._measured_load_ms.get(
                candidate["candidate_id"],
                candidate.get("load_time_ms", max(0.05, float(candidate["artifact_size_kb"]) * 0.02)),
            )
        )
        switch_penalty = (min(est_load_ms / 10.0, 1.0) * self.switch_overhead_weight) if is_switch else 0.0
        runtime_mem_penalty = peak_norm * self.runtime_mem_weight
        adjusted = round(sc["total_score"] - switch_penalty - runtime_mem_penalty, 4)
        sc["peak_mem_norm"] = round(peak_norm, 3)
        sc["est_switch_ms"] = round(est_load_ms if is_switch else 0.0, 3)
        sc["switch_penalty"] = round(switch_penalty, 4)
        sc["runtime_mem_penalty"] = round(runtime_mem_penalty, 4)
        sc["total_score"] = adjusted
        return sc

    @staticmethod
    def _score_components(
        candidate: dict[str, Any],
        pool: list[dict[str, Any]],
        policy_id: str,
        custom_weights: dict[str, float] | None = None,
    ) -> dict[str, float]:
        def _norm(val: float, key: str) -> float:
            vals = [float(c[key]) for c in pool]
            lo, hi = min(vals), max(vals)
            if hi - lo < 1e-9:
                return 0.5
            return (val - lo) / (hi - lo)

        acc = _norm(float(candidate["validation_accuracy_pct"]), "validation_accuracy_pct")
        lat = _norm(float(candidate["median_latency_ms"]), "median_latency_ms")
        mem = _norm(float(candidate["tensor_memory_kb"]), "tensor_memory_kb")
        eng = _norm(float(candidate["energy_per_inference_mj"]), "energy_per_inference_mj")

        if custom_weights:
            w_acc = float(custom_weights.get("accuracy", 0.5))
            w_lat = float(custom_weights.get("latency", 0.25))
            w_mem = float(custom_weights.get("memory", 0.15))
            w_eng = float(custom_weights.get("energy", 0.10))
            w_sum = max(w_acc + w_lat + w_mem + w_eng, 1e-6)
            w_acc, w_lat, w_mem, w_eng = w_acc / w_sum, w_lat / w_sum, w_mem / w_sum, w_eng / w_sum
        else:
            w_acc, w_lat, w_mem, w_eng = {
                "balanced": (0.50, 0.25, 0.15, 0.10),
                "accuracy_first": (0.80, 0.10, 0.05, 0.05),
                "latency_first": (0.20, 0.65, 0.10, 0.05),
                "low_energy": (0.20, 0.15, 0.15, 0.50),
            }.get(policy_id, (0.50, 0.25, 0.15, 0.10))

        total = w_acc * acc - w_lat * lat - w_mem * mem - w_eng * eng
        return {
            "acc_norm": round(acc, 3),
            "lat_norm": round(lat, 3),
            "mem_norm": round(mem, 3),
            "eng_norm": round(eng, 3),
            "total_score": round(total, 4),
            "weights": {
                "accuracy": round(w_acc, 3),
                "latency": round(w_lat, 3),
                "memory": round(w_mem, 3),
                "energy": round(w_eng, 3),
            },
        }

    @staticmethod
    def _score_candidate(
        candidate: dict[str, Any],
        pool: list[dict[str, Any]],
        policy_id: str,
        custom_weights: dict[str, float] | None = None,
    ) -> float:
        return AdaptiveController._score_components(
            candidate, pool, policy_id, custom_weights
        )["total_score"]

    def build_feasibility_matrix(
        self,
        profile: dict[str, Any],
        policy_id: str | None = None,
        custom_weights: dict[str, float] | None = None,
        min_val_acc_pct: float = 0.0,
    ) -> list[dict[str, Any]]:
        """Evaluate every registered candidate with exact headroom margins and score breakdown."""
        profile = self.calibrate_profile(profile)
        pol = policy_id if policy_id in POLICIES else self.active_policy_id
        pool = self.candidates
        deadline = float(profile["deadline_ms"])
        mem_budget = float(profile["memory_budget_kb"])
        eng_budget = float(profile["energy_budget_mj"])
        rows: list[dict[str, Any]] = []

        for c in pool:
            p95 = float(c["p95_latency_ms"])
            mem = float(c["tensor_memory_kb"])
            eng = float(c["energy_per_inference_mj"])
            val_acc = float(c["validation_accuracy_pct"])

            ok, violations = self.is_feasible(c, profile)
            if val_acc < min_val_acc_pct:
                ok = False
                violations = [*violations, f"val_acc({val_acc})<{min_val_acc_pct}%"]

            sc = self._effective_score(
                c, pool, pol, custom_weights, active_candidate_id=self.active_candidate_id
            )
            rows.append(
                {
                    "candidate_id": c["candidate_id"],
                    "precision": c["precision"],
                    "quant_granularity": c["quant_granularity"],
                    "compression_method": c["compression_method"],
                    "layers_meta": c.get("layers_meta", []),
                    "validation_accuracy_pct": val_acc,
                    "p95_latency_ms": p95,
                    "median_latency_ms": float(c["median_latency_ms"]),
                    "tensor_memory_kb": mem,
                    "artifact_size_kb": float(c["artifact_size_kb"]),
                    "mac_count": int(c["mac_count"]),
                    "energy_per_inference_mj": eng,
                    "feasible": ok,
                    "violations": violations,
                    "lat_margin_ms": round(deadline - p95, 4),
                    "mem_margin_kb": round(mem_budget - mem, 3),
                    "eng_margin_mj": round(eng_budget - eng, 4),
                    "score": sc["total_score"],
                    "score_components": sc,
                    "is_active": c["candidate_id"] == self.active_candidate_id,
                }
            )

        rows.sort(key=lambda r: (r["feasible"], r["score"]), reverse=True)
        return rows

    def _apply_and_verify(
        self, candidate: dict[str, Any], queue_length: int
    ) -> tuple[bool, float, float, float, str | None]:
        """Load candidate into InferenceEngine, measure switching time, and run verification."""
        try:
            t_switch0 = time.perf_counter()
            if (
                self.engine.active_candidate is None
                or self.engine.active_candidate["candidate_id"] != candidate["candidate_id"]
            ):
                load_ms = self.engine.load_candidate(candidate)
                self._measured_load_ms[candidate["candidate_id"]] = load_ms

            if self._x_val is None or self._y_val is None:
                sw_ms = round((time.perf_counter() - t_switch0) * 1000.0, 4)
                return True, float(candidate["median_latency_ms"]), float(candidate["validation_accuracy_pct"]), sw_ms, None

            x_check = self._x_val[:64]
            y_check = self._y_val[:64]
            rec = self.engine.predict(x_check, input_reference="val_split_verify", standardize=False)
            sw_ms = round((time.perf_counter() - t_switch0) * 1000.0, 4)
            if rec.status != "ok" or rec.latency_ms is None:
                raise RuntimeError(rec.error_message or "Verification inference failed")

            preds = np.asarray(rec.prediction, dtype=np.int64)
            batch_acc = round(float(np.mean(preds == y_check) * 100.0), 2)
            tput = x_check.shape[0] / max(rec.latency_ms / 1000.0, 1e-6)
            self.telemetry.update_inference_metrics(
                inference_ms=rec.latency_ms,
                queue_length=queue_length,
                throughput_samples_s=tput,
                active_candidate_id=candidate["candidate_id"],
            )
            return True, rec.latency_ms, batch_acc, sw_ms, None
        except Exception as exc:
            self.telemetry.update_inference_metrics(error_msg=str(exc))
            return False, 0.0, 0.0, 0.0, str(exc)

    def step(
        self,
        profile: dict[str, Any],
        policy_id: str | None = None,
        log_event: bool = True,
        custom_weights: dict[str, float] | None = None,
        min_val_acc_pct: float = 0.0,
    ) -> dict[str, Any]:
        """Evaluate profile, select candidate, verify via InferenceEngine, and log."""
        if not self.candidates:
            raise RuntimeError("No verified candidates in registry. Run train_and_build.py first.")

        profile = self.calibrate_profile(profile)
        policy = policy_id if policy_id in POLICIES else self.active_policy_id
        self.active_policy_id = policy
        self.active_profile_id = str(profile["profile_id"])
        queue_len = int(profile.get("request_queue_length", 1))

        feasible: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []
        for c in self.candidates:
            ok, violations = self.is_feasible(c, profile)
            if float(c["validation_accuracy_pct"]) < min_val_acc_pct:
                ok = False
                violations = [*violations, f"val_acc({c['validation_accuracy_pct']})<{min_val_acc_pct}%"]
            if ok:
                feasible.append(c)
            else:
                rejected.append(
                    {
                        "candidate_id": c["candidate_id"],
                        "precision": c["precision"],
                        "reasons": violations,
                    }
                )

        prev_id = self.active_candidate_id
        prev_candidate = next((c for c in self.candidates if c["candidate_id"] == prev_id), None)

        switch_success = True
        error_message: str | None = None
        selected: dict[str, Any]
        switch_reason: str

        # Use effective score including switching overhead & runtime peak memory
        if feasible:
            ranked = sorted(
                feasible,
                key=lambda c: self._effective_score(
                    c, self.candidates, policy, custom_weights, active_candidate_id=prev_id
                )["total_score"],
                reverse=True,
            )
            best = ranked[0]
            prev_feasible = (
                prev_candidate is not None
                and self.is_feasible(prev_candidate, profile)[0]
                and float(prev_candidate["validation_accuracy_pct"]) >= min_val_acc_pct
            )
            now_mono = time.monotonic()
            dwell_elapsed_s = now_mono - self._last_switch_mono if self._last_switch_mono > 0 else 999.0

            if prev_candidate is None:
                selected = best
                self._steps_since_switch = 0
                self._last_switch_mono = now_mono
                switch_reason = (
                    f"Initial selection under {profile['profile_id']} ({policy}): "
                    f"chose {best['candidate_id']}."
                )
            elif best["candidate_id"] == prev_candidate["candidate_id"]:
                selected = prev_candidate
                self._steps_since_switch += 1
                switch_reason = (
                    f"Retained {selected['candidate_id']}; optimal for {profile['profile_id']} ({policy})."
                )
            elif prev_feasible and (
                self._steps_since_switch < self.cooldown_steps
                or (self.cooldown_s > 0.0 and dwell_elapsed_s < self.cooldown_s)
            ):
                selected = prev_candidate
                self._steps_since_switch += 1
                switch_reason = (
                    f"COOLDOWN HOLD on {selected['candidate_id']} "
                    f"(step {self._steps_since_switch}/{self.cooldown_steps}, dwell {dwell_elapsed_s:.1f}s/{self.cooldown_s:.1f}s); "
                    f"still feasible under {profile['profile_id']}."
                )
            elif prev_feasible and (
                self._effective_score(best, self.candidates, policy, custom_weights, active_candidate_id=prev_id)["total_score"]
                - self._effective_score(prev_candidate, self.candidates, policy, custom_weights, active_candidate_id=prev_id)["total_score"]
                < self.min_score_delta
            ):
                selected = prev_candidate
                self._steps_since_switch += 1
                switch_reason = (
                    f"HYSTERESIS HOLD on {selected['candidate_id']}; "
                    f"effective score gain (incl. switch & RAM overhead) < {self.min_score_delta:.2f}."
                )
            else:
                selected = best
                self._steps_since_switch = 0
                self._last_switch_mono = now_mono
                reason_tag = "constraint override" if not prev_feasible else f"policy={policy}"
                switch_reason = (
                    f"Switched {prev_candidate['candidate_id']} -> {best['candidate_id']} "
                    f"({reason_tag} under {profile['profile_id']})."
                )
        else:
            def _violation_score(c: dict[str, Any]) -> float:
                v_lat = max(0.0, (float(c["p95_latency_ms"]) - float(profile["deadline_ms"])) / max(float(profile["deadline_ms"]), 1e-6))
                v_mem = max(0.0, (float(c["tensor_memory_kb"]) - float(profile["memory_budget_kb"])) / max(float(profile["memory_budget_kb"]), 1e-6))
                v_eng = max(0.0, (float(c["energy_per_inference_mj"]) - float(profile["energy_budget_mj"])) / max(float(profile["energy_budget_mj"]), 1e-6))
                return v_lat + v_mem + v_eng

            selected = min(self.candidates, key=_violation_score)
            _, violations = self.is_feasible(selected, profile)
            switch_success = False
            error_message = (
                f"INFEASIBLE: no candidate satisfies {profile['profile_id']} "
                f"(fallback={selected['candidate_id']}; violations={', '.join(violations)})"
            )
            switch_reason = error_message
            if selected["candidate_id"] != prev_id:
                self._steps_since_switch = 0
                self._last_switch_mono = time.monotonic()
            else:
                self._steps_since_switch += 1

        # Apply and verify via InferenceEngine; roll back if load/verify fails
        t_sw_fallback = time.perf_counter()
        apply_res = self._apply_and_verify(selected, queue_len)
        if len(apply_res) == 5:
            verified_ok, live_ms, live_acc, sw_ms, verify_err = apply_res
        else:
            verified_ok, live_ms, live_acc, verify_err = apply_res
            sw_ms = round((time.perf_counter() - t_sw_fallback) * 1000.0, 4)

        verification_result = "passed"
        rollback_result = "not_needed"
        infeasible_state = not feasible
        violated_for_selected: list[str] = []
        if infeasible_state:
            _, violated_for_selected = self.is_feasible(selected, profile)

        if not verified_ok:
            verification_result = "failed"
            switch_success = False
            error_message = f"Switch verification failed for {selected['candidate_id']}: {verify_err}"
            switch_reason = error_message
            if self.last_working_candidate_id:
                fallback = self.registry.get(self.last_working_candidate_id)
                if fallback:
                    selected = fallback
                    fb_res = self._apply_and_verify(fallback, queue_len)
                    if len(fb_res) == 5:
                        _, live_ms, live_acc, sw_ms, _ = fb_res
                    else:
                        _, live_ms, live_acc, _ = fb_res
                    rollback_result = "rolled_back"
                    switch_reason += f" | Rolled back to {fallback['candidate_id']}."
                else:
                    rollback_result = "no_fallback"
            else:
                rollback_result = "no_fallback"
        else:
            self.last_working_candidate_id = selected["candidate_id"]

        self.active_candidate_id = selected["candidate_id"]
        tel = self.telemetry.latest()
        t_mode = str(profile.get("telemetry_mode") or profile.get("provenance") or "simulated")
        if t_mode not in {"live", "simulated", "hybrid"}:
            t_mode = "simulated"

        # Expected trade-offs vs previous candidate
        if prev_candidate is not None:
            tradeoffs = {
                "delta_val_acc_pct": round(float(selected["validation_accuracy_pct"]) - float(prev_candidate["validation_accuracy_pct"]), 2),
                "delta_p95_latency_ms": round(float(selected["p95_latency_ms"]) - float(prev_candidate["p95_latency_ms"]), 4),
                "delta_tensor_kb": round(float(selected["tensor_memory_kb"]) - float(prev_candidate["tensor_memory_kb"]), 3),
                "delta_peak_memory_mb": round(float(selected["peak_memory_mb"]) - float(prev_candidate["peak_memory_mb"]), 4),
                "delta_energy_mj": round(float(selected["energy_per_inference_mj"]) - float(prev_candidate["energy_per_inference_mj"]), 4),
            }
        else:
            tradeoffs = {
                "delta_val_acc_pct": 0.0,
                "delta_p95_latency_ms": 0.0,
                "delta_tensor_kb": 0.0,
                "delta_peak_memory_mb": 0.0,
                "delta_energy_mj": 0.0,
            }

        triggers = list(profile.get("triggering_constraints") or [str(profile["profile_id"])])
        explanation = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "profile_id": str(profile["profile_id"]),
            "policy_id": policy,
            "telemetry_mode": t_mode,
            "previous_model": prev_id,
            "selected_model": selected["candidate_id"],
            "switched": prev_id is not None and selected["candidate_id"] != prev_id,
            "triggering_constraint": triggers,
            "infeasible_state": infeasible_state,
            "violated_constraints": violated_for_selected,
            "actual_resource_readings": {
                "cpu_percent": float(tel["cpu_percent"]),
                "ram_percent": float(tel["ram_percent"]),
                "ram_used_mb": float(tel["ram_used_mb"]),
                "ram_available_mb": float(tel["ram_available_mb"]),
                "process_rss_mb": float(tel["process_rss_mb"]),
                "cpu_temp_c": tel.get("cpu_temp_c", "unavailable"),
                "cpu_temp_provenance": tel.get("cpu_temp_provenance", "unavailable"),
                "queue_length": queue_len,
                "smoothed_telemetry": profile.get("smoothed_telemetry"),
            },
            "resource_budgets": {
                "deadline_ms": float(profile["deadline_ms"]),
                "memory_budget_kb": float(profile["memory_budget_kb"]),
                "runtime_mem_budget_mb": profile.get("runtime_mem_budget_mb"),
                "energy_budget_mj": float(profile["energy_budget_mj"]),
                "min_val_acc_pct": float(min_val_acc_pct),
            },
            "expected_tradeoffs": tradeoffs,
            "switching_time_ms": sw_ms,
            "verification_result": verification_result,
            "live_inference_ms": live_ms,
            "live_sample_batch_acc_pct": live_acc,
            "rollback_result": rollback_result,
            "switch_reason": switch_reason,
            "energy_source": str(selected["energy_source"]),
        }
        self._last_explanation = explanation
        self._transition_history.append(explanation)
        if len(self._transition_history) > 100:
            self._transition_history = self._transition_history[-100:]

        event = RuntimeEvent(
            timestamp=datetime.now(timezone.utc).isoformat(),
            profile_id=str(profile["profile_id"]),
            policy_id=policy,
            cpu_percent=float(tel["cpu_percent"]),
            memory_used_mb=float(tel["ram_used_mb"]),
            memory_available_mb=float(tel["ram_available_mb"]),
            process_rss_mb=float(tel["process_rss_mb"]),
            request_queue_length=queue_len,
            deadline_ms=float(profile["deadline_ms"]),
            memory_budget_kb=float(profile["memory_budget_kb"]),
            energy_budget_mj=float(profile["energy_budget_mj"]),
            previous_candidate_id=prev_id,
            selected_candidate_id=selected["candidate_id"],
            architecture_id=selected["architecture_id"],
            precision=selected["precision"],
            compression_method=selected["compression_method"],
            switch_reason=switch_reason,
            switch_success=switch_success,
            error_message=error_message,
            live_inference_ms=live_ms,
            live_sample_batch_acc_pct=live_acc,
            energy_source=str(selected["energy_source"]),
            switching_time_ms=sw_ms,
            cpu_temp_c=tel.get("cpu_temp_c", "unavailable"),
            telemetry_mode=t_mode,
        )
        event_dict = event.to_dict()
        validate_runtime_event(event_dict)

        if log_event:
            self.events_path.parent.mkdir(parents=True, exist_ok=True)
            with self.events_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(event_dict) + "\n")

        matrix = self.build_feasibility_matrix(
            profile, policy_id=policy, custom_weights=custom_weights, min_val_acc_pct=min_val_acc_pct
        )
        return {
            "event": event_dict,
            "explanation": explanation,
            "selected_candidate": selected,
            "previous_candidate_id": prev_id,
            "feasible_count": len(feasible),
            "rejected_candidates": rejected,
            "feasibility_matrix": matrix,
            "cooldown_state": {
                "steps_since_switch": self._steps_since_switch,
                "cooldown_steps": self.cooldown_steps,
                "cooldown_s": self.cooldown_s,
                "min_score_delta": self.min_score_delta,
                "switch_overhead_weight": self.switch_overhead_weight,
                "runtime_mem_weight": self.runtime_mem_weight,
                "ema_state": dict(self._ema_state),
            },
            "profile": profile,
        }

    def transition_history(self, limit: int = 50) -> list[dict[str, Any]]:
        """Return recent structured transition explanations (newest first)."""
        return list(reversed(self._transition_history[-max(1, min(limit, 100)):]))

    def derive_live_profile(
        self,
        sample: dict[str, Any] | None = None,
        ema_alpha: float = 0.35,
    ) -> dict[str, Any]:
        """Independently evaluate CPU, RAM, thermal & queue signals with EMA smoothing."""
        tel = sample or self.telemetry.latest()
        raw_cpu = float(tel.get("cpu_percent", 0.0))
        raw_ram = float(tel.get("ram_percent", 0.0))
        raw_avail_mb = tel.get("ram_available_mb")
        avail_mb = float(raw_avail_mb) if isinstance(raw_avail_mb, (int, float)) else None
        raw_total_mb = tel.get("ram_total_mb") or self.telemetry.host_profile.get("total_ram_mb")
        total_mb = float(raw_total_mb) if isinstance(raw_total_mb, (int, float)) else None
        raw_q = float(tel.get("request_queue_length", 0))
        raw_temp = tel.get("cpu_temp_c")
        temp_num = float(raw_temp) if isinstance(raw_temp, (int, float)) else None

        def _ema(key: str, val: float) -> float:
            prev = self._ema_state.get(key)
            nxt = val if prev is None else (ema_alpha * val + (1.0 - ema_alpha) * prev)
            self._ema_state[key] = round(nxt, 3)
            return nxt

        cpu = _ema("cpu_percent", raw_cpu)
        ram = _ema("ram_percent", raw_ram)
        q_len = _ema("queue_length", raw_q)
        temp = _ema("cpu_temp_c", temp_num) if temp_num is not None else None

        # Start from nominal budgets and tighten EACH constraint independently (no short-circuiting!)
        deadline_ms = 1.50
        mem_kb = 100.0
        runtime_mem_mb: float | None = 1.50
        eng_mj = 12.0
        triggers: list[str] = []
        notes: list[str] = []

        if cpu >= 75.0 or q_len >= 6.0:
            triggers.append("cpu_pressure")
            deadline_ms = min(deadline_ms, 0.55)
            notes.append(f"CPU={cpu:.1f}%, queue={q_len:.1f}")
        elif cpu >= 55.0:
            triggers.append("cpu_elevated")
            deadline_ms = min(deadline_ms, 0.90)
            notes.append(f"CPU={cpu:.1f}% (elevated)")

        # Scale absolute headroom threshold to active runtime's actual RAM (e.g. ~12% on a 4 GB Pi vs 16 GB PC)
        low_abs_floor = max(384.0, (total_mb * 0.12)) if total_mb else 512.0
        low_abs_ram = avail_mb is not None and avail_mb < low_abs_floor
        if ram >= 85.0 or low_abs_ram:
            triggers.append("ram_pressure")
            mem_kb = min(mem_kb, 18.0)
            runtime_mem_mb = min(runtime_mem_mb, 0.55)
            avail_txt = f", avail={avail_mb:.0f}MB" if avail_mb is not None else ""
            notes.append(f"RAM={ram:.1f}%{avail_txt}")
        elif ram >= 72.0:
            triggers.append("ram_elevated")
            mem_kb = min(mem_kb, 35.0)
            runtime_mem_mb = min(runtime_mem_mb, 0.75)
            notes.append(f"RAM={ram:.1f}% (elevated)")

        # Gracefully skip thermal pressure when OS exposes no temperature sensor
        if temp is not None:
            if temp >= 75.0:
                triggers.append("thermal_pressure")
                eng_mj = min(eng_mj, 4.5)
                deadline_ms = min(deadline_ms, 0.80)
                notes.append(f"Temp={temp:.1f}C")
            elif temp >= 65.0:
                triggers.append("thermal_warm")
                eng_mj = min(eng_mj, 7.0)
                notes.append(f"Temp={temp:.1f}C (warm)")

        # Derive descriptive profile_id without masking combined pressure
        severe_triggers = [t for t in triggers if t in {"cpu_pressure", "ram_pressure", "thermal_pressure"}]
        if len(severe_triggers) >= 2:
            pid = "live_combined_pressure"
            label = "Live Combined Pressure"
            # Extra tightening when multiple resources contend simultaneously
            deadline_ms = min(deadline_ms, 0.45)
            eng_mj = min(eng_mj, 5.0)
        elif severe_triggers == ["cpu_pressure"]:
            pid = "live_cpu_pressure"
            label = "Live CPU Pressure"
        elif severe_triggers == ["ram_pressure"]:
            pid = "live_ram_pressure"
            label = "Live RAM Pressure"
        elif severe_triggers == ["thermal_pressure"]:
            pid = "live_thermal_pressure"
            label = "Live Thermal Pressure"
        elif triggers:
            pid = "live_moderate_pressure"
            label = "Live Elevated Load"
        else:
            if self._prev_live_triggers:
                triggers = ["recovery"]
                pid = "live_recovery_normal"
                label = "Live Recovery (Nominal)"
                notes.append("Returned to nominal headroom")
            else:
                triggers = ["nominal"]
                pid = "live_nominal"
                label = "Live Nominal"
                notes.append(f"CPU={cpu:.1f}%, RAM={ram:.1f}%, queue={q_len:.1f}")

        self._prev_live_triggers = [t for t in triggers if t not in {"nominal", "recovery"}]
        temp_note = f"{temp:.1f}C" if temp is not None else "unavailable"
        return {
            "profile_id": pid,
            "label": label,
            "node_condition": " | ".join(notes) + f" | temp={temp_note}",
            "triggering_constraints": triggers,
            "deadline_ms": deadline_ms,
            "memory_budget_kb": mem_kb,
            "runtime_mem_budget_mb": runtime_mem_mb,
            "energy_budget_mj": eng_mj,
            "request_queue_length": max(1, int(round(q_len))),
            "provenance": "measured",
            "telemetry_mode": "live",
            "smoothed_telemetry": {
                "cpu_percent": round(cpu, 1),
                "ram_percent": round(ram, 1),
                "queue_length": round(q_len, 2),
                "cpu_temp_c": round(temp, 1) if temp is not None else "unavailable",
                "cpu_temp_provenance": "measured" if temp is not None else "unavailable",
                "ema_alpha": ema_alpha,
            },
        }

    def step_from_live_telemetry(
        self,
        sample: dict[str, Any] | None = None,
        policy_id: str | None = None,
        log_event: bool = False,
        ema_alpha: float = 0.35,
    ) -> dict[str, Any]:
        """Run one closed-loop adaptation step using live host CPU, RAM, temp & queue."""
        with self._lock:
            live_prof = self.derive_live_profile(sample=sample, ema_alpha=ema_alpha)
            return self.step(live_prof, policy_id=policy_id, log_event=log_event)

    def step_from_scheduler_state(
        self,
        queue_depth: int,
        min_pending_deadline_ms: float | None,
        observed_latency_ms: float | None = None,
        deadline_misses: int = 0,
        log_event: bool = False,
    ) -> dict[str, Any]:
        """Adapt model selection directly from scheduler queue depth, task deadlines & live latency."""
        with self._lock:
            tel = self.telemetry.latest()
            triggers: list[str] = []
            deadline_ms = 1.50
            mem_kb = 100.0
            runtime_mem_mb = 1.50
            eng_mj = 12.0
            policy = "balanced"

            if queue_depth >= 4:
                triggers.append("queue_pressure")
                deadline_ms = min(deadline_ms, 0.50)
                policy = "latency_first"
            if min_pending_deadline_ms is not None and min_pending_deadline_ms <= 0.85:
                triggers.append("tight_task_deadline")
                deadline_ms = min(deadline_ms, max(0.35, float(min_pending_deadline_ms)))
                policy = "latency_first"
            if (
                observed_latency_ms is not None
                and min_pending_deadline_ms is not None
                and observed_latency_ms > min_pending_deadline_ms
            ):
                triggers.append("observed_latency_overrun")
                deadline_ms = min(deadline_ms, max(0.35, float(min_pending_deadline_ms) * 0.8))
                policy = "latency_first"
            if deadline_misses >= 1:
                triggers.append("deadline_misses")
                deadline_ms = min(deadline_ms, 0.45)
                policy = "latency_first"

            # Keep RAM constraint independent (respect live RAM pressure if also present)
            if float(tel.get("ram_percent", 0.0)) >= 85.0:
                triggers.append("ram_pressure")
                mem_kb = min(mem_kb, 18.0)
                runtime_mem_mb = min(runtime_mem_mb, 0.55)

            if not triggers:
                if queue_depth == 0:
                    triggers = ["recovery"]
                    pid = "scheduler_recovery_normal"
                    label = "Scheduler Recovery (Queue Clear)"
                else:
                    triggers = ["nominal"]
                    pid = "scheduler_nominal"
                    label = "Scheduler Nominal"
            elif len(triggers) >= 2:
                pid = "scheduler_demand_surge"
                label = "Scheduler Multi-Constraint Surge"
            else:
                pid = f"scheduler_{triggers[0]}"
                label = f"Scheduler {triggers[0].replace('_', ' ').title()}"

            prof = {
                "profile_id": pid,
                "label": label,
                "node_condition": (
                    f"queue={queue_depth}, min_dl={min_pending_deadline_ms}ms, "
                    f"obs_lat={observed_latency_ms}ms, misses={deadline_misses}"
                ),
                "triggering_constraints": triggers,
                "deadline_ms": round(deadline_ms, 3),
                "memory_budget_kb": mem_kb,
                "runtime_mem_budget_mb": runtime_mem_mb,
                "energy_budget_mj": eng_mj,
                "request_queue_length": max(1, int(queue_depth)),
                "provenance": "measured",
                "telemetry_mode": "live",
            }
            return self.step(prof, policy_id=policy, log_event=log_event)


    def evaluate_baselines(
        self, profile_sequence: list[dict[str, Any]], policy_id: str = "balanced"
    ) -> list[dict[str, Any]]:
        """Compare Static FP32, Fixed Pruned FP32, Fixed INT8, and SAGE-EDGE Adaptive."""
        if not self.candidates:
            return []

        def _find(cid: str) -> dict[str, Any]:
            return next((c for c in self.candidates if c["candidate_id"] == cid), self.candidates[0])

        static_strategies = [
            ("Static (Full FP32)", _find("mlp_full_fp32")),
            ("Fixed Compression (Pruned FP32)", _find("mlp_prune35_fp32")),
            ("Fixed Precision (Full INT8)", _find("mlp_full_int8_channel")),
        ]

        rows: list[dict[str, Any]] = []
        for name, cand in static_strategies:
            lat_sum = 0.0
            eng_sum = 0.0
            acc_sum = 0.0
            deadline_misses = 0
            mem_violations = 0
            for prof in profile_sequence:
                lat_sum += float(cand["median_latency_ms"])
                eng_sum += float(cand["energy_per_inference_mj"])
                acc_sum += float(cand["test_accuracy_pct"])
                if float(cand["p95_latency_ms"]) > float(prof["deadline_ms"]):
                    deadline_misses += 1
                if float(cand["tensor_memory_kb"]) > float(prof["memory_budget_kb"]):
                    mem_violations += 1
            n = max(1, len(profile_sequence))
            rows.append(
                {
                    "strategy": name,
                    "avg_test_accuracy_pct": round(acc_sum / n, 2),
                    "total_median_latency_ms": round(lat_sum, 4),
                    "total_est_energy_mj": round(eng_sum, 4),
                    "deadline_misses": deadline_misses,
                    "memory_violations": mem_violations,
                    "auto_switches": 0,
                    "energy_source": cand["energy_source"],
                }
            )

        sim = AdaptiveController(
            self.project_root,
            self.telemetry,
            cooldown_steps=self.cooldown_steps,
            min_score_delta=self.min_score_delta,
        )
        lat_sum = 0.0
        eng_sum = 0.0
        acc_sum = 0.0
        deadline_misses = 0
        mem_violations = 0
        switches = 0
        prev_cid: str | None = None
        for prof in profile_sequence:
            res = sim.step(prof, policy_id=policy_id, log_event=False)
            cand = res["selected_candidate"]
            if prev_cid is not None and cand["candidate_id"] != prev_cid:
                switches += 1
            prev_cid = cand["candidate_id"]
            lat_sum += float(cand["median_latency_ms"])
            eng_sum += float(cand["energy_per_inference_mj"])
            acc_sum += float(cand["test_accuracy_pct"])
            if float(cand["p95_latency_ms"]) > float(prof["deadline_ms"]):
                deadline_misses += 1
            if float(cand["tensor_memory_kb"]) > float(prof["memory_budget_kb"]):
                mem_violations += 1
        n = max(1, len(profile_sequence))
        rows.append(
            {
                "strategy": f"SAGE-EDGE Adaptive ({policy_id})",
                "avg_test_accuracy_pct": round(acc_sum / n, 2),
                "total_median_latency_ms": round(lat_sum, 4),
                "total_est_energy_mj": round(eng_sum, 4),
                "deadline_misses": deadline_misses,
                "memory_violations": mem_violations,
                "auto_switches": switches,
                "energy_source": "estimated",
            }
        )
        return rows


class LiveAutoAdapter:
    """Optional background closed-loop monitor that invokes step_from_live_telemetry()."""

    def __init__(
        self,
        controller: AdaptiveController,
        interval_s: float = 2.0,
        ema_alpha: float = 0.35,
    ) -> None:
        self.controller = controller
        self.interval_s = max(0.5, float(interval_s))
        self.ema_alpha = float(ema_alpha)
        self._enabled = False
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_decision: dict[str, Any] | None = None
        self._ticks = 0
        self._auto_switches = 0

    @property
    def enabled(self) -> bool:
        return self._enabled

    def status(self) -> dict[str, Any]:
        return {
            "enabled": self._enabled,
            "interval_s": self.interval_s,
            "ema_alpha": self.ema_alpha,
            "ticks": self._ticks,
            "auto_switches": self._auto_switches,
            "ema_state": dict(self.controller._ema_state),
            "last_profile": self._last_decision["profile"] if self._last_decision else None,
            "last_switch_reason": self._last_decision["event"]["switch_reason"] if self._last_decision else None,
            "last_selected_candidate_id": self._last_decision["event"]["selected_candidate_id"] if self._last_decision else None,
        }

    def start(self, interval_s: float | None = None, ema_alpha: float | None = None) -> None:
        if interval_s is not None:
            self.interval_s = max(0.5, float(interval_s))
        if ema_alpha is not None:
            self.ema_alpha = max(0.05, min(1.0, float(ema_alpha)))
        if self._enabled and self._thread and self._thread.is_alive():
            return
        self._enabled = True
        self._stop_event.clear()

        def _loop() -> None:
            while not self._stop_event.wait(self.interval_s):
                if not self._enabled:
                    break
                try:
                    prev = self.controller.active_candidate_id
                    dec = self.controller.step_from_live_telemetry(
                        log_event=False, ema_alpha=self.ema_alpha
                    )
                    self._ticks += 1
                    if prev is not None and dec["event"]["selected_candidate_id"] != prev:
                        self._auto_switches += 1
                        # Only persist runtime_events.jsonl when a switch actually occurs
                        self.controller.events_path.parent.mkdir(parents=True, exist_ok=True)
                        with self.controller.events_path.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(dec["event"]) + "\n")
                    self._last_decision = dec
                except Exception:
                    pass

        self._thread = threading.Thread(target=_loop, name="sage-edge-autoadapt", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._enabled = False
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
