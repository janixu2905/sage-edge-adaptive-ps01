"""Priority + Earliest-Deadline-First (EDF) workload scheduler with starvation aging."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import threading
import time
from typing import Any, Callable
import uuid

import numpy as np

from core.inference_engine import InferenceEngine
from core.telemetry import TelemetryCollector


@dataclass
class ScheduledTask:
    """Single inference task in the bounded workload queue."""

    task_id: str
    submitted_at: str
    submitted_mono: float
    input_ref: str
    payload: Any
    priority: int  # 1 = high (alert), 2 = normal (telemetry), 3 = low (batch)
    deadline_ms: float
    status: str = "queued"  # queued | completed | error
    selected_candidate: str | None = None
    completed_at: str | None = None
    latency_ms: float | None = None
    deadline_met: bool | None = None
    error: str | None = None

    def to_public_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("payload", None)
        d.pop("submitted_mono", None)
        return d


class WorkloadScheduler:
    """Bounded priority + EDF scheduler with starvation-aging protection."""

    def __init__(
        self,
        engine: InferenceEngine,
        telemetry: TelemetryCollector | None = None,
        max_queue_size: int = 64,
        aging_boost_ms: float = 15.0,
        controller: Any | None = None,
    ) -> None:
        self.engine = engine
        self.telemetry = telemetry
        self.controller = controller
        self.max_queue_size = max_queue_size
        self.aging_boost_ms = aging_boost_ms
        self._queue: list[ScheduledTask] = []
        self._lock = threading.Lock()
        self._completed: deque[dict[str, Any]] = deque(maxlen=150)

    @property
    def queue_length(self) -> int:
        with self._lock:
            return len(self._queue)

    def recent_completed(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._completed)
        return list(reversed(items[-limit:]))

    def submit(
        self,
        payload: Any,
        input_ref: str = "sample",
        priority: int = 2,
        deadline_ms: float = 10.0,
    ) -> ScheduledTask:
        """Enqueue an inference task, enforcing bounded queue capacity."""
        with self._lock:
            if len(self._queue) >= self.max_queue_size:
                raise RuntimeError(f"Workload queue full (max={self.max_queue_size})")
            task = ScheduledTask(
                task_id=uuid.uuid4().hex[:8],
                submitted_at=datetime.now(timezone.utc).isoformat(),
                submitted_mono=time.perf_counter(),
                input_ref=input_ref,
                payload=payload,
                priority=max(1, min(3, int(priority))),
                deadline_ms=float(deadline_ms),
            )
            self._queue.append(task)
            q_len = len(self._queue)
        if self.telemetry:
            self.telemetry.update_inference_metrics(queue_length=q_len)
        return task

    def _pop_next_locked(self, now_mono: float) -> ScheduledTask | None:
        if not self._queue:
            return None

        def _sort_key(idx: int) -> tuple[int, float]:
            t = self._queue[idx]
            wait_ms = (now_mono - t.submitted_mono) * 1000.0
            aging_steps = int(wait_ms // self.aging_boost_ms) if self.aging_boost_ms > 0 else 0
            eff_prio = max(0, t.priority - aging_steps)
            return (eff_prio, t.deadline_ms)

        best_idx = min(range(len(self._queue)), key=_sort_key)
        return self._queue.pop(best_idx)

    def drain(self, standardize: bool = False) -> dict[str, Any]:
        """Execute all queued tasks in Priority + EDF order and return summary stats."""
        t_start = time.perf_counter()
        executed: list[dict[str, Any]] = []
        latencies: list[float] = []
        misses = 0

        while True:
            with self._lock:
                task = self._pop_next_locked(time.perf_counter())
            if task is None:
                break

            rec = self.engine.predict(
                task.payload, input_reference=task.input_ref, standardize=standardize
            )
            elapsed_since_submit_ms = round((time.perf_counter() - task.submitted_mono) * 1000.0, 4)
            task.completed_at = datetime.now(timezone.utc).isoformat()
            task.selected_candidate = rec.candidate_id
            task.latency_ms = rec.latency_ms
            if rec.status == "ok" and rec.latency_ms is not None:
                task.status = "completed"
                latencies.append(float(rec.latency_ms))
                task.deadline_met = elapsed_since_submit_ms <= task.deadline_ms
                if not task.deadline_met:
                    misses += 1
            else:
                task.status = "error"
                task.deadline_met = False
                task.error = rec.error_message
                misses += 1

            pub = task.to_public_dict()
            pub["end_to_end_ms"] = elapsed_since_submit_ms
            with self._lock:
                self._completed.append(pub)
            executed.append(pub)

        total_s = max(time.perf_counter() - t_start, 1e-6)
        tput = round(len(executed) / total_s, 2) if executed else 0.0
        n_exec = len(executed)
        compliance = round(((n_exec - misses) / n_exec) * 100.0, 2) if n_exec else 100.0
        p50_ms = round(float(np.median(latencies)), 4) if latencies else 0.0
        p95_ms = round(float(np.percentile(latencies, 95)), 4) if latencies else 0.0

        if self.telemetry:
            self.telemetry.update_inference_metrics(
                queue_length=0,
                deadline_misses_delta=misses,
                request_arrival_rate=tput,
            )

        return {
            "tasks_executed": n_exec,
            "deadline_miss_count": misses,
            "deadline_compliance_pct": compliance,
            "throughput_tasks_s": tput,
            "p50_latency_ms": p50_ms,
            "p95_latency_ms": p95_ms,
            "tasks": executed,
        }

    def run_concurrent_workload(
        self,
        samples: np.ndarray,
        num_tasks: int = 18,
        arrival_interval_ms: float = 2.0,
        controller_hook: Callable[[int, int], dict[str, Any] | None] | None = None,
        standardize: bool = False,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Run concurrent multi-deadline task arrivals while a Priority+EDF worker drains them.

        Optionally invokes ``controller_hook(queue_depth, misses_so_far)`` mid-burst so the
        AdaptiveController can respond dynamically to changing demand.
        """
        rng = np.random.default_rng(seed)
        producer_done = threading.Event()
        executed: list[dict[str, Any]] = []
        latencies: list[float] = []
        end_to_end_ms_list: list[float] = []
        controller_actions: list[dict[str, Any]] = []
        misses = 0
        max_queue_seen = 0
        per_priority: dict[int, dict[str, int]] = {
            1: {"total": 0, "misses": 0},
            2: {"total": 0, "misses": 0},
            3: {"total": 0, "misses": 0},
        }
        t_start = time.perf_counter()

        def _producer() -> None:
            nonlocal max_queue_seen
            try:
                for i in range(num_tasks):
                    idx = int(i % len(samples))
                    prio = 1 if i % 3 == 0 else (2 if i % 3 == 1 else 3)
                    # Tight, mixed deadlines per priority class
                    if prio == 1:
                        dl_ms = float(rng.choice([0.8, 1.2, 2.0]))
                    elif prio == 2:
                        dl_ms = float(rng.choice([2.5, 4.0, 6.0]))
                    else:
                        dl_ms = float(rng.choice([6.0, 10.0, 15.0]))
                    try:
                        self.submit(
                            payload=samples[idx : idx + 1],
                            input_ref=f"conc_{i}_p{prio}",
                            priority=prio,
                            deadline_ms=dl_ms,
                        )
                        q = self.queue_length
                        if q > max_queue_seen:
                            max_queue_seen = q
                    except RuntimeError:
                        pass
                    if arrival_interval_ms > 0:
                        time.sleep(arrival_interval_ms / 1000.0)
            finally:
                producer_done.set()

        prod_thread = threading.Thread(target=_producer, name="sage-edge-producer", daemon=True)
        prod_thread.start()

        last_hook_idx = 0
        last_observed_lat_ms: float | None = None
        recovery_decision: dict[str, Any] | None = None

        while not producer_done.is_set() or self.queue_length > 0:
            with self._lock:
                q_now = len(self._queue)
                min_dl = min((t.deadline_ms for t in self._queue), default=None)

            should_check = (
                len(executed) - last_hook_idx >= 4
                or (q_now >= 4 and len(executed) > last_hook_idx)
                or (min_dl is not None and min_dl <= 0.85 and len(executed) > last_hook_idx)
                or (misses > 0 and len(controller_actions) == 0)
            )
            if should_check:
                last_hook_idx = len(executed)
                if controller_hook is not None:
                    try:
                        act = controller_hook(q_now, misses)
                        if act:
                            controller_actions.append(act)
                    except Exception:
                        pass
                elif self.controller is not None:
                    try:
                        dec = self.controller.step_from_scheduler_state(
                            queue_depth=q_now,
                            min_pending_deadline_ms=min_dl,
                            observed_latency_ms=last_observed_lat_ms,
                            deadline_misses=misses,
                            log_event=False,
                        )
                        exp = dec.get("explanation", {})
                        controller_actions.append(
                            {
                                "trigger": exp.get("triggering_constraint", []),
                                "queue_depth": q_now,
                                "min_pending_deadline_ms": min_dl,
                                "observed_latency_ms": last_observed_lat_ms,
                                "misses_so_far": misses,
                                "previous_candidate_id": exp.get("previous_model"),
                                "selected_candidate_id": exp.get("selected_model"),
                                "switching_time_ms": exp.get("switching_time_ms"),
                                "verification_result": exp.get("verification_result"),
                                "switch_reason": exp.get("switch_reason"),
                            }
                        )
                    except Exception:
                        pass

            with self._lock:
                task = self._pop_next_locked(time.perf_counter())
            if task is None:
                time.sleep(0.0005)
                continue

            rec = self.engine.predict(
                task.payload, input_reference=task.input_ref, standardize=standardize
            )
            if rec.latency_ms is not None:
                last_observed_lat_ms = float(rec.latency_ms)
            e2e_ms = round((time.perf_counter() - task.submitted_mono) * 1000.0, 4)
            task.completed_at = datetime.now(timezone.utc).isoformat()
            task.selected_candidate = rec.candidate_id
            task.latency_ms = rec.latency_ms
            per_priority[task.priority]["total"] += 1

            if rec.status == "ok" and rec.latency_ms is not None:
                task.status = "completed"
                latencies.append(float(rec.latency_ms))
                end_to_end_ms_list.append(e2e_ms)
                task.deadline_met = e2e_ms <= task.deadline_ms
                if not task.deadline_met:
                    misses += 1
                    per_priority[task.priority]["misses"] += 1
            else:
                task.status = "error"
                task.deadline_met = False
                task.error = rec.error_message
                misses += 1
                per_priority[task.priority]["misses"] += 1

            pub = task.to_public_dict()
            pub["end_to_end_ms"] = e2e_ms
            with self._lock:
                self._completed.append(pub)
            executed.append(pub)

        prod_thread.join(timeout=2.0)

        # Post-burst recovery transition when integrated controller is wired
        if controller_hook is None and self.controller is not None:
            try:
                rec_dec = self.controller.step_from_scheduler_state(
                    queue_depth=0,
                    min_pending_deadline_ms=None,
                    observed_latency_ms=last_observed_lat_ms,
                    deadline_misses=0,
                    log_event=False,
                )
                recovery_decision = rec_dec.get("explanation")
            except Exception:
                recovery_decision = None
        total_s = max(time.perf_counter() - t_start, 1e-6)
        n_exec = len(executed)
        tput = round(n_exec / total_s, 2) if n_exec else 0.0
        compliance = round(((n_exec - misses) / n_exec) * 100.0, 2) if n_exec else 100.0

        if self.telemetry:
            self.telemetry.update_inference_metrics(
                queue_length=0,
                deadline_misses_delta=misses,
                request_arrival_rate=tput,
            )

        return {
            "mode": "concurrent_priority_edf",
            "tasks_submitted": num_tasks,
            "tasks_executed": n_exec,
            "max_queue_depth": max_queue_seen,
            "deadline_miss_count": misses,
            "deadline_compliance_pct": compliance,
            "throughput_tasks_s": tput,
            "elapsed_ms": round(total_s * 1000.0, 2),
            "p50_inference_ms": round(float(np.median(latencies)), 4) if latencies else 0.0,
            "p95_inference_ms": round(float(np.percentile(latencies, 95)), 4) if latencies else 0.0,
            "p50_end_to_end_ms": round(float(np.median(end_to_end_ms_list)), 4) if end_to_end_ms_list else 0.0,
            "p95_end_to_end_ms": round(float(np.percentile(end_to_end_ms_list, 95)), 4) if end_to_end_ms_list else 0.0,
            "per_priority": per_priority,
            "controller_responses": controller_actions,
            "recovery_decision": recovery_decision,
            "tasks": executed,
        }
