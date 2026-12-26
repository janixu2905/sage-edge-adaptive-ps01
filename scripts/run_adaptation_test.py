"""Unattended 6-step profile transition test & baseline comparison.

Does not mutate results/runtime_events.jsonl unless --log-events is explicitly passed.
Prints controller state, budgets, live readings, monotonic clock, infeasible violations,
and verifies post-dwell recovery to the preferred candidate.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.controller import AdaptiveController, PROFILES
from core.telemetry import TelemetryCollector


def main() -> None:
    parser = argparse.ArgumentParser(description="SAGE-EDGE 6-Step Adaptation Audit")
    parser.add_argument(
        "--log-events",
        action="store_true",
        help="Append transition events to results/runtime_events.jsonl (off by default for clean audits).",
    )
    args = parser.parse_args()

    telemetry = TelemetryCollector(refresh_ms=500)
    telemetry.start()
    try:
        ctrl = AdaptiveController(PROJECT_ROOT, telemetry)
        seq_keys = [
            "normal",
            "memory_constrained",
            "strict_deadline",
            "low_energy",
            "extreme_infeasible",
            "recovery_normal",
        ]
        print("=== SAGE-EDGE 6-STEP ADAPTATION TEST ===")
        for idx, key in enumerate(seq_keys, start=1):
            t_mono = round(time.monotonic(), 3)
            res = ctrl.step(PROFILES[key], policy_id="balanced", log_event=args.log_events)
            ev = res["event"]
            exp = res["explanation"]
            cd = res["cooldown_state"]
            b = exp["resource_budgets"]
            r = exp["actual_resource_readings"]
            print(
                f"[{idx}/6] profile={key:20s} -> selected={ev['selected_candidate_id']:24s} "
                f"({ev['precision']}) | live_ms={ev['live_inference_ms']} | "
                f"ok={ev['switch_success']} | feas={res['feasible_count']} | "
                f"step={cd['steps_since_switch']}/{cd['cooldown_steps']} | mono={t_mono}s"
            )
            print(
                f"      budgets(dl={b['deadline_ms']}ms mem={b['memory_budget_kb']}KB "
                f"peak={b['runtime_mem_budget_mb']}MB eng={b['energy_budget_mj']}mJ) | "
                f"readings(cpu={r['cpu_percent']}% ram={r['ram_percent']}% temp={r['cpu_temp_c']} q={r['queue_length']})"
            )
            print(f"      reason={ev['switch_reason']}")
            if exp["infeasible_state"]:
                print(f"      infeasible_violations={exp['violated_constraints']}")

        # Verify recovery settles back on preferred candidate if step 6 was held by cooldown
        if ctrl.active_candidate_id != "mlp_prune35_int8_channel":
            rec2 = ctrl.step(PROFILES["recovery_normal"], policy_id="balanced", log_event=args.log_events)
            ev2 = rec2["event"]
            print(
                f"[6b]  post-dwell recovery -> selected={ev2['selected_candidate_id']} | "
                f"ok={ev2['switch_success']} | {ev2['switch_reason']}"
            )

        print("\n=== BASELINE VS ADAPTIVE COMPARISON ===")
        seq = [PROFILES[k] for k in seq_keys]
        rows = ctrl.evaluate_baselines(seq, policy_id="balanced")
        for row in rows:
            print(
                f"  {row['strategy']:34s} | avg_test={row['avg_test_accuracy_pct']:5.2f}% | "
                f"lat_sum={row['total_median_latency_ms']:7.4f}ms | "
                f"eng_sum={row['total_est_energy_mj']:7.3f}mJ | "
                f"miss={row['deadline_misses']} | mem_viol={row['memory_violations']} | "
                f"switches={row['auto_switches']}"
            )
    finally:
        telemetry.stop()


if __name__ == "__main__":
    main()
