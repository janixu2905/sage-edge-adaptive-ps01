# SAGE-EDGE — 3-Minute Live Demonstration Script (AICUXORA PS-01)

**Target URL:** `http://127.0.0.1:8086`  
**Scenario:** Non-combat remote diesel generator health monitoring & edge AI resource adaptation.

## 0:00 – 0:30 | Problem & Architecture (Mission Control)
1. Open **Mission Control** (`http://127.0.0.1:8086`).
2. Point to the **host pill**, **MEASURED / ESTIMATED / SIMULATED** provenance badges, and the **6-stage Closed-Loop Control Pipeline**.
3. Emphasize: *Zero fabricated numbers — every metric declares its exact provenance.*

## 0:30 – 1:15 | Live Auto-Adaptation & Anti-Oscillation (Mission Control)
1. Click **Run Live Tick** (or **Enable Auto-Adapt**) to show EMA-smoothed live CPU, RAM, temperature, and queue telemetry driving model selection.
2. Explain **cooldown/dwell**, **hysteresis (`min_score_delta`)**, **switching-overhead penalty**, and **runtime peak memory** accounting.
3. Click **Run Demo** on the **Remote Generator Health Demo (Non-Combat)** card — show the 5-phase sequence (`Nominal → Multi-Sensor Logging → Load Surge → Off-Grid Solar Reserve → Recovery`) adapting between FP32/INT8/Pruned+INT8 while preserving fault recall and real predictions.

## 1:15 – 2:00 | Fair 4-Mode Comparison & Concurrent EDF (Benchmark Centre)
1. Open **Benchmark Centre**.
2. Point to the **Fair End-to-End 4-Mode Comparison** table and **embedded plot** comparing:
   - Static FP32
   - Fixed Compression (Pruned FP32)
   - Fixed Precision (Full INT8)
   - SAGE-EDGE Adaptive (`balanced`)
   on the **exact same frozen dataset and 6-phase workload** with real `.npz` inference.
3. Click **Run Concurrent EDF** to show concurrent multi-deadline arrivals, deadline misses, compliance %, throughput, p50/p95 latency, and mid-burst controller response.
4. Highlight export buttons: **CSV**, **JSON**, **PNG Plot**, and **Report JSON**.

## 2:00 – 2:35 | Compression, NAS & Transparency (Compression Lab / Diagnostics)
1. Open **Compression Lab**: show FP32 vs FP16 vs INT8 (`per_tensor` & `per_channel` w/ INT32 accumulation) vs Structured L1 Pruning vs Low-Rank SVD vs Mixed Precision.
2. Highlight that **Bounded Architecture Search** can now **register its winning candidate** into `candidate_manifest.json` for immediate runtime use (`register_best=true`).

## 2:35 – 3:00 | Verification & Honest Limitations
1. Show the repeatable `pytest` suite (`22` passing tests across contracts, rollback, live EMA damping, concurrent EDF, NAS registration, fair comparison, and generator demo).
2. State honestly:
   - Energy is `estimated` on Windows hosts without RAPL/INA219 sensors (measured automatically when RAPL / INA219 / Linux power_supply is present).
   - Physical **Raspberry Pi 4 Model B (4 GB ARM64)** measurements are **pending hardware execution** using `python scripts/run_full_benchmark.py`.
