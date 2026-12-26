# SAGE-EDGE Architecture & Data Flow

## System Component Diagram

```mermaid
flowchart LR
    subgraph Build["1. Build, Optimization & NAS"]
        DS["sklearn load_digits\n(Frozen Split .npz)"] --> TR["MLP Trainer\n(FP32 Reference)"]
        GEN["core/generator_scenario.py\n(Synthetic Generator Demo)"] --> ART
        TR --> CMP["core/compression.py\n(L1 Prune / SVD / FP16 / INT8 / Mixed)"]
        TR --> NAS["core/arch_search.py\n(Bounded NAS + Manifest Register)"]
        CMP --> ART["artifacts/models/*.npz\n+ SHA-256"]
        NAS --> ART
        ART --> BM["core/benchmarks.py\n(Separate load_ms, trials, tracemalloc, temp)"]
        BM --> MAN["artifacts/candidate_manifest.json"]
        BM --> RAW["results/raw/*.csv\n+ summary.csv\n+ experiment_ledger.csv"]
    end

    subgraph Runtime["2. Live Telemetry, Energy & Closed-Loop Control"]
        TEL["core/telemetry.py\n(60-Sample Ring Buffer + Temp/Throttling)"] --> CTL["core/controller.py\n(Filter -> Effective Score w/ Switch & RAM -> EMA/Dwell)"]
        ENG["core/energy.py\n(RAPL / INA219 / power_supply / Analytical Fallback)"] --> CTL
        ENG --> BM
        MAN --> CTL
        AUTO["LiveAutoAdapter\n(EMA-Smoothed Background Loop)"] --> CTL
        SCH["core/scheduler.py\n(Concurrent Priority + EDF + Aging + Hook)"] <--> CTL
        CTL --> EVT["results/runtime_events.jsonl"]
        CTL --> INF["core/inference_engine.py\n(Validated .npz Forward Pass)"]
        INF --> TEL
    end

    subgraph Eval["3. Fair Experimental Comparison"]
        FC["core/comparison.py\n(Real Inference: Static FP32 / Fixed / Adaptive)"] --> EXP["results/fair_comparison.{csv,json}\n+ results/plots/*.{png,svg}"]
    end

    subgraph UI["4. Mission Control Dashboard (Port 8086, Offline-Safe)"]
        SRV["dashboard/server.py\n(FastAPI + Uvicorn)"] <--> CTL
        SRV <--> AUTO
        SRV <--> SCH
        SRV <--> FC
        SRV <--> TEL
        WEB["index.html + styles.css + app.js\n(11 Tactical Views, Zero CDN)"] <--> SRV
    end
```

## Controller Algorithm (`core/controller.py`)

1. **Hard Constraint Filter:** Keep candidates where `p95_latency_ms <= deadline_ms`, `tensor_memory_kb <= memory_budget_kb`, and `energy_per_inference_mj <= energy_budget_mj`.
2. **Policy Objective Ranker:** Normalize `validation_accuracy_pct`, `median_latency_ms`, `tensor_memory_kb`, and `energy_per_inference_mj` across the manifest and score according to `balanced`, `accuracy_first`, `latency_first`, or `low_energy`.
3. **Cooldown & Hysteresis Guard:** Hold active candidate if still feasible and `steps_since_switch < cooldown_steps` or score gain `< min_score_delta`. **Immediately overridden** if the active candidate violates any new constraint.
4. **Honest Infeasible Fallback:** If 0 candidates are feasible, set `switch_success = false`, record exact violated constraints in `error_message`, and execute the minimum-violation fallback candidate.

## Provenance & Data Contract (`core/data_contract.py`)

Every metric carries explicit provenance: `measured` (OS/clock/`psutil`/`tracemalloc`), `estimated` (analytical energy formula `P_active_watts * median_latency_ms`), `simulated` (scripted profile budgets), or `unavailable` (missing hardware sensor such as CPU temp on Windows).
