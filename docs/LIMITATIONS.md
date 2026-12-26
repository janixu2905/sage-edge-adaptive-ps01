# Honest Limitations, Provenance & Raspberry Pi 4 Checklist

## 1. Measurement Provenance Rules
Every metric in SAGE-EDGE carries one of four strict labels:
- **`measured`**: Direct OS/hardware/timer readings (`time.perf_counter()`, `psutil`, `tracemalloc`, Linux thermal zone, Intel RAPL / INA219 when attached).
- **`estimated`**: Analytical energy model `energy_per_inference_mj = active_power_watts * latency_ms` (`15.0 W` workstation / `4.5 W` Raspberry Pi 4 baseline). Relative candidate ordering reflects measured latency differences; absolute mJ carries ~±40% uncertainty.
- **`simulated`**: Scripted resource-constraint profile budgets (`deadline_ms`, `memory_budget_kb`, `energy_budget_mj`) used to test controlled transitions reproducibly.
- **`synthetic`**: The **Remote Diesel Generator Health Monitoring** dataset (`core/generator_scenario.py`), generated deterministically (`seed=42`) from physically motivated engineering distributions rather than field sensor logs.
- **`unavailable`**: Sensors not exposed by the host OS (e.g., CPU temperature on Windows without admin WMI/PDH drivers, or `vcgencmd` throttling flags outside Raspberry Pi OS).

## 2. Current Hardware-Dependent Gaps
- **Physical Raspberry Pi 4 Model B (4 GB ARM64) Run Pending:** This workspace ran on Windows 11 (AMD64). **No Raspberry Pi 4 numbers have been fabricated.** Run the exact checklist below on physical Pi 4 hardware to populate verified ARM64 measurements:
  ```bash
  sudo apt update && sudo apt install -y python3-venv python3-numpy python3-psutil python3-sklearn
  python3 -m venv --system-site-packages .venv
  .venv/bin/pip install fastapi uvicorn pytest matplotlib
  .venv/bin/python scripts/run_full_benchmark.py --warmup 5 --trials 40 --repeats-per-phase 10
  .venv/bin/python -m pytest tests/ -v
  ```
- **Hardware Power Measurement:** On Windows 11 AMD64, Intel RAPL/INA219 sensors are not directly accessible via sysfs. Attaching an **INA219 I2C monitor** on Raspberry Pi 4 (`/dev/i2c-1`, address `0x40`, with `pip install smbus2`) or running on Linux with readable `/sys/class/powercap/intel-rapl:0/energy_uj` automatically upgrades `energy_source` from `"estimated"` to `"measured"`.

## 3. Model, Monitoring & Platform Scope Limitations
- **Windows vs Raspberry Pi 4 Telemetry Differences:**
  - **CPU Sampling:** Overall CPU utilization is derived directly as the mean of `psutil.cpu_percent(interval=None, percpu=True)` so overall and per-core metrics share the exact same sampling interval. All logical processors are displayed without truncation.
  - **Temperature & Throttling:** On Windows 11, CPU temperature and `vcgencmd get_throttled` are honestly reported as `unavailable` (no synthetic fallback). On Raspberry Pi OS ARM64, temperature is read from `/sys/class/thermal/thermal_zone0/temp` and throttling from `vcgencmd`.
  - **Load Average:** `os.getloadavg()` is POSIX-only (`unavailable` on Windows; `measured` on Raspberry Pi 4).
  - **Scheduler Integration:** `WorkloadScheduler` invokes `controller.step_from_scheduler_state()` on queue depth, tightest pending task deadline, observed latency overruns, and deadline misses, and triggers a recovery check once the queue empties. On high-core desktop CPUs, tiny batch=1 MLP inferences drain quickly so deadline pressure is less severe than on a 4-core ARM Cortex-A72 Pi 4.
- **Compact Tabular / Vision MLP Models Only:** Current candidates are compact NumPy-based MLPs (64-feature `load_digits` and 8-feature synthetic generator telemetry) chosen for deterministic zero-GPU CPU inference on Raspberry Pi 4. Large CNN/transformer models (ONNX Runtime / TFLite / TensorRT) are outside the current `.npz` engine scope.
- **CPU-Only Execution & FP16 Behavior:** ARM Cortex-A72 (Raspberry Pi 4) lacks a native FP16 arithmetic unit; FP16 halves tensor RAM (`0.50x`) while compute latency may match or exceed FP32.
- **Competition Eligibility:** Submission rules, dataset restrictions, and hardware requirements for AICUXORA should be verified directly against the official event guidelines; this project makes no unverified eligibility claim.
