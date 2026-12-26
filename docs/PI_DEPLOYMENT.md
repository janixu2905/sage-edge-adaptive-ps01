# Raspberry Pi 4 Deployment, Proxy & Security Guide

**Architecture:** The **Raspberry Pi 4 Model B (4 GB ARM64)** runs the SAGE-EDGE backend & inference runtime. The **Windows workstation** runs the local SAGE-EDGE backend + browser UI, and proxies all Pi requests server-side through `core/runtime_proxy.py` (the browser never calls the Pi directly).

## 1. Install on Raspberry Pi 4 OS (ARM64)

```bash
sudo apt update && sudo apt install -y python3-venv python3-numpy python3-psutil python3-sklearn
python3 -m venv --system-site-packages .venv
.venv/bin/pip install fastapi uvicorn pytest
# Optional for real INA219 I2C power measurement:
# .venv/bin/pip install smbus2
```

## 2. Generate Pi-Specific Benchmarks (`candidate_manifest_pi4.json`)

```bash
# Run ON the physical Raspberry Pi 4 (never copy Windows timings as Pi results):
.venv/bin/python scripts/benchmark_pi4.py --warmup 8 --trials 50
```

This creates `artifacts/candidate_manifest_pi4.json` containing host profile, architecture, git commit, verified artifact SHA-256 hashes, `batch=1` & `batch=32` p50/p95 latency, memory, temperature before/after, CPU governor, `vcgencmd` throttling flags, and `energy_source` (`measured` only when INA219/RAPL responds, otherwise `estimated`).

## 3. Run the Pi Service Securely (Bind, Port, Token, Firewall)

Set a shared secret token so control endpoints (`POST /api/*`) are protected when exposed on the LAN:

```bash
export SAGE_EDGE_TOKEN="replace-with-a-strong-random-token"
.venv/bin/python run_sage_edge.py --lan --port 8086 --no-browser
```

Restrict port `8086` to your Windows workstation IP using `ufw`:

```bash
sudo ufw allow from <WINDOWS_LAN_IP> to any port 8086 proto tcp
sudo ufw enable
```

## 4. Connect from Windows Browser (via Local Backend Proxy)

1. Start SAGE-EDGE locally on Windows (`http://127.0.0.1:8086`).
2. In the **Active Runtime** selector bar (top of Mission Control / Settings):
   - Switch mode to **Raspberry Pi**.
   - Enter `http://<PI_LAN_IP>:8086`.
   - Enter the same `SAGE_EDGE_TOKEN` (optional if running on an isolated bench network).
   - Click **Test & Connect**.
3. If the Pi is unreachable, timed out, or returns malformed/stale data, the dashboard shows **`Disconnected`** / **`STALE`** and **never** falls back to local Windows metrics.

## 5. Physical Pi 4 Validation Checklist (Status: NOT RUN)
- [ ] Run `scripts/benchmark_pi4.py` on physical Pi 4 Model B 4 GB ARM64
- [ ] Verify `/proc/device-tree/model` reports confirmed Pi model name
- [ ] Verify 4 logical ARM64 cores, real RAM (~3.7–3.9 GB usable), and `/sys/class/thermal/thermal_zone0/temp` millidegree reading
- [ ] Verify `vcgencmd get_throttled` returns `0x0` (no under-voltage/thermal throttling)
- [ ] Verify Windows backend proxy connects, displays live Pi telemetry, and cleanly shows `Disconnected` when Ethernet/Wi-Fi is pulled
- [ ] Verify `candidate_manifest_pi4.json` loads on Pi while `candidate_manifest.json` stays untouched for Windows
