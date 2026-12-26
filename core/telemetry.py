"""Real-time host runtime telemetry collector for PC and Raspberry Pi 4."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import os
from pathlib import Path
import platform
import shutil
import subprocess
import threading
import time
from typing import Any

import psutil


from core.host_info import detect_host_info


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def detect_host_profile() -> dict[str, Any]:
    """Delegate host identification to the authoritative core.host_info module."""
    return detect_host_info(include_live_stats=True)


def _read_cpu_temperature_c() -> tuple[float | str, str]:
    """Read CPU/SoC temperature when exposed by OS, otherwise return 'unavailable'."""
    if hasattr(psutil, "sensors_temperatures"):
        try:
            temps = psutil.sensors_temperatures()
            if temps:
                for key in ("cpu_thermal", "coretemp", "k10temp", "acpitz"):
                    if key in temps and temps[key]:
                        return round(float(temps[key][0].current), 1), "measured"
                for entries in temps.values():
                    if entries:
                        return round(float(entries[0].current), 1), "measured"
        except Exception:
            pass

    thermal_sysfs = Path("/sys/class/thermal/thermal_zone0/temp")
    if thermal_sysfs.exists():
        try:
            raw = thermal_sysfs.read_text(encoding="utf-8").strip()
            return round(float(raw) / 1000.0, 1), "measured"
        except Exception:
            pass

    return "unavailable", "unavailable"


_PI_THROTTLE_BITS = {
    0: "under-voltage detected",
    1: "arm frequency capped",
    2: "currently throttled",
    3: "soft temp limit active",
    16: "under-voltage occurred",
    17: "arm freq cap occurred",
    18: "throttling occurred",
    19: "soft temp limit occurred",
}


def read_pi_throttled_flags() -> tuple[str, list[str], str]:
    """Read Raspberry Pi throttling flags via vcgencmd when available."""
    if not shutil.which("vcgencmd"):
        return "unavailable", [], "unavailable"
    try:
        proc = subprocess.run(
            ["vcgencmd", "get_throttled"],
            capture_output=True,
            text=True,
            timeout=1.0,
            check=False,
        )
        out = (proc.stdout or "").strip()
        if proc.returncode != 0 or "=" not in out:
            return "unavailable", [], "unavailable"
        hex_str = out.split("=", 1)[1].strip()
        val = int(hex_str, 16)
        flags = [label for bit, label in _PI_THROTTLE_BITS.items() if val & (1 << bit)]
        return hex_str, flags, "measured"
    except Exception:
        return "unavailable", [], "unavailable"


def read_load_avg() -> tuple[list[float] | str, str]:
    """Return 1/5/15m OS load average on POSIX systems (Pi 4 / Linux)."""
    if hasattr(os, "getloadavg"):
        try:
            l1, l5, l15 = os.getloadavg()
            return [round(l1, 2), round(l5, 2), round(l15, 2)], "measured"
        except OSError:
            pass
    return "unavailable", "unavailable"


def read_cpu_governor() -> tuple[str, str]:
    """Read Linux cpufreq scaling_governor when exposed (critical for Pi 4 latency repeatability)."""
    gov_path = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    if gov_path.exists():
        try:
            val = gov_path.read_text(encoding="utf-8").strip()
            if val:
                return val, "measured"
        except OSError:
            pass
    return "unavailable", "unavailable"


@dataclass
class TelemetrySample:
    """Single timestamped telemetry reading with explicit provenance."""

    timestamp: str
    device_id: str
    cpu_percent: float
    per_core_percent: list[float]
    cpu_freq_mhz: float | str
    ram_used_mb: float
    ram_available_mb: float
    ram_total_mb: float
    ram_percent: float
    swap_used_mb: float | str
    swap_total_mb: float | str
    swap_percent: float | str
    disk_read_mb_s: float
    disk_write_mb_s: float
    net_sent_kb_s: float
    net_recv_kb_s: float
    cpu_temp_c: float | str
    cpu_temp_provenance: str
    process_rss_mb: float
    thread_count: int
    uptime_s: float
    active_candidate_id: str | None
    active_inference_ms: float | None
    request_queue_length: int
    request_arrival_rate: float
    deadline_misses: int
    throughput_samples_s: float | None
    recent_errors: list[str]
    provenance: dict[str, str]
    runtime_id: str = "local"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TelemetryCollector:
    """Thread-safe host telemetry collector with a 60-sample rolling ring buffer."""

    def __init__(self, refresh_ms: int = 1000, buffer_size: int = 60) -> None:
        self.refresh_ms = max(250, int(refresh_ms))
        self._buffer: deque[TelemetrySample] = deque(maxlen=buffer_size)
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._process = psutil.Process(os.getpid())
        self._host_profile = detect_host_profile()

        # Prime per-CPU counter once so overall % and per-core % share the exact same interval.
        psutil.cpu_percent(interval=None, percpu=True)

        self._last_io_ts = time.monotonic()
        try:
            self._last_disk = psutil.disk_io_counters()
        except Exception:
            self._last_disk = None
        try:
            self._last_net = psutil.net_io_counters()
        except Exception:
            self._last_net = None

        self._active_candidate_id: str | None = None
        self._active_inference_ms: float | None = None
        self._request_queue_length: int = 0
        self._request_arrival_rate: float = 0.0
        self._deadline_misses: int = 0
        self._throughput_samples_s: float | None = None
        self._recent_errors: deque[str] = deque(maxlen=15)

    @property
    def host_profile(self) -> dict[str, Any]:
        return dict(self._host_profile)

    def update_inference_metrics(
        self,
        inference_ms: float | None = None,
        queue_length: int | None = None,
        throughput_samples_s: float | None = None,
        active_candidate_id: str | None = None,
        deadline_misses_delta: int = 0,
        request_arrival_rate: float | None = None,
        error_msg: str | None = None,
    ) -> None:
        """Update live inference metrics reported alongside host OS telemetry."""
        with self._lock:
            if active_candidate_id is not None:
                self._active_candidate_id = active_candidate_id
            if inference_ms is not None:
                self._active_inference_ms = round(float(inference_ms), 4)
            if queue_length is not None:
                self._request_queue_length = max(0, int(queue_length))
            if request_arrival_rate is not None:
                self._request_arrival_rate = round(max(0.0, float(request_arrival_rate)), 2)
            if deadline_misses_delta > 0:
                self._deadline_misses += int(deadline_misses_delta)
            if throughput_samples_s is not None:
                self._throughput_samples_s = round(float(throughput_samples_s), 2)
            if error_msg:
                self._recent_errors.append(error_msg)

    def collect_once(self) -> TelemetrySample:
        """Collect one immediate host telemetry sample and append to ring buffer."""
        now_mono = time.monotonic()
        dt = max(now_mono - self._last_io_ts, 1e-3)

        # Single consistent sampling interval: derive overall CPU % directly from per-core %
        per_core = [float(v) for v in psutil.cpu_percent(interval=None, percpu=True)]
        cpu_total = (sum(per_core) / len(per_core)) if per_core else float(psutil.cpu_percent(interval=None))
        try:
            freq = psutil.cpu_freq()
            cpu_freq_mhz: float | str = (
                round(float(freq.current), 1) if freq and freq.current else "unavailable"
            )
        except Exception:
            cpu_freq_mhz = "unavailable"

        vm = psutil.virtual_memory()
        try:
            sm = psutil.swap_memory()
            swap_used_mb: float | str = round(sm.used / (1024 * 1024), 1)
            swap_total_mb: float | str = round(sm.total / (1024 * 1024), 1)
            swap_percent: float | str = round(float(sm.percent), 1)
            swap_prov = "measured"
        except Exception:
            swap_used_mb = "unavailable"
            swap_total_mb = "unavailable"
            swap_percent = "unavailable"
            swap_prov = "unavailable"

        try:
            disk_now = psutil.disk_io_counters()
        except Exception:
            disk_now = None
        try:
            net_now = psutil.net_io_counters()
        except Exception:
            net_now = None

        disk_read_mb_s = 0.0
        disk_write_mb_s = 0.0
        if disk_now and self._last_disk:
            disk_read_mb_s = max(
                0.0, (disk_now.read_bytes - self._last_disk.read_bytes) / (1024 * 1024 * dt)
            )
            disk_write_mb_s = max(
                0.0, (disk_now.write_bytes - self._last_disk.write_bytes) / (1024 * 1024 * dt)
            )

        net_sent_kb_s = 0.0
        net_recv_kb_s = 0.0
        if net_now and self._last_net:
            net_sent_kb_s = max(
                0.0, (net_now.bytes_sent - self._last_net.bytes_sent) / (1024 * dt)
            )
            net_recv_kb_s = max(
                0.0, (net_now.bytes_recv - self._last_net.bytes_recv) / (1024 * dt)
            )

        self._last_io_ts = now_mono
        self._last_disk = disk_now
        self._last_net = net_now

        cpu_temp, temp_prov = _read_cpu_temperature_c()
        mem_info = self._process.memory_info()
        thread_count = int(self._process.num_threads())
        uptime_s = max(0.0, time.time() - psutil.boot_time())

        with self._lock:
            active_cid = self._active_candidate_id
            inf_ms = self._active_inference_ms
            q_len = self._request_queue_length
            arr_rate = self._request_arrival_rate
            d_misses = self._deadline_misses
            tput = self._throughput_samples_s
            errs = list(self._recent_errors)

        provenance = {
            "cpu_percent": "measured",
            "per_core_percent": "measured",
            "cpu_freq_mhz": "measured" if cpu_freq_mhz != "unavailable" else "unavailable",
            "ram": "measured",
            "swap": swap_prov,
            "disk_io": "measured" if disk_now else "unavailable",
            "network_io": "measured" if net_now else "unavailable",
            "cpu_temp_c": temp_prov,
            "process_rss_mb": "measured",
            "thread_count": "measured",
            "active_inference_ms": "measured" if inf_ms is not None else "unavailable",
            "throughput_samples_s": "measured" if tput is not None else "unavailable",
        }

        sample = TelemetrySample(
            timestamp=_utc_now_iso(),
            device_id=self._host_profile["target_label"],
            cpu_percent=round(cpu_total, 1),
            per_core_percent=[round(v, 1) for v in per_core],
            cpu_freq_mhz=cpu_freq_mhz,
            ram_used_mb=round(vm.used / (1024 * 1024), 1),
            ram_available_mb=round(vm.available / (1024 * 1024), 1),
            ram_total_mb=round(vm.total / (1024 * 1024), 1),
            ram_percent=round(float(vm.percent), 1),
            swap_used_mb=swap_used_mb,
            swap_total_mb=swap_total_mb,
            swap_percent=swap_percent,
            disk_read_mb_s=round(disk_read_mb_s, 3),
            disk_write_mb_s=round(disk_write_mb_s, 3),
            net_sent_kb_s=round(net_sent_kb_s, 2),
            net_recv_kb_s=round(net_recv_kb_s, 2),
            cpu_temp_c=cpu_temp,
            cpu_temp_provenance=temp_prov,
            process_rss_mb=round(mem_info.rss / (1024 * 1024), 2),
            thread_count=thread_count,
            uptime_s=round(uptime_s, 1),
            active_candidate_id=active_cid,
            active_inference_ms=inf_ms,
            request_queue_length=q_len,
            request_arrival_rate=arr_rate,
            deadline_misses=d_misses,
            throughput_samples_s=tput,
            recent_errors=errs,
            provenance=provenance,
            runtime_id=str(self._host_profile.get("runtime_id", "local")),
        )
        with self._lock:
            self._buffer.append(sample)
        return sample

    def start(self) -> None:
        """Start background telemetry sampling thread."""
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self.collect_once()

        def _loop() -> None:
            interval_s = self.refresh_ms / 1000.0
            while not self._stop_event.wait(interval_s):
                try:
                    self.collect_once()
                except Exception:
                    # Keep collector resilient; next tick will retry.
                    pass

        self._thread = threading.Thread(
            target=_loop, name="sage-edge-telemetry", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        """Stop background telemetry sampling thread."""
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def latest(self) -> dict[str, Any]:
        """Return latest sample or collect one immediately if empty."""
        with self._lock:
            if self._buffer:
                return self._buffer[-1].to_dict()
        return self.collect_once().to_dict()

    def history(self) -> list[dict[str, Any]]:
        """Return up to 60 rolling samples in chronological order."""
        with self._lock:
            return [s.to_dict() for s in self._buffer]

    @staticmethod
    def _format_uptime(uptime_s: float) -> str:
        total = int(max(0.0, uptime_s))
        days, rem = divmod(total, 86400)
        hours, rem = divmod(rem, 3600)
        mins, secs = divmod(rem, 60)
        if days > 0:
            return f"{days}d {hours}h {mins}m"
        return f"{hours}h {mins}m {secs}s"

    def cpu_snapshot(self, limit: int = 60) -> dict[str, Any]:
        """Dedicated CPU monitoring view with explicit per-field provenance and timestamped history."""
        latest = self.latest()
        hist = self.history()[-limit:]
        cpu_pct = float(latest["cpu_percent"])
        temp = latest["cpu_temp_c"]
        temp_prov = latest["cpu_temp_provenance"]
        load_avg, load_prov = read_load_avg()
        status = "PRESSURE" if cpu_pct >= 80.0 else ("ELEVATED" if cpu_pct >= 55.0 else "NOMINAL")
        if isinstance(temp, (int, float)) and temp >= 75.0:
            thermal_status = "THERMAL_PRESSURE"
        elif isinstance(temp, (int, float)) and temp >= 65.0:
            thermal_status = "WARM"
        elif isinstance(temp, (int, float)):
            thermal_status = "NOMINAL"
        else:
            thermal_status = "UNAVAILABLE"

        return {
            "component": "cpu",
            "status": status,
            "thermal_status": thermal_status,
            "overall_percent": cpu_pct,
            "per_core_percent": list(latest["per_core_percent"]),
            "physical_cores": int(self._host_profile["physical_cores"]),
            "logical_cores": int(self._host_profile["logical_cores"]),
            "cpu_freq_mhz": latest["cpu_freq_mhz"],
            "cpu_max_freq_mhz": self._host_profile.get("cpu_max_freq_mhz"),
            "cpu_temp_c": temp,
            "load_avg": load_avg,
            "history": [
                {
                    "timestamp": h["timestamp"],
                    "cpu_percent": h["cpu_percent"],
                    "cpu_temp_c": h["cpu_temp_c"],
                }
                for h in hist
            ],
            "provenance": {
                "overall_percent": "measured",
                "per_core_percent": "measured",
                "core_counts": "measured",
                "cpu_freq_mhz": "measured" if latest["cpu_freq_mhz"] != "unavailable" else "unavailable",
                "cpu_temp_c": temp_prov,
                "load_avg": load_prov,
            },
            "units": {
                "overall_percent": "%",
                "per_core_percent": "%",
                "cpu_freq_mhz": "MHz",
                "cpu_temp_c": "°C",
            },
        }

    def ram_snapshot(
        self,
        active_candidate: dict[str, Any] | None = None,
        limit: int = 60,
    ) -> dict[str, Any]:
        """Dedicated RAM monitoring view separating OS RAM, process RSS, model tensor & runtime memory."""
        latest = self.latest()
        hist = self.history()[-limit:]
        ram_pct = float(latest["ram_percent"])
        status = "PRESSURE" if ram_pct >= 85.0 else ("ELEVATED" if ram_pct >= 72.0 else "HEALTHY")

        tensor_kb = float(active_candidate["tensor_memory_kb"]) if active_candidate else None
        runtime_peak_mb = float(active_candidate["peak_memory_mb"]) if active_candidate else None
        artifact_kb = float(active_candidate["artifact_size_kb"]) if active_candidate else None
        # Switching overhead peak ≈ resident model + candidate being loaded before unload
        switch_headroom_mb = (
            round(runtime_peak_mb + (tensor_kb / 1024.0), 4)
            if (runtime_peak_mb is not None and tensor_kb is not None)
            else None
        )

        return {
            "component": "ram",
            "status": status,
            "total_mb": float(latest["ram_total_mb"]),
            "used_mb": float(latest["ram_used_mb"]),
            "available_mb": float(latest["ram_available_mb"]),
            "utilization_percent": ram_pct,
            "swap_used_mb": latest["swap_used_mb"],
            "swap_total_mb": latest["swap_total_mb"],
            "swap_percent": latest["swap_percent"],
            "process_rss_mb": float(latest["process_rss_mb"]),
            "active_candidate_id": active_candidate["candidate_id"] if active_candidate else None,
            "model_tensor_kb": tensor_kb,
            "model_artifact_kb": artifact_kb,
            "model_runtime_peak_mb": runtime_peak_mb,
            "estimated_switch_headroom_mb": switch_headroom_mb,
            "history": [
                {
                    "timestamp": h["timestamp"],
                    "ram_percent": h["ram_percent"],
                    "ram_used_mb": h["ram_used_mb"],
                    "ram_available_mb": h["ram_available_mb"],
                    "process_rss_mb": h["process_rss_mb"],
                }
                for h in hist
            ],
            "provenance": {
                "os_ram": "measured",
                "swap": latest["provenance"].get("swap", "unavailable"),
                "process_rss_mb": "measured",
                "model_tensor_kb": "measured" if tensor_kb is not None else "unavailable",
                "model_runtime_peak_mb": "measured" if runtime_peak_mb is not None else "unavailable",
                "estimated_switch_headroom_mb": "estimated" if switch_headroom_mb is not None else "unavailable",
            },
            "units": {
                "total_mb": "MB",
                "used_mb": "MB",
                "available_mb": "MB",
                "utilization_percent": "%",
                "process_rss_mb": "MB",
                "model_tensor_kb": "KB",
                "model_runtime_peak_mb": "MB",
            },
        }

    def system_overview(
        self,
        active_candidate: dict[str, Any] | None = None,
        policy_id: str = "balanced",
        profile_id: str = "normal",
    ) -> dict[str, Any]:
        """System-level summary combining distinct CPU, RAM, thermal, workload & energy statuses without double-counting."""
        from core.energy import probe_energy_sensor

        latest = self.latest()
        cpu = self.cpu_snapshot(limit=1)
        ram = self.ram_snapshot(active_candidate=active_candidate, limit=1)
        energy = probe_energy_sensor(self._host_profile)
        throttled_hex, throttled_flags, throttled_prov = read_pi_throttled_flags()

        # Non-double-counting summary: each independent signal contributes one status flag
        pressure_signals: list[str] = []
        if cpu["status"] == "PRESSURE":
            pressure_signals.append("cpu_pressure")
        if ram["status"] == "PRESSURE":
            pressure_signals.append("ram_pressure")
        if cpu["thermal_status"] == "THERMAL_PRESSURE":
            pressure_signals.append("thermal_pressure")
        if int(latest["request_queue_length"]) >= 6:
            pressure_signals.append("queue_surge")
        if throttled_flags:
            pressure_signals.append("pi_throttling")

        if len(pressure_signals) >= 2:
            overall_status = "CRITICAL_MULTI_PRESSURE"
        elif len(pressure_signals) == 1:
            overall_status = "CONSTRAINED"
        elif cpu["status"] == "ELEVATED" or ram["status"] == "ELEVATED":
            overall_status = "ELEVATED"
        else:
            overall_status = "NOMINAL"

        arch = str(self._host_profile["architecture"])
        device_model = self._host_profile.get("device_model")
        os_display = str(self._host_profile.get("os_name") or self._host_profile["os"])
        clean_device_name = str(device_model) if device_model else os_display

        return {
            "component": "system",
            "runtime_id": self._host_profile.get("runtime_id", "local"),
            "host_class": self._host_profile.get("host_class", "pc"),
            "overall_status": overall_status,
            "active_pressure_signals": pressure_signals,
            "device_name": clean_device_name,
            "device_model": device_model,
            "target_label": self._host_profile.get("target_label", clean_device_name),
            "architecture": arch,
            "os": str(self._host_profile.get("os_pretty") or os_display),
            "is_raspberry_pi": bool(self._host_profile["is_raspberry_pi"]),
            "python_version": self._host_profile["python_version"],
            "uptime_s": float(latest["uptime_s"]),
            "uptime_human": self._format_uptime(float(latest["uptime_s"])),
            "cpu_summary": {
                "status": cpu["status"],
                "percent": cpu["overall_percent"],
                "provenance": "measured",
            },
            "ram_summary": {
                "status": ram["status"],
                "percent": ram["utilization_percent"],
                "available_mb": ram["available_mb"],
                "provenance": "measured",
            },
            "thermal_summary": {
                "status": cpu["thermal_status"],
                "temp_c": cpu["cpu_temp_c"],
                "provenance": latest["cpu_temp_provenance"],
                "throttled_hex": throttled_hex,
                "throttled_flags": throttled_flags,
                "throttled_provenance": throttled_prov,
            },
            "active_model": {
                "candidate_id": active_candidate["candidate_id"] if active_candidate else latest["active_candidate_id"],
                "precision": active_candidate["precision"] if active_candidate else None,
                "tensor_memory_kb": active_candidate["tensor_memory_kb"] if active_candidate else None,
                "policy_id": policy_id,
                "profile_id": profile_id,
            },
            "inference_status": {
                "live_latency_ms": latest["active_inference_ms"],
                "throughput_samples_s": latest["throughput_samples_s"],
                "provenance": "measured" if latest["active_inference_ms"] is not None else "unavailable",
            },
            "workload_status": {
                "queue_length": int(latest["request_queue_length"]),
                "arrival_rate_tasks_s": float(latest["request_arrival_rate"]),
                "deadline_misses": int(latest["deadline_misses"]),
                "provenance": "measured",
            },
            "energy_status": {
                "source": energy["energy_source"],
                "sensor_name": energy["sensor_name"],
                "active_power_watts_baseline": energy["active_power_watts_baseline"],
                "formula": energy["formula"],
                "assumptions": energy["assumptions"],
            },
            "timestamp": latest["timestamp"],
        }

    def hardware_twin_snapshot(self) -> dict[str, Any]:
        """Return comprehensive Digital Twin snapshot for PC or Raspberry Pi 4."""
        latest = self.latest()
        load_avg, load_prov = read_load_avg()
        throttled_hex, throttled_flags, throttled_prov = read_pi_throttled_flags()

        try:
            disk_root = Path(self._host_profile.get("root_path", os.path.abspath(os.sep)))
            du = psutil.disk_usage(str(disk_root))
            disk_usage = {
                "total_gb": round(du.total / (1024**3), 2),
                "used_gb": round(du.used / (1024**3), 2),
                "free_gb": round(du.free / (1024**3), 2),
                "percent": round(float(du.percent), 1),
                "provenance": "measured",
            }
        except Exception:
            disk_usage = {
                "total_gb": "unavailable",
                "used_gb": "unavailable",
                "free_gb": "unavailable",
                "percent": "unavailable",
                "provenance": "unavailable",
            }

        interfaces: list[dict[str, Any]] = []
        try:
            nic_map = psutil.net_io_counters(pernic=True)
            for name, stats in sorted(
                nic_map.items(),
                key=lambda kv: kv[1].bytes_sent + kv[1].bytes_recv,
                reverse=True,
            )[:6]:
                interfaces.append(
                    {
                        "name": name,
                        "sent_mb": round(stats.bytes_sent / (1024**2), 2),
                        "recv_mb": round(stats.bytes_recv / (1024**2), 2),
                        "packets_sent": int(stats.packets_sent),
                        "packets_recv": int(stats.packets_recv),
                    }
                )
        except Exception:
            interfaces = []

        from core.energy import probe_energy_sensor

        is_pi = bool(self._host_profile.get("is_raspberry_pi"))
        energy_probe = probe_energy_sensor(self._host_profile)
        return {
            "host_profile": self.host_profile,
            "kernel_version": platform.release(),
            "latest": latest,
            "load_avg": load_avg,
            "load_avg_provenance": load_prov,
            "throttled_hex": throttled_hex,
            "throttled_flags": throttled_flags,
            "throttled_provenance": throttled_prov,
            "disk_usage": disk_usage,
            "interfaces": interfaces,
            "energy_model": {
                "active_watts": energy_probe["active_power_watts_baseline"],
                "source": energy_probe["energy_source"],
                "sensor_name": energy_probe["sensor_name"],
                "formula": energy_probe["formula"],
                "uncertainty_note": energy_probe["uncertainty_note"],
                "description": energy_probe["assumptions"],
            },
            "hardware_notes": {
                "thermal_source": "/sys/class/thermal/thermal_zone0/temp" if is_pi else "psutil.sensors_temperatures()",
                "fp16_warning": bool(self._host_profile.get("fp16_native_alu_warning")),
                "platform_mode": "raspberry_pi_4" if is_pi else ("arm64_linux" if self._host_profile.get("is_arm64") else "workstation"),
            },
        }

    def list_processes(self, limit: int = 30) -> list[dict[str, Any]]:
        """Return safe read-only host process table via psutil (sub-100ms on Windows & Pi 4)."""
        my_pid = os.getpid()
        max_out = max(5, min(limit, 80))
        candidates: list[tuple[int, psutil.Process, str, str]] = []
        for proc in psutil.process_iter(["pid", "name"]):
            try:
                info = proc.info
                pid = int(info["pid"])
                name = str(info.get("name") or "unknown")
                low_name = name.lower()
                if pid == my_pid or "sage" in low_name:
                    cat, rank = "sage_service", 0 if pid == my_pid else 1
                elif any(k in low_name for k in ("python", "uvicorn", "pytest", "node", "java", "chrome", "brave", "code", "firefox", "powershell", "cmd")):
                    cat, rank = "workload", 2
                else:
                    cat, rank = "system", 3
                candidates.append((rank, proc, name, cat))
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue

        # Sort by category priority so we only inspect full details on a bounded slice
        candidates.sort(key=lambda item: (item[0], item[2].lower()))
        slice_items = candidates[: min(len(candidates), max_out + 12)]

        rows: list[dict[str, Any]] = []
        for _, proc, name, cat in slice_items:
            try:
                with proc.oneshot():
                    pid = proc.pid
                    status = str(proc.status() or "unknown")
                    cpu_pct = round(float(proc.cpu_percent(interval=None) or 0.0), 1)
                    mem_info = proc.memory_info()
                    rss_mb = round(mem_info.rss / (1024 * 1024), 1) if mem_info else 0.0
                    num_threads = int(proc.num_threads() or 1)
                    ct = proc.create_time()
                    ct_iso = datetime.fromtimestamp(ct, tz=timezone.utc).isoformat() if ct else ""
                    cmd = name
                    if cat in {"sage_service", "workload"}:
                        try:
                            parts = proc.cmdline()
                            if parts:
                                cmd = " ".join(str(x) for x in parts)[:140]
                                low_cmd = cmd.lower()
                                if "sage" in low_cmd or "run_sage_edge" in low_cmd or "dashboard/server.py" in low_cmd or "dashboard\\server.py" in low_cmd:
                                    cat = "sage_service"
                        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                            pass
                rows.append(
                    {
                        "pid": pid,
                        "name": name,
                        "cmdline": cmd,
                        "status": status,
                        "cpu_percent": cpu_pct,
                        "rss_mb": rss_mb,
                        "num_threads": num_threads,
                        "started_at": ct_iso,
                        "category": cat,
                        "is_current": pid == my_pid,
                    }
                )
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue

        rows.sort(
            key=lambda r: (
                0 if r["is_current"] else (1 if r["category"] == "sage_service" else (2 if r["category"] == "workload" else 3)),
                -r["rss_mb"],
            )
        )
        return rows[:max_out]
