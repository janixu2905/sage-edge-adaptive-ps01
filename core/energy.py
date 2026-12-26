"""Energy measurement and documented analytical estimation for PC and Raspberry Pi 4.

Sensor probe order (reports ``measured`` ONLY when real hardware responds):
1. Linux Intel RAPL powercap sysfs (``/sys/class/powercap/intel-rapl*/energy_uj``)
2. Raspberry Pi INA219 I2C power sensor (optional ``smbus2``, bus 1, addr ``0x40``)
3. Linux battery/power-supply sysfs (``power_now`` or ``voltage_now * current_now``)
4. Fallback analytical estimate (``energy_source = "estimated"``) with explicit
   documented power baselines, formula, assumptions, and uncertainty range.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any

from core.telemetry import detect_host_profile

# Documented analytical power baselines (Watts) used ONLY when no hardware sensor exists.
PI4_ACTIVE_WATTS_BASELINE = 4.5       # Typical Pi 4 Model B (4 GB) active CPU load (range 3.4-6.0 W)
WORKSTATION_ACTIVE_WATTS_BASELINE = 15.0  # Typical mobile/desktop x86 CPU package active load (range 10-28 W)


def _read_int_file(path: Path) -> int | None:
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def _probe_rapl_uj() -> tuple[int | None, str | None]:
    """Read Intel RAPL package energy counter in microjoules if exposed by Linux."""
    base = Path("/sys/class/powercap")
    if not base.exists():
        return None, None
    for entry in sorted(base.glob("intel-rapl:*")):
        energy_file = entry / "energy_uj"
        if energy_file.exists():
            val = _read_int_file(energy_file)
            if val is not None:
                return val, str(energy_file)
    return None, None


def _probe_ina219_mw(bus_num: int = 1, address: int = 0x40) -> float | None:
    """Read INA219 bus voltage * shunt current in milliwatts when attached on Pi I2C."""
    if not Path(f"/dev/i2c-{bus_num}").exists():
        return None
    try:
        import smbus2  # type: ignore[import-not-found]
    except ImportError:
        return None
    try:
        with smbus2.SMBus(bus_num) as bus:
            # Register 0x02: Bus Voltage (LSB=4 mV, shifted right 3 bits)
            raw_v = bus.read_word_data(address, 0x02)
            raw_v = ((raw_v & 0xFF) << 8) | ((raw_v >> 8) & 0xFF)
            bus_v = (raw_v >> 3) * 0.004
            # Register 0x01: Shunt Voltage (signed 16-bit, LSB=10 uV; assuming 0.1 ohm shunt)
            raw_s = bus.read_word_data(address, 0x01)
            raw_s = ((raw_s & 0xFF) << 8) | ((raw_s >> 8) & 0xFF)
            if raw_s >= 0x8000:
                raw_s -= 0x10000
            shunt_v = raw_s * 1e-5
            current_a = shunt_v / 0.1
            power_mw = abs(bus_v * current_a) * 1000.0
            if 0.0 <= power_mw <= 100000.0:
                return round(power_mw, 3)
    except Exception:
        return None
    return None


def _probe_power_supply_mw() -> tuple[float | None, str | None]:
    """Read Linux battery/AC power_supply sysfs instantaneous power in mW."""
    base = Path("/sys/class/power_supply")
    if not base.exists():
        return None, None
    for dev in sorted(base.iterdir()):
        p_now = dev / "power_now"
        if p_now.exists():
            val = _read_int_file(p_now)
            if val is not None and val > 0:
                return round(val / 1000.0, 3), str(p_now)
        v_now = dev / "voltage_now"
        c_now = dev / "current_now"
        if v_now.exists() and c_now.exists():
            vv = _read_int_file(v_now)
            cc = _read_int_file(c_now)
            if vv is not None and cc is not None and vv > 0 and cc > 0:
                return round((vv * cc) / 1e9, 3), str(dev)
    return None, None


def estimate_active_power_watts(
    host_profile: dict[str, Any] | None = None,
    cpu_percent: float | None = None,
) -> float:
    """Return documented analytical active power estimate in Watts.

    When ``cpu_percent`` is supplied, scales linearly between 40% (idle baseline)
    and 100% (active ceiling) of the platform baseline to reflect dynamic load.
    """
    profile = host_profile or detect_host_profile()
    base = (
        PI4_ACTIVE_WATTS_BASELINE
        if profile.get("is_raspberry_pi")
        else WORKSTATION_ACTIVE_WATTS_BASELINE
    )
    if cpu_percent is None:
        return base
    util = max(0.0, min(1.0, float(cpu_percent) / 100.0))
    return round(base * (0.40 + 0.60 * util), 3)


def probe_energy_sensor(host_profile: dict[str, Any] | None = None) -> dict[str, Any]:
    """Detect whether a real hardware power sensor is readable on this host."""
    profile = host_profile or detect_host_profile()

    rapl_uj, rapl_path = _probe_rapl_uj()
    if rapl_uj is not None:
        return {
            "energy_source": "measured",
            "sensor_name": "intel_rapl",
            "sensor_path": rapl_path,
            "instant_power_watts": None,
            "formula": "delta_energy_uj / 1000.0 / num_inferences",
            "assumptions": "Linux Intel RAPL package energy counter (hardware measured).",
            "uncertainty_note": "Includes CPU package; excludes external peripherals/RAM.",
            "active_power_watts_baseline": estimate_active_power_watts(profile),
        }

    ina_mw = _probe_ina219_mw()
    if ina_mw is not None:
        return {
            "energy_source": "measured",
            "sensor_name": "ina219_i2c",
            "sensor_path": "/dev/i2c-1@0x40",
            "instant_power_watts": round(ina_mw / 1000.0, 4),
            "formula": "mean_ina219_power_w * elapsed_ms",
            "assumptions": "INA219 I2C shunt monitor (0.1 ohm shunt) on Raspberry Pi 4 supply rail.",
            "uncertainty_note": "Whole-board supply rail power including idle OS overhead.",
            "active_power_watts_baseline": round(ina_mw / 1000.0, 4),
        }

    ps_mw, ps_path = _probe_power_supply_mw()
    if ps_mw is not None:
        return {
            "energy_source": "measured",
            "sensor_name": "linux_power_supply",
            "sensor_path": ps_path,
            "instant_power_watts": round(ps_mw / 1000.0, 4),
            "formula": "power_supply_w * elapsed_ms",
            "assumptions": "Linux sysfs battery/power-supply instantaneous wattage reading.",
            "uncertainty_note": "System-level power including display/network/charging losses.",
            "active_power_watts_baseline": round(ps_mw / 1000.0, 4),
        }

    is_pi = bool(profile.get("is_raspberry_pi"))
    watts = estimate_active_power_watts(profile)
    return {
        "energy_source": "estimated",
        "sensor_name": "analytical_model",
        "sensor_path": None,
        "instant_power_watts": None,
        "formula": "energy_per_inference_mj = active_power_watts * latency_ms",
        "assumptions": (
            f"Raspberry Pi 4 Model B baseline active power ({watts:.1f} W, typical range 3.4-6.0 W). "
            "No INA219 or powercap sensor detected."
            if is_pi
            else f"x86 workstation CPU package active power estimate ({watts:.1f} W, typical range 10-28 W). "
            "No RAPL/INA219 sensor detected on host OS."
        ),
        "uncertainty_note": "Relative ranking across candidates reflects measured latency differences; absolute mJ is an estimate (~±40%).",
        "active_power_watts_baseline": watts,
    }


@dataclass
class EnergyReading:
    energy_mj: float
    power_watts: float
    energy_source: str  # "measured" | "estimated"
    sensor_name: str
    assumptions: str


class EnergyMeter:
    """Brackets a workload or benchmark loop to return measured or honestly estimated energy."""

    def __init__(self, host_profile: dict[str, Any] | None = None) -> None:
        self.host_profile = host_profile or detect_host_profile()
        self.sensor = probe_energy_sensor(self.host_profile)
        self._start_mono: float = 0.0
        self._start_rapl_uj: int | None = None
        self._start_power_w: float | None = None

    def start(self) -> None:
        self._start_mono = time.perf_counter()
        if self.sensor["sensor_name"] == "intel_rapl":
            self._start_rapl_uj, _ = _probe_rapl_uj()
        elif self.sensor["sensor_name"] == "ina219_i2c":
            p_mw = _probe_ina219_mw()
            self._start_power_w = (p_mw / 1000.0) if p_mw is not None else None
        elif self.sensor["sensor_name"] == "linux_power_supply":
            p_mw, _ = _probe_power_supply_mw()
            self._start_power_w = (p_mw / 1000.0) if p_mw is not None else None

    def stop(
        self,
        num_inferences: int = 1,
        override_latency_ms: float | None = None,
        active_watts: float | None = None,
    ) -> EnergyReading:
        elapsed_ms = (
            float(override_latency_ms)
            if override_latency_ms is not None
            else (time.perf_counter() - self._start_mono) * 1000.0
        )
        n = max(1, int(num_inferences))

        if self.sensor["sensor_name"] == "intel_rapl" and self._start_rapl_uj is not None:
            end_uj, _ = _probe_rapl_uj()
            if end_uj is not None and end_uj >= self._start_rapl_uj:
                delta_mj = (end_uj - self._start_rapl_uj) / 1000.0
                avg_w = (delta_mj / max(elapsed_ms, 1e-6))
                return EnergyReading(
                    energy_mj=round(delta_mj / n, 4),
                    power_watts=round(avg_w, 3),
                    energy_source="measured",
                    sensor_name="intel_rapl",
                    assumptions=self.sensor["assumptions"],
                )

        if self.sensor["sensor_name"] == "ina219_i2c" and self._start_power_w is not None:
            end_mw = _probe_ina219_mw()
            avg_w = (self._start_power_w + (end_mw / 1000.0)) / 2.0 if end_mw is not None else self._start_power_w
            return EnergyReading(
                energy_mj=round((avg_w * elapsed_ms) / n, 4),
                power_watts=round(avg_w, 3),
                energy_source="measured",
                sensor_name="ina219_i2c",
                assumptions=self.sensor["assumptions"],
            )

        if self.sensor["sensor_name"] == "linux_power_supply" and self._start_power_w is not None:
            end_mw, _ = _probe_power_supply_mw()
            avg_w = (self._start_power_w + (end_mw / 1000.0)) / 2.0 if end_mw is not None else self._start_power_w
            return EnergyReading(
                energy_mj=round((avg_w * elapsed_ms) / n, 4),
                power_watts=round(avg_w, 3),
                energy_source="measured",
                sensor_name="linux_power_supply",
                assumptions=self.sensor["assumptions"],
            )

        watts = active_watts if active_watts is not None else estimate_active_power_watts(self.host_profile)
        return EnergyReading(
            energy_mj=round((watts * elapsed_ms) / n, 4),
            power_watts=round(watts, 3),
            energy_source="estimated",
            sensor_name="analytical_model",
            assumptions=self.sensor["assumptions"],
        )
