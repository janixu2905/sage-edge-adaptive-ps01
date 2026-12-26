"""Authoritative runtime host identification for Windows, Raspberry Pi OS, and generic Linux.

Covers:
- Windows 10 vs Windows 11 (platform.release() reports '10' on Win 11; detects via build >= 22000)
- Normalized architecture ('AMD64' for x86_64/amd64, 'ARM64' for aarch64/arm64)
- Single non-duplicated display label (e.g. 'Windows 11 (AMD64)', 'Linux (ARM64)')
- Confirmed Raspberry Pi model detection from device-tree (stripping trailing NUL) with
  /proc/cpuinfo 'Model' fallback — never invents a Pi model name if unconfirmed
- /etc/os-release parsing to distinguish Raspberry Pi OS from other Linux distributions
"""

from __future__ import annotations

import os
from pathlib import Path
import platform
import re
import socket
import time
from typing import Any, Iterable

import psutil

DEFAULT_DEVICE_TREE_PATHS: tuple[Path, ...] = (
    Path("/proc/device-tree/model"),
    Path("/sys/firmware/devicetree/base/model"),
)
DEFAULT_CPUINFO_PATH = Path("/proc/cpuinfo")
DEFAULT_OS_RELEASE_PATH = Path("/etc/os-release")


def normalize_architecture(machine: str | None) -> str:
    """Normalize CPU architecture tokens to consistent uppercase labels."""
    raw = (machine or "").strip().lower()
    if raw in {"amd64", "x86_64", "x64"}:
        return "AMD64"
    if raw in {"aarch64", "arm64", "armv8", "armv8l"}:
        return "ARM64"
    if raw.startswith("arm"):
        return raw.upper()
    return (machine or "UNKNOWN").strip().upper()


def parse_windows_build(version_str: str | None, release_str: str | None = None) -> int | None:
    """Extract numeric Windows build from platform.version() (e.g. '10.0.22631' -> 22631)."""
    for candidate in (version_str, release_str):
        if not candidate:
            continue
        m = re.search(r"(\d+)\.(\d+)\.(\d+)", str(candidate))
        if m:
            try:
                return int(m.group(3))
            except ValueError:
                continue
    return None


def parse_os_release(text: str | None) -> dict[str, str]:
    """Parse key=value pairs from /etc/os-release content."""
    result: dict[str, str] = {}
    if not text:
        return result
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        result[k.strip()] = v.strip().strip('"').strip("'")
    return result


def _read_text_safe(path: Path) -> str | None:
    try:
        if path.exists():
            return path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None
    return None


def detect_raspberry_pi_model(
    device_tree_paths: Iterable[Path] = DEFAULT_DEVICE_TREE_PATHS,
    cpuinfo_path: Path = DEFAULT_CPUINFO_PATH,
) -> tuple[str | None, str]:
    """Return (confirmed_model_or_None, source_label). Strips trailing NUL bytes."""
    for dt_path in device_tree_paths:
        raw = _read_text_safe(dt_path)
        if raw:
            cleaned = raw.replace("\x00", "").strip()
            if cleaned and "raspberry pi" in cleaned.lower():
                return cleaned, str(dt_path)

    cpuinfo = _read_text_safe(cpuinfo_path)
    if cpuinfo:
        for line in cpuinfo.splitlines():
            if line.lower().startswith("model") and ":" in line:
                val = line.split(":", 1)[1].replace("\x00", "").strip()
                if val and "raspberry pi" in val.lower():
                    return val, f"{cpuinfo_path}:Model"

    return None, "unconfirmed"


def build_target_label(
    device_model: str | None,
    os_name: str,
    architecture: str,
) -> str:
    """Build a single clean display label without ever duplicating the architecture."""
    base = device_model.strip() if device_model else os_name.strip()
    if not base:
        base = "Unknown Host"
    arch = normalize_architecture(architecture)
    if re.search(rf"\(\s*{re.escape(arch)}\s*\)", base, re.IGNORECASE):
        return base
    return f"{base} ({arch})"


def detect_host_info(
    *,
    system: str | None = None,
    release: str | None = None,
    version: str | None = None,
    machine: str | None = None,
    hostname: str | None = None,
    processor: str | None = None,
    device_tree_paths: Iterable[Path] = DEFAULT_DEVICE_TREE_PATHS,
    cpuinfo_path: Path = DEFAULT_CPUINFO_PATH,
    os_release_path: Path = DEFAULT_OS_RELEASE_PATH,
    os_release_text: str | None = None,
    include_live_stats: bool = True,
) -> dict[str, Any]:
    """Detect structured host information at runtime with injectable hooks for mocked tests."""
    sys_name = system if system is not None else platform.system()
    rel = release if release is not None else platform.release()
    ver = version if version is not None else platform.version()
    raw_machine = machine if machine is not None else platform.machine()
    arch = normalize_architecture(raw_machine)
    host = hostname if hostname is not None else (socket.gethostname() or "unknown-host")
    proc_str = processor if processor is not None else (platform.processor() or arch)

    is_windows = sys_name.lower() == "windows"
    is_linux = sys_name.lower() == "linux"
    windows_build: int | None = None
    is_raspberry_pi = False
    is_raspberry_pi_os = False
    device_model: str | None = None
    model_source = "unavailable"
    os_pretty = f"{sys_name} {rel}".strip()
    os_name = sys_name
    os_version = rel

    if is_windows:
        windows_build = parse_windows_build(ver, rel)
        if windows_build is not None and windows_build >= 22000:
            os_name = "Windows 11"
            os_version = f"11 (build {windows_build})"
            os_pretty = f"Windows 11 (build {windows_build})"
        elif rel == "10" or (windows_build is not None and 10240 <= windows_build < 22000):
            os_name = "Windows 10"
            os_version = f"10 (build {windows_build})" if windows_build else "10"
            os_pretty = f"Windows 10 (build {windows_build})" if windows_build else "Windows 10"
        else:
            os_name = f"Windows {rel}".strip()
            os_pretty = os_name
        model_source = "os_detected"
    elif is_linux:
        raw_os_rel = os_release_text if os_release_text is not None else _read_text_safe(os_release_path)
        parsed_os = parse_os_release(raw_os_rel)
        pretty = parsed_os.get("PRETTY_NAME") or ""
        id_val = parsed_os.get("ID", "").lower()
        name_val = parsed_os.get("NAME") or ""
        ver_id = parsed_os.get("VERSION_ID") or ""

        if "raspbian" in id_val or "raspberry pi" in pretty.lower() or "raspberry pi" in name_val.lower():
            is_raspberry_pi_os = True
            os_name = "Raspberry Pi OS"
            os_version = ver_id or rel
            os_pretty = pretty or f"Raspberry Pi OS {ver_id}".strip()
        elif name_val or pretty:
            os_name = name_val or "Linux"
            os_version = ver_id or rel
            os_pretty = pretty or f"{os_name} {os_version}".strip()
        else:
            os_name = "Linux"
            os_version = rel
            os_pretty = f"Linux {rel}".strip()

        device_model, model_source = detect_raspberry_pi_model(
            device_tree_paths=device_tree_paths,
            cpuinfo_path=cpuinfo_path,
        )
        is_raspberry_pi = device_model is not None

    is_arm64 = arch == "ARM64"
    host_class = "pi4" if is_raspberry_pi else "pc"
    target_label = build_target_label(device_model, os_name, arch)
    manifest_filename = "candidate_manifest_pi4.json" if is_raspberry_pi else "candidate_manifest.json"
    safe_host = re.sub(r"[^a-zA-Z0-9_-]+", "-", host).strip("-").lower() or "host"
    runtime_id = f"local:{safe_host}:{host_class}:{arch.lower()}"

    if include_live_stats:
        vm = psutil.virtual_memory()
        freq = psutil.cpu_freq()
        logical_cores = psutil.cpu_count(logical=True) or os.cpu_count() or 1
        physical_cores = psutil.cpu_count(logical=False) or os.cpu_count() or 1
        total_ram_mb = round(vm.total / (1024 * 1024), 2)
        available_ram_mb = round(vm.available / (1024 * 1024), 2)
        cpu_max_freq_mhz = round(freq.max, 1) if freq and freq.max else None
        uptime_s = round(max(0.0, time.time() - psutil.boot_time()), 1)
    else:
        logical_cores = None
        physical_cores = None
        total_ram_mb = None
        available_ram_mb = None
        cpu_max_freq_mhz = None
        uptime_s = None

    return {
        "runtime_id": runtime_id,
        "host_class": host_class,
        "manifest_filename": manifest_filename,
        "hostname": host,
        "os": sys_name,
        "os_name": os_name,
        "os_version": os_version,
        "os_release": rel,
        "os_pretty": os_pretty,
        "windows_build": windows_build,
        "architecture": arch,
        "machine": arch,
        "processor": proc_str,
        "device_model": device_model,
        "device_model_source": model_source,
        "python_version": platform.python_version(),
        "logical_cores": logical_cores,
        "physical_cores": physical_cores,
        "total_ram_mb": total_ram_mb,
        "available_ram_mb": available_ram_mb,
        "cpu_max_freq_mhz": cpu_max_freq_mhz,
        "uptime_s": uptime_s,
        "is_raspberry_pi": is_raspberry_pi,
        "is_raspberry_pi_os": is_raspberry_pi_os,
        "is_arm64": is_arm64,
        "fp16_native_alu_warning": is_raspberry_pi or is_arm64,
        "target_label": target_label,
        "provenance": "measured",
    }
