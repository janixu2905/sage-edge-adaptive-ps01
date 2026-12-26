"""Mocked unit & integration tests for host identification, runtime proxy & manifest separation.

ALL Raspberry Pi and remote network scenarios in this file are MOCKED.
No physical Raspberry Pi is required and no tracked files are modified.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import json
import shutil
import sys
import urllib.error

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.host_info import (
    build_target_label,
    detect_host_info,
    normalize_architecture,
)
from core.registry import CandidateRegistry
from core.runtime_proxy import RuntimeProxyManager, validate_pi_url


# --- 1. Host identification (mocked) ---

def test_windows_10_vs_11_build_detection_mocked() -> None:
    """Mocked: platform.release()='10' resolves to Win 10 (<22000) vs Win 11 (>=22000)."""
    w10 = detect_host_info(
        system="Windows",
        release="10",
        version="10.0.19045",
        machine="AMD64",
        hostname="win10-box",
        include_live_stats=False,
    )
    assert w10["os_name"] == "Windows 10"
    assert w10["windows_build"] == 19045
    assert w10["target_label"] == "Windows 10 (AMD64)"
    assert w10["host_class"] == "pc"
    assert w10["is_raspberry_pi"] is False

    w11 = detect_host_info(
        system="Windows",
        release="10",
        version="10.0.22631",
        machine="AMD64",
        hostname="win11-box",
        include_live_stats=False,
    )
    assert w11["os_name"] == "Windows 11"
    assert w11["windows_build"] == 22631
    assert w11["target_label"] == "Windows 11 (AMD64)"
    assert w11["target_label"].count("(AMD64)") == 1


def test_windows_local_identification_no_dup_arch() -> None:
    """Local host identification has normalized arch and non-duplicated target_label."""
    info = detect_host_info(include_live_stats=True)
    arch = info["architecture"]
    assert info["target_label"].count(f"({arch})") <= 1
    assert info["runtime_id"].startswith("local:")
    assert info["logical_cores"] >= 1
    assert info["total_ram_mb"] > 0


def test_pi_identification_mocked_device_tree_strips_nul(tmp_path: Path) -> None:
    """Mocked: device-tree model with trailing NUL confirms Pi 4 + Raspberry Pi OS."""
    dt = tmp_path / "model"
    dt.write_bytes(b"Raspberry Pi 4 Model B Rev 1.2\x00")
    os_rel = 'PRETTY_NAME="Debian GNU/Linux 12 (bookworm)"\nNAME="Raspberry Pi OS"\nVERSION_ID="12"\nID=raspbian\n'

    info = detect_host_info(
        system="Linux",
        release="6.1.0-rpi",
        version="#1",
        machine="aarch64",
        hostname="edge-pi4",
        device_tree_paths=[dt],
        cpuinfo_path=tmp_path / "no_cpuinfo",
        os_release_text=os_rel,
        include_live_stats=False,
    )
    assert info["is_raspberry_pi"] is True
    assert info["is_raspberry_pi_os"] is True
    assert info["host_class"] == "pi4"
    assert info["architecture"] == "ARM64"
    assert info["device_model"] == "Raspberry Pi 4 Model B Rev 1.2"
    assert "\x00" not in info["target_label"]
    assert info["target_label"] == "Raspberry Pi 4 Model B Rev 1.2 (ARM64)"
    assert info["manifest_filename"] == "candidate_manifest_pi4.json"


def test_pi_identification_mocked_cpuinfo_fallback(tmp_path: Path) -> None:
    """Mocked: falls back to /proc/cpuinfo 'Model' when device-tree is absent."""
    cpuinfo = tmp_path / "cpuinfo"
    cpuinfo.write_text("processor\t: 0\nModel\t\t: Raspberry Pi 4 Model B Rev 1.5\n", encoding="utf-8")

    info = detect_host_info(
        system="Linux",
        release="6.1.0",
        version="#1",
        machine="arm64",
        hostname="pi-cpuinfo",
        device_tree_paths=[tmp_path / "missing_dt"],
        cpuinfo_path=cpuinfo,
        os_release_text='ID=debian\nNAME="Debian GNU/Linux"\nVERSION_ID="12"\n',
        include_live_stats=False,
    )
    assert info["is_raspberry_pi"] is True
    assert info["is_raspberry_pi_os"] is False
    assert info["device_model"] == "Raspberry Pi 4 Model B Rev 1.5"
    assert info["device_model_source"].endswith(":Model")


def test_generic_linux_arm64_and_amd64_never_invent_pi(tmp_path: Path) -> None:
    """Mocked: unconfirmed ARM64 Linux shows only OS + ARM64, never 'Raspberry Pi'."""
    arm = detect_host_info(
        system="Linux",
        release="6.5.0",
        version="#1",
        machine="aarch64",
        hostname="cloud-arm",
        device_tree_paths=[tmp_path / "missing"],
        cpuinfo_path=tmp_path / "missing_cpu",
        os_release_text="",
        include_live_stats=False,
    )
    assert arm["is_raspberry_pi"] is False
    assert arm["device_model"] is None
    assert arm["target_label"] == "Linux (ARM64)"
    assert arm["host_class"] == "pc"

    x86 = detect_host_info(
        system="Linux",
        release="6.5.0",
        version="#1",
        machine="x86_64",
        hostname="linux-dev",
        device_tree_paths=[tmp_path / "missing"],
        cpuinfo_path=tmp_path / "missing_cpu",
        os_release_text='NAME="Ubuntu"\nVERSION_ID="22.04"\nID=ubuntu\n',
        include_live_stats=False,
    )
    assert x86["is_raspberry_pi"] is False
    assert x86["architecture"] == "AMD64"
    assert x86["target_label"] == "Ubuntu (AMD64)"
    assert normalize_architecture("x86_64") == "AMD64"
    assert normalize_architecture("aarch64") == "ARM64"
    assert build_target_label("Windows 11 (AMD64)", "Windows 11", "AMD64") == "Windows 11 (AMD64)"


# --- 2. Runtime proxy, errors, freshness, and zero local fallback (mocked) ---

def test_validate_pi_url_rejects_bad_inputs() -> None:
    assert validate_pi_url("http://192.168.1.42:8086/") == "http://192.168.1.42:8086"
    with pytest.raises(ValueError):
        validate_pi_url("ftp://192.168.1.42:8086")
    with pytest.raises(ValueError):
        validate_pi_url("http://user:pass@192.168.1.42:8086")
    with pytest.raises(ValueError):
        validate_pi_url("not-a-url")


def test_pi_unreachable_timeout_and_malformed_never_fallback_to_local() -> None:
    """Mocked: unreachable, timeout, and malformed Pi responses never return local metrics."""
    def _timeout(url, headers, timeout):
        raise TimeoutError("timed out")

    proxy = RuntimeProxyManager("local:pc:pc:amd64", "Windows 11 (AMD64)", http_get_json=_timeout)
    proxy.record_local_sample({"timestamp": datetime.now(timezone.utc).isoformat(), "cpu_percent": 55.0})

    st = proxy.select_mode("raspberry_pi", pi_base_url="http://192.168.1.99:8086")
    assert st["status"] == "disconnected"
    res = proxy.proxy_get("/api/telemetry")
    assert res["connected"] is False
    assert res["fallback_used"] is False
    assert res["latest"] is None
    assert res["history"] == []

    def _malformed(url, headers, timeout):
        return {"unexpected": "shape"}

    proxy2 = RuntimeProxyManager("local:pc:pc:amd64", "Windows 11 (AMD64)", http_get_json=_malformed)
    st2 = proxy2.select_mode("raspberry_pi", pi_base_url="http://192.168.1.99:8086")
    assert st2["status"] == "error"

    def _url_err(url, headers, timeout):
        raise urllib.error.URLError("connection refused")

    proxy3 = RuntimeProxyManager("local:pc:pc:amd64", "Windows 11 (AMD64)", http_get_json=_url_err)
    st3 = proxy3.select_mode("raspberry_pi", pi_base_url="http://192.168.1.99:8086")
    assert st3["status"] == "disconnected"


def test_runtime_switching_stale_rejection_temp_missing_and_core_counts() -> None:
    """Mocked: keyed history avoids mixing, stale samples are rejected, token sent, 4 Pi cores preserved."""
    seen_headers: list[dict[str, str]] = []
    now_iso = datetime.now(timezone.utc).isoformat()
    old_iso = (datetime.now(timezone.utc) - timedelta(seconds=30)).isoformat()
    state = {"ts": now_iso}

    def _fake_pi(url: str, headers: dict[str, str], timeout: float) -> dict:
        seen_headers.append(dict(headers))
        if url.endswith("/api/health"):
            return {
                "status": "ok",
                "host": {
                    "runtime_id": "local:pi4:pi4:arm64",
                    "target_label": "Raspberry Pi 4 Model B Rev 1.2 (ARM64)",
                    "logical_cores": 4,
                    "host_class": "pi4",
                },
            }
        return {
            "host": {
                "runtime_id": "local:pi4:pi4:arm64",
                "target_label": "Raspberry Pi 4 Model B Rev 1.2 (ARM64)",
                "logical_cores": 4,
                "host_class": "pi4",
            },
            "latest": {
                "timestamp": state["ts"],
                "cpu_percent": 31.0,
                "per_core_percent": [28.0, 32.0, 34.0, 30.0],
                "cpu_temp_c": "unavailable",
            },
        }

    proxy = RuntimeProxyManager(
        "local:pc:pc:amd64",
        "Windows 11 (AMD64)",
        stale_after_s=10.0,
        http_get_json=_fake_pi,
    )
    proxy.record_local_sample({"timestamp": now_iso, "cpu_percent": 12.0, "per_core_percent": [12.0] * 12})

    st = proxy.select_mode("raspberry_pi", pi_base_url="http://192.168.1.50:8086", pi_token="secret-123")
    assert st["status"] == "connected"
    assert seen_headers[0].get("X-SAGE-Token") == "secret-123"
    # Old local buffer archived/cleared on switch
    assert proxy.get_history("local:pc:pc:amd64") == []

    pi_tel = proxy.proxy_get("/api/telemetry")
    assert pi_tel["connected"] is True
    assert len(pi_tel["latest"]["per_core_percent"]) == 4
    assert pi_tel["latest"]["cpu_temp_c"] == "unavailable"
    assert pi_tel["latest"]["runtime_id"] == "local:pi4:pi4:arm64"

    # Inject stale timestamp -> must reject as stale with zero local fallback
    state["ts"] = old_iso
    stale_res = proxy.proxy_get("/api/telemetry")
    assert stale_res["connected"] is False
    assert stale_res["stale"] is True
    assert stale_res["status"] == "stale"
    assert stale_res["fallback_used"] is False


# --- 3. Per-host manifest separation ---

def test_per_host_manifest_separation_no_mixing(tmp_path: Path) -> None:
    """Pi registry MUST NOT load PC candidate_manifest.json when candidate_manifest_pi4.json is missing."""
    tmp_art = tmp_path / "artifacts"
    tmp_models = tmp_art / "models"
    tmp_models.mkdir(parents=True)
    shutil.copy2(PROJECT_ROOT / "artifacts" / "candidate_manifest.json", tmp_art / "candidate_manifest.json")
    for p in (PROJECT_ROOT / "artifacts" / "models").glob("*.npz"):
        shutil.copy2(p, tmp_models / p.name)

    pc_reg = CandidateRegistry(tmp_path, host_class="pc")
    assert pc_reg.manifest_status == "ready"
    assert pc_reg.manifest_filename == "candidate_manifest.json"
    manifest = json.loads((tmp_art / "candidate_manifest.json").read_text(encoding="utf-8"))
    expected_ids = {c["candidate_id"] for c in manifest["candidates"]}
    assert {c["candidate_id"] for c in pc_reg.verified_candidates()} == expected_ids

    pi_reg = CandidateRegistry(tmp_path, host_class="pi4")
    assert pi_reg.manifest_filename == "candidate_manifest_pi4.json"
    assert pi_reg.manifest_status == "pi_benchmark_pending"
    assert pi_reg.verified_candidates() == []


def test_pi4_controller_adaptation_matches_pc_flow_mocked(tmp_path: Path) -> None:
    """Mocked Pi 4 with slower ARM64 timings adapts across profiles just like PC."""
    from core.controller import AdaptiveController, PROFILES
    from core.telemetry import TelemetryCollector

    tmp_art = tmp_path / "artifacts"
    tmp_models = tmp_art / "models"
    tmp_models.mkdir(parents=True)
    shutil.copy2(
        PROJECT_ROOT / "artifacts" / "digits_eval_split.npz",
        tmp_art / "digits_eval_split.npz",
    )
    for p in (PROJECT_ROOT / "artifacts" / "models").glob("*.npz"):
        shutil.copy2(p, tmp_models / p.name)

    # Simulate Raspberry Pi 4 Cortex-A72 manifest (~6x slower latency & scaled energy)
    pc_manifest = json.loads(
        (PROJECT_ROOT / "artifacts" / "candidate_manifest.json").read_text(encoding="utf-8")
    )
    pi_candidates = []
    for c in pc_manifest["candidates"]:
        cc = dict(c)
        cc["median_latency_ms"] = round(float(c["median_latency_ms"]) * 6.0, 4)
        cc["p95_latency_ms"] = round(float(c["p95_latency_ms"]) * 6.0, 4)
        cc["energy_per_inference_mj"] = round(float(c["energy_per_inference_mj"]) * 1.8, 4)
        pi_candidates.append(cc)
    pi_manifest = {
        "schema_version": "1.0.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "host_class": "pi4",
        "candidates": pi_candidates,
    }
    (tmp_art / "candidate_manifest_pi4.json").write_text(
        json.dumps(pi_manifest, indent=2), encoding="utf-8"
    )

    telemetry = TelemetryCollector(refresh_ms=500)
    telemetry._host_profile = dict(telemetry.host_profile)
    telemetry._host_profile.update(
        {
            "host_class": "pi4",
            "is_raspberry_pi": True,
            "architecture": "ARM64",
            "target_label": "Raspberry Pi 4 Model B Rev 1.2 (ARM64)",
            "manifest_filename": "candidate_manifest_pi4.json",
        }
    )

    pi_ctrl = AdaptiveController(tmp_path, telemetry)
    assert pi_ctrl.registry.manifest_filename == "candidate_manifest_pi4.json"
    assert len(pi_ctrl.candidates) == len(pc_manifest["candidates"])

    # Run the exact 6-step adaptation sequence on mocked Pi 4
    r_normal = pi_ctrl.step(PROFILES["normal"], policy_id="balanced", log_event=False)
    assert r_normal["event"]["switch_success"] is True
    assert r_normal["feasible_count"] >= 1
    assert r_normal["profile"]["calibrated_for_host"] == "pi4"

    r_mem = pi_ctrl.step(PROFILES["memory_constrained"], policy_id="balanced", log_event=False)
    assert r_mem["event"]["switch_success"] is True

    r_dl = pi_ctrl.step(PROFILES["strict_deadline"], policy_id="balanced", log_event=False)
    assert r_dl["event"]["switch_success"] is True
    assert r_dl["event"]["selected_candidate_id"] == "mlp_compact_int8_tensor"

    r_eng = pi_ctrl.step(PROFILES["low_energy"], policy_id="balanced", log_event=False)
    assert r_eng["event"]["switch_success"] is True

    r_inf = pi_ctrl.step(PROFILES["extreme_infeasible"], policy_id="balanced", log_event=False)
    assert r_inf["event"]["switch_success"] is False
    assert r_inf["explanation"]["infeasible_state"] is True

    r_rec = pi_ctrl.step(PROFILES["recovery_normal"], policy_id="balanced", log_event=False)
    assert r_rec["event"]["switch_success"] is True
