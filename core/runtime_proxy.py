"""Backend proxy & runtime selector for Local vs remote Raspberry Pi 4 SAGE-EDGE nodes.

Hard guarantees:
- Browser talks ONLY to the local backend; remote Pi requests are proxied server-side.
- Strict URL validation (http/https only, non-empty hostname), bounded timeouts, and
  optional shared token authentication (X-SAGE-Token).
- Telemetry history is keyed by runtime_id and cleared/archived on runtime switch.
- Samples older than ``stale_after_s`` are flagged as ``stale`` instead of served as live.
- When mode == "raspberry_pi" and the Pi is unreachable, timed out, or malformed, NEVER
  fall back to local host metrics.
"""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import json
import threading
import time
from typing import Any, Callable
import urllib.error
from urllib.parse import urlparse
import urllib.request


VALID_MODES: frozenset[str] = frozenset({"local", "raspberry_pi"})
VALID_STATUSES: frozenset[str] = frozenset({"connected", "connecting", "disconnected", "error"})


def validate_pi_url(raw_url: str | None) -> str:
    """Validate and normalize a user-configured Raspberry Pi base URL."""
    if not raw_url or not str(raw_url).strip():
        raise ValueError("Raspberry Pi URL is required.")
    url = str(raw_url).strip().rstrip("/")
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError(f"Unsupported URL scheme {parsed.scheme!r}; use http:// or https://.")
    if not parsed.hostname:
        raise ValueError("URL must include a valid hostname or IP address.")
    if parsed.username or parsed.password:
        raise ValueError("Do not embed credentials in the URL; use the optional token field.")
    if parsed.path not in {"", "/"}:
        # Keep base origin clean so proxy paths join predictably
        url = f"{parsed.scheme}://{parsed.netloc}"
    return url


def _parse_iso_epoch(ts: str | None) -> float | None:
    if not ts or not isinstance(ts, str):
        return None
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        return None


def _default_http_get_json(
    url: str,
    headers: dict[str, str],
    timeout_s: float,
) -> dict[str, Any]:
    req = urllib.request.Request(url, headers=headers, method="GET")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("Expected JSON object from remote runtime")
    return data


def _default_http_post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout_s: float,
) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req_headers = {**headers, "Content-Type": "application/json"}
    req = urllib.request.Request(url, data=body, headers=req_headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("Expected JSON object from remote runtime")
    return data


class RuntimeProxyManager:
    """Manages active runtime selection (Local vs Raspberry Pi), proxying & freshness."""

    def __init__(
        self,
        local_runtime_id: str,
        local_label: str,
        *,
        timeout_s: float = 3.0,
        stale_after_s: float = 10.0,
        history_size: int = 60,
        http_get_json: Callable[[str, dict[str, str], float], dict[str, Any]] | None = None,
        http_post_json: Callable[[str, dict[str, Any], dict[str, str], float], dict[str, Any]] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self.local_runtime_id = local_runtime_id
        self.local_label = local_label
        self.timeout_s = max(0.5, float(timeout_s))
        self.stale_after_s = max(2.0, float(stale_after_s))
        self.history_size = history_size
        self._http_get_json = http_get_json or _default_http_get_json
        self._http_post_json = http_post_json or _default_http_post_json

        self.mode: str = "local"
        self.pi_base_url: str | None = None
        self.pi_token: str | None = None
        self.pi_status: str = "disconnected"
        self.pi_error: str | None = None
        self.pi_host_info: dict[str, Any] | None = None
        self.pi_runtime_id: str | None = None
        self.last_pi_contact_epoch: float | None = None
        self.last_pi_sample_epoch: float | None = None

        # Keyed history buffers so Windows and Pi samples never mix
        self._history_by_runtime: dict[str, deque[dict[str, Any]]] = {
            local_runtime_id: deque(maxlen=history_size)
        }
        self._archived_counts: dict[str, int] = {}

    def _headers(self) -> dict[str, str]:
        if self.pi_token:
            return {"X-SAGE-Token": self.pi_token}
        return {}

    def _active_runtime_id_locked(self) -> str:
        if self.mode == "local":
            return self.local_runtime_id
        return self.pi_runtime_id or f"remote:{self.pi_base_url or 'unconfigured'}"

    def status_snapshot(self) -> dict[str, Any]:
        with self._lock:
            is_pi = self.mode == "raspberry_pi"
            active_id = self._active_runtime_id_locked()
            if is_pi:
                age_s = (
                    round(max(0.0, time.time() - self.last_pi_sample_epoch), 2)
                    if self.last_pi_sample_epoch is not None
                    else None
                )
                is_stale = age_s is None or age_s > self.stale_after_s
                label = (
                    self.pi_host_info.get("target_label")
                    if self.pi_host_info and self.pi_host_info.get("target_label")
                    else (self.pi_base_url or "Raspberry Pi (unconfigured)")
                )
                conn_status = self.pi_status
                if conn_status == "connected" and is_stale:
                    conn_status = "disconnected"
            else:
                age_s = 0.0
                is_stale = False
                label = self.local_label
                conn_status = "connected"

            return {
                "mode": self.mode,
                "active_runtime_id": active_id,
                "active_runtime_label": label,
                "status": conn_status,
                "stale": is_stale,
                "stale_after_s": self.stale_after_s,
                "last_sample_age_s": age_s,
                "pi_base_url": self.pi_base_url,
                "token_configured": bool(self.pi_token),
                "pi_error": self.pi_error if is_pi else None,
                "pi_host_info": self.pi_host_info if is_pi else None,
                "archived_buffers": dict(self._archived_counts),
                "fallback_used": False,
            }

    def select_mode(
        self,
        mode: str,
        pi_base_url: str | None = None,
        pi_token: str | None = None,
        clear_previous_buffer: bool = True,
    ) -> dict[str, Any]:
        """Switch active runtime mode, archiving the old runtime's history buffer."""
        if mode not in VALID_MODES:
            raise ValueError(f"Invalid runtime mode {mode!r}; expected one of {sorted(VALID_MODES)}")

        with self._lock:
            prev_id = self._active_runtime_id_locked()
            if pi_base_url is not None and str(pi_base_url).strip() != "":
                self.pi_base_url = validate_pi_url(pi_base_url)
            if pi_token is not None:
                self.pi_token = pi_token.strip() or None

            if mode == "raspberry_pi":
                if not self.pi_base_url:
                    self.mode = "raspberry_pi"
                    self.pi_status = "disconnected"
                    self.pi_error = "No Raspberry Pi address configured."
                    self.pi_host_info = None
                    self.pi_runtime_id = None
                    self.last_pi_sample_epoch = None
                else:
                    self.mode = "raspberry_pi"
                    self.pi_status = "connecting"
                    self.pi_error = None
            else:
                self.mode = "local"
                self.pi_error = None

            new_id = self._active_runtime_id_locked()
            if prev_id != new_id and clear_previous_buffer and prev_id in self._history_by_runtime:
                self._archived_counts[prev_id] = len(self._history_by_runtime[prev_id])
                self._history_by_runtime[prev_id].clear()
            self._history_by_runtime.setdefault(new_id, deque(maxlen=self.history_size))

        if mode == "raspberry_pi" and self.pi_base_url:
            self.test_pi_connection()
        return self.status_snapshot()

    def test_pi_connection(self) -> dict[str, Any]:
        """Probe configured Raspberry Pi /api/health endpoint without falling back to local."""
        with self._lock:
            url = self.pi_base_url
            headers = self._headers()
            timeout = self.timeout_s
            if not url:
                self.pi_status = "disconnected"
                self.pi_error = "No Raspberry Pi address configured."
                self.pi_host_info = None
                return self.status_snapshot()
            self.pi_status = "connecting"

        try:
            health = self._http_get_json(f"{url}/api/health", headers, timeout)
            if health.get("status") != "ok" or "host" not in health or not isinstance(health["host"], dict):
                raise ValueError("Remote /api/health response missing required 'status=ok' or 'host' object")
            host_info = health["host"]
            remote_id = str(host_info.get("runtime_id") or f"remote:{url}")
            with self._lock:
                self.pi_host_info = host_info
                self.pi_runtime_id = remote_id
                self.pi_status = "connected"
                self.pi_error = None
                self.last_pi_contact_epoch = time.time()
                self.last_pi_sample_epoch = time.time()
                self._history_by_runtime.setdefault(remote_id, deque(maxlen=self.history_size))
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            with self._lock:
                self.pi_status = "disconnected"
                self.pi_error = f"Unreachable or timed out: {exc}"
                self.pi_host_info = None
        except (ValueError, json.JSONDecodeError) as exc:
            with self._lock:
                self.pi_status = "error"
                self.pi_error = f"Malformed response from Pi: {exc}"
                self.pi_host_info = None

        return self.status_snapshot()

    def _error_payload(self, status: str, message: str, endpoint: str) -> dict[str, Any]:
        return {
            "runtime": self.status_snapshot(),
            "status": status,
            "connected": False,
            "stale": True,
            "fallback_used": False,
            "error": message,
            "endpoint": endpoint,
            "host": None,
            "latest": None,
            "history": [],
            "cpu": None,
            "ram": None,
            "system": None,
        }

    def proxy_get(self, path: str) -> dict[str, Any]:
        """Proxy a GET request to the configured Raspberry Pi. NEVER falls back to local."""
        with self._lock:
            url = self.pi_base_url
            headers = self._headers()
            timeout = self.timeout_s
            if not url:
                self.pi_status = "disconnected"
                self.pi_error = "No Raspberry Pi address configured."
                return self._error_payload("disconnected", self.pi_error, path)

        try:
            data = self._http_get_json(f"{url}{path}", headers, timeout)
            now_epoch = time.time()
            # Freshness check on telemetry samples if timestamp is present
            latest = data.get("latest")
            if isinstance(latest, dict):
                sample_ts = _parse_iso_epoch(latest.get("timestamp"))
                sample_epoch = sample_ts if sample_ts is not None else now_epoch
                age_s = max(0.0, now_epoch - sample_epoch)
                if age_s > self.stale_after_s:
                    with self._lock:
                        self.pi_status = "error"
                        self.pi_error = f"Stale sample rejected (age={age_s:.1f}s > {self.stale_after_s:.1f}s)"
                    return self._error_payload("stale", self.pi_error, path)

                host_obj = data.get("host") if isinstance(data.get("host"), dict) else None
                with self._lock:
                    if host_obj:
                        self.pi_host_info = host_obj
                        self.pi_runtime_id = str(host_obj.get("runtime_id") or f"remote:{url}")
                    rid = self.pi_runtime_id or f"remote:{url}"
                    tagged = dict(latest)
                    tagged["runtime_id"] = rid
                    buf = self._history_by_runtime.setdefault(rid, deque(maxlen=self.history_size))
                    buf.append(tagged)
                    self.pi_status = "connected"
                    self.pi_error = None
                    self.last_pi_contact_epoch = now_epoch
                    self.last_pi_sample_epoch = sample_epoch
                    data["history"] = list(buf)
                    data["latest"] = tagged
            else:
                with self._lock:
                    self.pi_status = "connected"
                    self.pi_error = None
                    self.last_pi_contact_epoch = now_epoch

            data["runtime"] = self.status_snapshot()
            data["connected"] = True
            data["stale"] = False
            data["fallback_used"] = False
            return data
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            with self._lock:
                self.pi_status = "disconnected"
                self.pi_error = f"Disconnected / timeout: {exc}"
            return self._error_payload("disconnected", self.pi_error, path)
        except (ValueError, json.JSONDecodeError) as exc:
            with self._lock:
                self.pi_status = "error"
                self.pi_error = f"Malformed JSON from Pi: {exc}"
            return self._error_payload("error", self.pi_error, path)

    def proxy_post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Proxy a POST request to the configured Raspberry Pi. NEVER falls back to local."""
        with self._lock:
            url = self.pi_base_url
            headers = self._headers()
            timeout = self.timeout_s
            if not url:
                self.pi_status = "disconnected"
                self.pi_error = "No Raspberry Pi address configured."
                return self._error_payload("disconnected", self.pi_error, path)

        try:
            data = self._http_post_json(f"{url}{path}", payload, headers, timeout)
            with self._lock:
                self.pi_status = "connected"
                self.pi_error = None
                self.last_pi_contact_epoch = time.time()
            data["runtime"] = self.status_snapshot()
            data["connected"] = True
            data["stale"] = False
            data["fallback_used"] = False
            return data
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            with self._lock:
                self.pi_status = "disconnected"
                self.pi_error = f"Disconnected / timeout: {exc}"
            return self._error_payload("disconnected", self.pi_error, path)
        except (ValueError, json.JSONDecodeError) as exc:
            with self._lock:
                self.pi_status = "error"
                self.pi_error = f"Malformed JSON from Pi: {exc}"
            return self._error_payload("error", self.pi_error, path)

    def record_local_sample(self, sample: dict[str, Any]) -> list[dict[str, Any]]:
        """Append a sample to the local host-keyed history buffer."""
        with self._lock:
            rid = self.local_runtime_id
            tagged = dict(sample)
            tagged["runtime_id"] = rid
            buf = self._history_by_runtime.setdefault(rid, deque(maxlen=self.history_size))
            buf.append(tagged)
            return list(buf)

    def get_history(self, runtime_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            rid = runtime_id or self._active_runtime_id_locked()
            buf = self._history_by_runtime.get(rid)
            return list(buf) if buf else []
