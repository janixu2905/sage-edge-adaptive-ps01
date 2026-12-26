"""Read pytest's JUnit XML without relying on platform-specific console output."""
from __future__ import annotations

from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET


def fallback_error_report(message: str, traceback_text: str = "") -> dict[str, Any]:
    """Return an explicit errored report when pytest fails without emitting valid JUnit XML."""
    short_tb = traceback_text.strip()[-2000:]
    return {
        "counts": {"collected": 1, "passed": 0, "failed": 0, "skipped": 0, "errored": 1},
        "parsed_cases": [
            {
                "name": "pytest::collection_or_runtime",
                "status": "ERROR",
                "duration_s": 0.0,
                "detail": (message + ("\n" + short_tb if short_tb else "")).strip(),
            }
        ],
        "failures": [
            {
                "test_id": "pytest::collection_or_runtime",
                "status": "ERROR",
                "message": message,
                "traceback": short_tb,
            }
        ],
    }


def read_junit_report(path: Path) -> dict[str, Any]:
    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, OSError) as exc:
        return fallback_error_report(f"Malformed JUnit XML report: {exc}")

    cases: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    counts = {"passed": 0, "failed": 0, "skipped": 0, "errored": 0}
    for case in root.iter("testcase"):
        test_id = "::".join(filter(None, (case.get("classname"), case.get("name")))) or "unknown"
        status = "PASSED"
        detail = ""
        for tag, label, key in (
            ("error", "ERROR", "errored"),
            ("failure", "FAILED", "failed"),
            ("skipped", "SKIPPED", "skipped"),
        ):
            node = case.find(tag)
            if node is not None:
                status = label
                msg = (node.get("message") or "").strip()
                tb = (node.text or "").strip()
                detail = (msg + ("\n" + tb if tb else "")).strip()
                if label in {"ERROR", "FAILED"}:
                    failures.append(
                        {
                            "test_id": test_id,
                            "status": label,
                            "message": msg or f"{label} in {test_id}",
                            "traceback": tb[-2000:],
                        }
                    )
                break
        key = {"PASSED": "passed", "FAILED": "failed", "SKIPPED": "skipped", "ERROR": "errored"}[status]
        counts[key] += 1
        cases.append(
            {
                "name": test_id,
                "status": status,
                "duration_s": float(case.get("time", "0")),
                "detail": detail,
            }
        )
    return {
        "counts": {"collected": len(cases), **counts},
        "parsed_cases": cases,
        "failures": failures,
    }
