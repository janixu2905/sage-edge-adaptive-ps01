import pytest

from core.data_contract import latest_candidate_records, validate_candidate_record
from core.test_reporting import read_junit_report


def test_optional_layer_metadata_is_validated():
    from pathlib import Path
    import json

    path = Path(__file__).resolve().parents[1] / "artifacts" / "candidate_manifest.json"
    candidate = json.loads(path.read_text(encoding="utf-8"))["candidates"][0]
    validate_candidate_record(candidate)
    with pytest.raises(ValueError, match="layers_meta"):
        validate_candidate_record({**candidate, "layers_meta": "invalid"})


def test_repeated_benchmark_uses_latest_same_artifact():
    from pathlib import Path
    import json

    path = Path(__file__).resolve().parents[1] / "artifacts" / "candidate_manifest.json"
    c = json.loads(path.read_text(encoding="utf-8"))["candidates"][0]
    records = [{**c, "benchmark_run_id": "20260101T000000Z"},
               {**c, "benchmark_run_id": "20260102T000000Z"}]
    assert latest_candidate_records({"candidates": records}) == [records[1]]
    with pytest.raises(ValueError, match="Conflicting artifacts"):
        latest_candidate_records({"candidates": [c, {**c, "sha256_short": "different"}]})


def test_junit_collection_error_is_reported(tmp_path):
    path = tmp_path / "report.xml"
    path.write_text('<testsuites><testsuite><testcase name="collection">'
                    '<error message="Import error">traceback</error>'
                    '</testcase></testsuite></testsuites>', encoding="utf-8")
    report = read_junit_report(path)
    assert report["counts"]["errored"] == 1
    assert report["parsed_cases"][0]["status"] == "ERROR"
    assert report["failures"][0]["message"] == "Import error"
    assert "traceback" in report["failures"][0]["traceback"]


def test_junit_fallback_when_xml_missing_or_corrupt(tmp_path):
    from core.test_reporting import fallback_error_report

    fb = fallback_error_report("pytest crashed", "Traceback line 1")
    assert fb["counts"]["errored"] == 1
    assert fb["counts"]["collected"] == 1
    assert fb["failures"][0]["status"] == "ERROR"

    bad = tmp_path / "bad.xml"
    bad.write_text("<not-closed", encoding="utf-8")
    rep = read_junit_report(bad)
    assert rep["counts"]["errored"] == 1
    assert len(rep["failures"]) == 1
