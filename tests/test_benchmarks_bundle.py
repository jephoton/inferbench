import json
from pathlib import Path

from inferbench.storage.run_store import SCHEMA_VERSION

BENCHMARKS_DIR = Path(__file__).resolve().parent.parent / "benchmarks"
FORBIDDEN_MARKERS = ("C:\\Users", "/Users/", "/home/")


def test_benchmarks_index_and_bundles_meet_m3_quality_and_privacy_gates() -> None:
    index_path = BENCHMARKS_DIR / "index.json"
    assert index_path.is_file()
    index = json.loads(index_path.read_text(encoding="utf-8"))
    assert index["schema_version"] == SCHEMA_VERSION
    assert len(index["runs"]) == 6

    found_kv_saturation = False
    found_llamacpp_limitations = False

    for entry in index["runs"]:
        summary_path = BENCHMARKS_DIR / entry["summary_path"]
        assert summary_path.is_file(), f"missing {summary_path}"
        raw_summary = summary_path.read_text(encoding="utf-8")
        for marker in FORBIDDEN_MARKERS:
            assert marker.lower() not in raw_summary.lower(), (
                f"forbidden marker {marker!r} found in {summary_path}"
            )
        summary = json.loads(raw_summary)
        assert summary["schema_version"] == SCHEMA_VERSION
        assert summary["manifest"]["server"]["backend"] == entry["backend"]
        assert summary["manifest"]["server"]["model_id"] == entry["model_id"]

        if entry["category"] == "sweep":
            assert summary["warnings"] == [], f"unexpected warnings in {entry['id']}"
            for row in summary["summaries"]:
                assert row["failed_requests"] == 0
                hits = row["prefix_cache_hits_delta"]
                assert hits is None or hits == 0.0

        slo_rel = entry["slo_result_path"]
        if slo_rel is not None:
            slo_path = BENCHMARKS_DIR / slo_rel
            assert slo_path.is_file(), f"missing {slo_path}"
            raw_slo = slo_path.read_text(encoding="utf-8")
            for marker in FORBIDDEN_MARKERS:
                assert marker.lower() not in raw_slo.lower(), (
                    f"forbidden marker {marker!r} found in {slo_path}"
                )
            slo = json.loads(raw_slo)
            assert slo["schema_version"] == SCHEMA_VERSION
            diag = slo["diagnosis"]
            if diag["primary_bottleneck"] == "kv_cache_saturation":
                found_kv_saturation = True
                assert diag["evidence"]["peak_kv_cache_perc"] >= 0.85
            if entry["backend"] == "llama-cpp" and diag["telemetry_limitations"]:
                found_llamacpp_limitations = True

    assert found_kv_saturation, "expected at least one live kv_cache_saturation slo_result.json"
    assert found_llamacpp_limitations, (
        "expected at least one live llama-cpp slo_result.json with telemetry_limitations"
    )
