import json
from pathlib import Path

import pytest

from inferbench.storage.run_store import (
    SCHEMA_VERSION,
    HardwareInfo,
    RequestRecord,
    RunManifest,
    RunStore,
    TelemetryRecord,
)
from inferbench.types import GpuSample, ServerMetadata, ServerMetricsSnapshot
from inferbench.workload import WorkloadConfig


def make_manifest(run_id: str) -> RunManifest:
    return RunManifest(
        schema_version=SCHEMA_VERSION,
        run_id=run_id,
        created_at_utc="2026-12-21T14:30:00Z",
        git_commit="fbdb9df",
        hardware=HardwareInfo(
            os="Linux",
            python_version="3.12.16",
            cpu_count=24,
            gpu_name="NVIDIA RTX 5000 Ada Generation Laptop GPU",
            gpu_vram_total_mib=16376,
        ),
        server=ServerMetadata(
            backend="vllm",
            base_url="http://127.0.0.1:8000",
            model_id="Qwen/Qwen2.5-3B-Instruct",
            max_model_len=4096,
            owned_by="vllm",
        ),
        workload=WorkloadConfig(
            model="Qwen/Qwen2.5-3B-Instruct",
            seed=42,
            num_requests=8,
            prompt_words=64,
            max_tokens=128,
        ),
        concurrency_levels=(1, 2, 4),
        warmup_requests=2,
    )


def test_run_store_creates_distinct_directories_for_back_to_back_runs(tmp_path: Path) -> None:
    store1 = RunStore.create(tmp_path)
    store2 = RunStore.create(tmp_path)

    assert store1.run_dir != store2.run_dir
    assert store1.run_dir.is_dir()
    assert store2.run_dir.is_dir()
    assert store1.run_id != store2.run_id


def test_run_store_refuses_to_overwrite_existing_run_id(tmp_path: Path) -> None:
    RunStore.create(tmp_path, run_id="fixed-run")
    with pytest.raises(FileExistsError):
        RunStore.create(tmp_path, run_id="fixed-run")


def test_run_store_round_trips_manifest_requests_and_telemetry(tmp_path: Path) -> None:
    store = RunStore.create(tmp_path)
    manifest = make_manifest(store.run_id)
    store.write_manifest(manifest)

    ok_req = RequestRecord(
        request_id="req-0001",
        concurrency=4,
        is_warmup=False,
        started_at_s=100.0,
        ttft_ms=35.01,
        itl_ms=[16.06, 16.09, 15.98],
        total_ms=2084.85,
        prompt_tokens=16,
        completion_tokens=128,
        finish_reason="length",
        error=None,
    )
    failed_req = RequestRecord(
        request_id="req-0002",
        concurrency=4,
        is_warmup=False,
        started_at_s=100.1,
        ttft_ms=None,
        itl_ms=[],
        total_ms=30000.0,
        prompt_tokens=None,
        completion_tokens=0,
        finish_reason=None,
        error="ReadTimeout",
    )
    store.append_request(ok_req)
    store.append_request(failed_req)

    full_tel = TelemetryRecord(
        timestamp_s=100.2,
        concurrency=4,
        gpu=GpuSample(vram_used_mib=13682, vram_total_mib=16376, gpu_util_pct=99.0),
        server_metrics=ServerMetricsSnapshot(
            kv_cache_usage_perc=0.004077,
            num_requests_running=4.0,
            num_requests_waiting=0.0,
            num_requests_waiting_capacity=0.0,
            num_requests_waiting_deferred=0.0,
            num_preemptions_total=0.0,
            prefix_cache_queries_total=64.0,
            prefix_cache_hits_total=0.0,
        ),
    )
    degraded_tel = TelemetryRecord(
        timestamp_s=100.4,
        concurrency=4,
        gpu=None,
        server_metrics=None,
    )
    store.append_telemetry(full_tel)
    store.append_telemetry(degraded_tel)

    reopened = RunStore.open(store.run_dir)
    assert reopened.read_manifest() == manifest
    assert reopened.read_requests() == [ok_req, failed_req]
    assert reopened.read_telemetry() == [full_tel, degraded_tel]

    raw_manifest = json.loads((store.run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert raw_manifest["schema_version"] == 1


def test_run_store_reads_empty_lists_before_any_records_appended(tmp_path: Path) -> None:
    store = RunStore.create(tmp_path)

    assert store.read_requests() == []
    assert store.read_telemetry() == []


def test_run_store_flushes_jsonl_lines_immediately(tmp_path: Path) -> None:
    store = RunStore.create(tmp_path)
    rec = RequestRecord(
        request_id="req-0001",
        concurrency=1,
        is_warmup=True,
        started_at_s=1.0,
        ttft_ms=25.0,
        itl_ms=[15.0],
        total_ms=40.0,
        prompt_tokens=10,
        completion_tokens=2,
        finish_reason="length",
        error=None,
    )
    store.append_request(rec)

    lines = (store.run_dir / "requests.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["request_id"] == "req-0001"
