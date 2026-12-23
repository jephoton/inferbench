import json
from pathlib import Path

import pytest

from inferbench.cli import main, parse_args
from inferbench.reporting import (
    build_report,
    diff_runs,
    format_diff_markdown,
    format_report_markdown,
    write_summary_json,
)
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


def _seed_run(
    base_dir: Path,
    *,
    run_id: str,
    backend: str = "vllm",
    model: str = "Qwen/Qwen2.5-3B-Instruct",
    concurrencies: tuple[int, ...] = (1, 2),
    prompt_words: int = 64,
    max_tokens: int = 4,
    seed: int = 42,
    ignore_eos: bool = True,
    ttft_scale: float = 1.0,
    itl_scale: float = 1.0,
    prefix_hits_end: float = 0.0,
    inject_batching: bool = False,
    inject_error: bool = False,
) -> Path:
    store = RunStore.create(base_dir, run_id=run_id)
    store.write_manifest(
        RunManifest(
            schema_version=SCHEMA_VERSION,
            run_id=run_id,
            created_at_utc="2026-12-23T12:00:00Z",
            git_commit="2202346",
            hardware=HardwareInfo(
                os="Linux",
                python_version="3.12.16",
                cpu_count=32,
                gpu_name="NVIDIA RTX 5000 Ada Generation Laptop GPU",
                gpu_vram_total_mib=16376,
            ),
            server=ServerMetadata(
                backend=backend,
                base_url="http://127.0.0.1:8000",
                model_id=model,
                max_model_len=4096,
                owned_by=backend,
            ),
            workload=WorkloadConfig(
                model=model,
                seed=seed,
                num_requests=4,
                prompt_words=prompt_words,
                max_tokens=max_tokens,
                ignore_eos=ignore_eos,
            ),
            concurrency_levels=concurrencies,
            warmup_requests=1,
        )
    )
    # Warmup record (must be excluded from summaries)
    store.append_request(
        RequestRecord(
            request_id="warmup-0001",
            concurrency=1,
            is_warmup=True,
            started_at_s=0.0,
            ttft_ms=999.0,
            itl_ms=[500.0],
            total_ms=1499.0,
            prompt_tokens=16,
            completion_tokens=2,
            finish_reason="length",
        )
    )

    t_cursor = 10.0
    for c in concurrencies:
        for i in range(4):
            if inject_error and c == concurrencies[-1] and i == 3:
                store.append_request(
                    RequestRecord(
                        request_id=f"c{c}-{i + 1:04d}",
                        concurrency=c,
                        is_warmup=False,
                        started_at_s=t_cursor,
                        ttft_ms=None,
                        itl_ms=[],
                        total_ms=50.0,
                        prompt_tokens=None,
                        completion_tokens=0,
                        finish_reason=None,
                        error="HTTP 503",
                    )
                )
                continue

            ttft = (40.0 + 10.0 * c) * ttft_scale
            itl_step = 20.0 * itl_scale
            itls = [itl_step * 2.0] if inject_batching else [itl_step, itl_step, itl_step]
            total = ttft + 3.0 * itl_step
            store.append_request(
                RequestRecord(
                    request_id=f"c{c}-{i + 1:04d}",
                    concurrency=c,
                    is_warmup=False,
                    started_at_s=t_cursor + (i // c) * (total / 1000.0),
                    ttft_ms=ttft,
                    itl_ms=itls,
                    total_ms=total,
                    prompt_tokens=16,
                    completion_tokens=4,
                    finish_reason="length",
                )
            )
        store.append_telemetry(
            TelemetryRecord(
                timestamp_s=t_cursor,
                concurrency=c,
                gpu=GpuSample(vram_used_mib=13600, vram_total_mib=16376, gpu_util_pct=95.0),
                server_metrics=ServerMetricsSnapshot(
                    kv_cache_usage_perc=0.01 * c,
                    prefix_cache_hits_total=0.0,
                ),
            )
        )
        store.append_telemetry(
            TelemetryRecord(
                timestamp_s=t_cursor + 0.5,
                concurrency=c,
                gpu=GpuSample(vram_used_mib=13680, vram_total_mib=16376, gpu_util_pct=99.0),
                server_metrics=ServerMetricsSnapshot(
                    kv_cache_usage_perc=0.02 * c,
                    prefix_cache_hits_total=prefix_hits_end,
                ),
            )
        )
        t_cursor += 5.0

    return store.run_dir


def test_build_report_is_byte_identical_and_computes_tpot_and_warnings(tmp_path: Path) -> None:
    run_dir = _seed_run(
        tmp_path,
        run_id="run-warn",
        prefix_hits_end=12.0,
        inject_batching=True,
        inject_error=True,
    )

    rep1 = build_report(run_dir)
    md1 = format_report_markdown(rep1)
    p1 = write_summary_json(run_dir, rep1)
    bytes1 = p1.read_bytes()

    rep2 = build_report(run_dir)
    md2 = format_report_markdown(rep2)
    p2 = write_summary_json(run_dir, rep2)
    bytes2 = p2.read_bytes()

    assert bytes1 == bytes2
    assert md1 == md2

    payload = json.loads(bytes1.decode("utf-8"))
    assert payload["schema_version"] == SCHEMA_VERSION
    assert str(tmp_path) not in bytes1.decode("utf-8")

    # TPOT = (total - ttft) / (completion_tokens - 1) = (3 * 20) / 3 = 20.0 ms
    c1 = rep1.summaries[0]
    assert c1.tpot_p50_ms == pytest.approx(20.0)
    assert c1.tpot_p95_ms == pytest.approx(20.0)

    joined_warnings = "\n".join(rep1.warnings)
    assert "prefix_cache_hits_delta" in joined_warnings
    assert "batched SSE chunks" in joined_warnings
    assert "failed requests" in joined_warnings
    assert "Warnings" in md1


def test_diff_runs_computes_deltas_and_handles_mismatched_concurrencies(tmp_path: Path) -> None:
    run_a = _seed_run(tmp_path, run_id="run-a", concurrencies=(1, 2, 4), ttft_scale=1.0)
    run_b = _seed_run(
        tmp_path,
        run_id="run-b",
        backend="llama-cpp",
        concurrencies=(1, 2, 8),
        ttft_scale=1.5,
        itl_scale=0.5,
    )

    diff = diff_runs(run_a, run_b)
    assert [row.concurrency for row in diff.rows] == [1, 2]
    assert diff.only_in_a == (4,)
    assert diff.only_in_b == (8,)

    row1 = diff.rows[0]
    # Run A C=1 TTFT = 50ms, Run B C=1 TTFT = 75ms -> +25ms (+50%)
    assert row1.ttft_p50_delta_ms == pytest.approx(25.0)
    assert row1.ttft_p50_delta_pct == pytest.approx(50.0)
    # Run A C=1 ITL = 20ms, Run B C=1 ITL = 10ms -> -10ms (-50%)
    assert row1.itl_p50_delta_ms == pytest.approx(-10.0)
    assert row1.itl_p50_delta_pct == pytest.approx(-50.0)

    md = format_diff_markdown(diff)
    assert "run-a" in md
    assert "run-b" in md
    assert "Only in A: 4" in md
    assert "Only in B: 8" in md


def test_cli_report_and_diff_subcommands(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_a = _seed_run(tmp_path, run_id="cli-a", concurrencies=(1, 2))
    run_b = _seed_run(tmp_path, run_id="cli-b", concurrencies=(1, 2), itl_scale=1.25)

    args = parse_args(["report", str(run_a)])
    assert args.command == "report"

    rc = main(["report", str(run_a)])
    assert rc == 0
    assert (run_a / "summary.json").is_file()
    out = capsys.readouterr().out
    assert "TPOT p50" in out

    rc_diff = main(["diff", str(run_a), str(run_b)])
    assert rc_diff == 0
    diff_out = capsys.readouterr().out
    assert "cli-a" in diff_out
    assert "cli-b" in diff_out

    rc_json = main(["diff", str(run_a), str(run_b), "--json"])
    assert rc_json == 0
    diff_json = json.loads(capsys.readouterr().out)
    assert diff_json["run_a"]["run_id"] == "cli-a"
    assert diff_json["run_b"]["run_id"] == "cli-b"


def test_diff_runs_warns_on_workload_mismatch(tmp_path: Path) -> None:
    run_a = _seed_run(tmp_path, run_id="wm-a", prompt_words=64, max_tokens=64, ignore_eos=True)
    run_b = _seed_run(tmp_path, run_id="wm-b", prompt_words=256, max_tokens=128, ignore_eos=False)

    diff = diff_runs(run_a, run_b)
    joined = "\n".join(diff.warnings)
    assert "prompt_words" in joined
    assert "max_tokens" in joined
    assert "ignore_eos" in joined

    md = format_diff_markdown(diff)
    assert "Warnings" in md
    assert "prompt_words" in md

    run_c = _seed_run(tmp_path, run_id="wm-c", prompt_words=64, max_tokens=64, ignore_eos=True)
    assert diff_runs(run_a, run_c).warnings == []
