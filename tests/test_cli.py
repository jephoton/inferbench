import json
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest

from inferbench.cli import build_http_limits, execute_run, format_summary_table, parse_args
from inferbench.metrics import summarize_run
from inferbench.storage.run_store import RequestRecord, RunStore, TelemetryRecord
from inferbench.telemetry.gpu import NullGpuSampler
from inferbench.types import GpuSample, ServerMetricsSnapshot

FIXTURES = Path(__file__).parent / "fixtures"

MODELS_JSON = {
    "object": "list",
    "data": [
        {
            "id": "Qwen/Qwen2.5-3B-Instruct",
            "object": "model",
            "owned_by": "vllm",
            "max_model_len": 4096,
        }
    ],
}


class QuickSseStream(httpx.AsyncByteStream):
    async def __aiter__(self) -> AsyncIterator[bytes]:
        for idx, tok in enumerate(["one", "two", "three"]):
            finish = "length" if idx == 2 else None
            chunk = {"choices": [{"text": tok, "finish_reason": finish}]}
            yield f"data: {json.dumps(chunk)}\n\n".encode()
        usage = {
            "choices": [],
            "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15},
        }
        yield f"data: {json.dumps(usage)}\n\n".encode()
        yield b"data: [DONE]\n\n"


def test_build_http_limits_scales_above_max_concurrency() -> None:
    small = build_http_limits((1, 2, 4))
    assert small.max_connections == 100
    assert small.max_keepalive_connections == 100

    large = build_http_limits((1, 64, 128))
    assert large.max_connections == 136
    assert large.max_keepalive_connections == 136


def test_parse_args_parses_run_flags_and_rejects_bad_concurrency() -> None:
    args = parse_args(
        [
            "run",
            "--base-url",
            "http://127.0.0.1:8000",
            "--concurrency",
            "1,2,4",
            "--num-requests",
            "6",
            "--prompt-words",
            "32",
            "--max-tokens",
            "16",
            "--warmup",
            "1",
            "--no-gpu-sampler",
        ]
    )
    assert args.command == "run"
    assert args.concurrency_levels == (1, 2, 4)
    assert args.num_requests == 6
    assert args.no_gpu_sampler is True

    with pytest.raises(SystemExit):
        parse_args(["run", "--concurrency", "0,2"])


def test_summarize_run_excludes_warmup_computes_percentiles_and_flags_batching() -> None:
    requests = [
        RequestRecord(
            request_id="warmup-0001",
            concurrency=1,
            is_warmup=True,
            started_at_s=0.0,
            ttft_ms=500.0,
            itl_ms=[100.0],
            total_ms=600.0,
            prompt_tokens=10,
            completion_tokens=2,
            finish_reason="length",
        ),
        RequestRecord(
            request_id="c2-0001",
            concurrency=2,
            is_warmup=False,
            started_at_s=10.0,
            ttft_ms=40.0,
            itl_ms=[15.0, 20.0, 25.0],
            total_ms=100.0,
            prompt_tokens=16,
            completion_tokens=4,
            finish_reason="length",
        ),
        RequestRecord(
            request_id="c2-0002",
            concurrency=2,
            is_warmup=False,
            started_at_s=10.0,
            ttft_ms=60.0,
            itl_ms=[30.0],  # 2 chunks for 4 completion_tokens -> batched!
            total_ms=200.0,
            prompt_tokens=16,
            completion_tokens=4,
            finish_reason="length",
        ),
        RequestRecord(
            request_id="c2-0003",
            concurrency=2,
            is_warmup=False,
            started_at_s=10.1,
            ttft_ms=None,
            itl_ms=[],
            total_ms=50.0,
            prompt_tokens=None,
            completion_tokens=0,
            finish_reason=None,
            error="HTTP 503",
        ),
    ]
    telemetry = [
        TelemetryRecord(
            timestamp_s=10.0,
            concurrency=2,
            gpu=GpuSample(vram_used_mib=13600, vram_total_mib=16376, gpu_util_pct=95.0),
            server_metrics=ServerMetricsSnapshot(
                kv_cache_usage_perc=0.01,
                prefix_cache_hits_total=0.0,
            ),
        ),
        TelemetryRecord(
            timestamp_s=10.2,
            concurrency=2,
            gpu=GpuSample(vram_used_mib=13682, vram_total_mib=16376, gpu_util_pct=100.0),
            server_metrics=ServerMetricsSnapshot(
                kv_cache_usage_perc=0.05,
                prefix_cache_hits_total=0.0,
            ),
        ),
    ]

    summaries = summarize_run(requests, telemetry, step_durations_s={2: 0.2})
    assert len(summaries) == 1
    s = summaries[0]
    assert s.concurrency == 2
    assert s.total_requests == 3
    assert s.failed_requests == 1
    assert s.ttft_p50_ms == pytest.approx(50.0)
    assert s.itl_p50_ms == pytest.approx(22.5)
    assert s.output_tok_per_s == pytest.approx(40.0)  # 8 tokens / 0.2s
    assert s.req_per_s == pytest.approx(10.0)  # 2 ok requests / 0.2s
    assert s.peak_kv_cache_perc == pytest.approx(0.05)
    assert s.peak_vram_used_mib == 13682
    assert s.prefix_cache_hits_delta == pytest.approx(0.0)
    assert s.batched_chunk_requests == 1

    table = format_summary_table(summaries)
    assert "TTFT p50" in table
    assert "KV% peak" in table


async def test_execute_run_end_to_end_with_mock_transport(tmp_path: Path) -> None:
    metrics_text = (FIXTURES / "vllm_metrics_sample.txt").read_text(encoding="utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200)
        if request.url.path == "/v1/models":
            return httpx.Response(200, json=MODELS_JSON)
        if request.url.path == "/metrics":
            return httpx.Response(200, text=metrics_text)
        if request.url.path == "/v1/completions":
            return httpx.Response(200, stream=QuickSseStream())
        return httpx.Response(404)

    args = parse_args(
        [
            "run",
            "--concurrency",
            "1,2",
            "--num-requests",
            "4",
            "--prompt-words",
            "16",
            "--max-tokens",
            "3",
            "--warmup",
            "1",
            "--telemetry-interval",
            "0.01",
            "--output-dir",
            str(tmp_path),
            "--no-gpu-sampler",
        ]
    )

    store, summaries = await execute_run(
        args,
        transport=httpx.MockTransport(handler),
        gpu_sampler=NullGpuSampler(),
    )

    reopened = RunStore.open(store.run_dir)
    manifest = reopened.read_manifest()
    reqs = reopened.read_requests()
    tels = reopened.read_telemetry()

    assert manifest.server.model_id == "Qwen/Qwen2.5-3B-Instruct"
    assert manifest.concurrency_levels == (1, 2)
    assert len([r for r in reqs if r.is_warmup]) == 1
    assert len([r for r in reqs if not r.is_warmup]) == 8
    assert len(tels) >= 2
    assert [s.concurrency for s in summaries] == [1, 2]
    assert all(s.failed_requests == 0 for s in summaries)


async def test_execute_run_fails_cleanly_when_server_unhealthy(tmp_path: Path) -> None:
    args = parse_args(["run", "--output-dir", str(tmp_path), "--no-gpu-sampler"])
    with pytest.raises(RuntimeError, match="not healthy"):
        await execute_run(
            args,
            transport=httpx.MockTransport(lambda _: httpx.Response(503)),
            gpu_sampler=NullGpuSampler(),
        )
