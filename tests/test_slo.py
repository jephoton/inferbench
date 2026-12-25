import json
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest

from inferbench.cli import execute_find_slo, parse_args
from inferbench.metrics import ConcurrencySummary, summarize_run
from inferbench.reporting import build_report
from inferbench.slo import (
    SloSearchConfig,
    SloTargets,
    classify_bottleneck,
    evaluate_step,
    format_slo_markdown,
    search_slo_knee,
    write_slo_result_json,
)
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


def _make_summary(
    *,
    concurrency: int,
    total_requests: int = 8,
    failed_requests: int = 0,
    ttft_p95_ms: float | None = 100.0,
    itl_p95_ms: float | None = 20.0,
    tpot_p95_ms: float | None = 19.0,
    output_tok_per_s: float | None = 120.0,
    req_per_s: float | None = 2.0,
    peak_kv_cache_perc: float | None = 0.20,
    peak_waiting_requests: float | None = 0.0,
    preemptions_delta: float | None = 0.0,
    batched_chunk_requests: int = 0,
) -> ConcurrencySummary:
    return ConcurrencySummary(
        concurrency=concurrency,
        total_requests=total_requests,
        failed_requests=failed_requests,
        ttft_p50_ms=ttft_p95_ms * 0.7 if ttft_p95_ms is not None else None,
        ttft_p95_ms=ttft_p95_ms,
        ttft_p99_ms=ttft_p95_ms,
        itl_p50_ms=itl_p95_ms * 0.8 if itl_p95_ms is not None else None,
        itl_p95_ms=itl_p95_ms,
        itl_p99_ms=itl_p95_ms,
        tpot_p50_ms=tpot_p95_ms,
        tpot_p95_ms=tpot_p95_ms,
        output_tok_per_s=output_tok_per_s,
        req_per_s=req_per_s,
        peak_kv_cache_perc=peak_kv_cache_perc,
        peak_vram_used_mib=13600,
        prefix_cache_hits_delta=0.0,
        batched_chunk_requests=batched_chunk_requests,
        peak_waiting_requests=peak_waiting_requests,
        preemptions_delta=preemptions_delta,
    )


def test_summarize_run_aggregates_waiting_and_preemptions_delta() -> None:
    reqs = [
        RequestRecord(
            request_id="c4-0001",
            concurrency=4,
            is_warmup=False,
            started_at_s=1.0,
            ttft_ms=50.0,
            itl_ms=[15.0, 15.0],
            total_ms=80.0,
            prompt_tokens=10,
            completion_tokens=3,
            finish_reason="length",
        )
    ]
    tels = [
        TelemetryRecord(
            timestamp_s=1.0,
            concurrency=4,
            gpu=GpuSample(vram_used_mib=13600, vram_total_mib=16376, gpu_util_pct=95.0),
            server_metrics=ServerMetricsSnapshot(
                kv_cache_usage_perc=0.5,
                num_requests_waiting=1.0,
                num_preemptions_total=2.0,
            ),
        ),
        TelemetryRecord(
            timestamp_s=1.5,
            concurrency=4,
            gpu=GpuSample(vram_used_mib=13600, vram_total_mib=16376, gpu_util_pct=99.0),
            server_metrics=ServerMetricsSnapshot(
                kv_cache_usage_perc=0.91,
                num_requests_waiting=6.0,
                num_preemptions_total=5.0,
            ),
        ),
    ]
    summaries = summarize_run(reqs, tels, step_durations_s={4: 0.5})
    assert len(summaries) == 1
    assert summaries[0].peak_waiting_requests == pytest.approx(6.0)
    assert summaries[0].preemptions_delta == pytest.approx(3.0)


async def test_galloping_search_converges_on_exact_knee_and_sizes_requests_dynamically() -> None:
    probed: list[tuple[int, int, int]] = []

    async def probe_fn(c: int, num_requests: int, probe_idx: int) -> ConcurrencySummary:
        probed.append((c, num_requests, probe_idx))
        # Knee at C* = 13, fails at C >= 14 due to TTFT prefill queueing
        ttft = 480.0 if c <= 13 else 530.0 + (c - 14) * 40.0
        return _make_summary(
            concurrency=c,
            total_requests=num_requests,
            ttft_p95_ms=ttft,
            itl_p95_ms=22.0,
            output_tok_per_s=45.0 * c,
            req_per_s=0.7 * c,
            peak_kv_cache_perc=0.03 * c,
            peak_waiting_requests=0.0 if c <= 13 else float(c - 12),
        )

    cfg = SloSearchConfig(
        targets=SloTargets(ttft_p95_ms=500.0, itl_p95_ms=50.0, max_error_rate=0.0),
        max_concurrency=32,
        min_requests=8,
        waves=2,
    )
    result = await search_slo_knee(
        probe_fn,
        cfg,
        run_id="test-knee",
        backend="vllm",
        model_id="Qwen/Qwen2.5-3B-Instruct",
    )

    assert result.max_passing_concurrency == 13
    assert result.first_failing_concurrency == 14
    assert result.peak_passing_tok_per_s == pytest.approx(45.0 * 13)
    assert result.peak_passing_req_per_s == pytest.approx(0.7 * 13)
    assert result.diagnosis.primary_bottleneck == "prefill_queueing"

    # Ramp: 1, 2, 4, 8, 16 (fail), then binary search: 12 (pass), 14 (fail), 13 (pass)
    assert [c for c, _, _ in probed] == [1, 2, 4, 8, 16, 12, 14, 13]
    # Dynamic request sizing: N(C) = max(8, 2 * C)
    assert [n for _, n, _ in probed] == [8, 8, 8, 16, 32, 24, 28, 26]


async def test_galloping_search_stops_immediately_when_c1_fails() -> None:
    probed_c: list[int] = []

    async def probe_fn(c: int, num_requests: int, probe_idx: int) -> ConcurrencySummary:
        probed_c.append(c)
        return _make_summary(
            concurrency=c,
            total_requests=num_requests,
            ttft_p95_ms=800.0,
            itl_p95_ms=25.0,
        )

    cfg = SloSearchConfig(
        targets=SloTargets(ttft_p95_ms=500.0, itl_p95_ms=50.0),
        max_concurrency=16,
    )
    result = await search_slo_knee(
        probe_fn, cfg, run_id="c1-fail", backend="vllm", model_id="m"
    )

    assert probed_c == [1]
    assert result.max_passing_concurrency is None
    assert result.first_failing_concurrency == 1
    assert result.peak_passing_tok_per_s is None
    assert result.diagnosis.primary_bottleneck == "prefill_queueing"


async def test_galloping_search_handles_passing_all_the_way_to_max_concurrency() -> None:
    probed_c: list[int] = []

    async def probe_fn(c: int, num_requests: int, probe_idx: int) -> ConcurrencySummary:
        probed_c.append(c)
        return _make_summary(
            concurrency=c,
            total_requests=num_requests,
            ttft_p95_ms=100.0,
            itl_p95_ms=20.0,
            output_tok_per_s=50.0 * c,
        )

    cfg = SloSearchConfig(
        targets=SloTargets(ttft_p95_ms=500.0, itl_p95_ms=50.0),
        max_concurrency=10,  # non-power-of-two cap
    )
    result = await search_slo_knee(
        probe_fn, cfg, run_id="all-pass", backend="vllm", model_id="m"
    )

    assert probed_c == [1, 2, 4, 8, 10]
    assert result.max_passing_concurrency == 10
    assert result.first_failing_concurrency is None
    assert result.peak_passing_tok_per_s == pytest.approx(500.0)
    assert result.diagnosis.primary_bottleneck == "none_within_limit"


async def test_confirm_retries_recovers_from_single_flaky_probe() -> None:
    attempts_at_c4 = 0

    async def probe_fn(c: int, num_requests: int, probe_idx: int) -> ConcurrencySummary:
        nonlocal attempts_at_c4
        if c == 4:
            attempts_at_c4 += 1
            # First attempt at C=4 spikes spuriously; confirmation retry passes
            if attempts_at_c4 == 1:
                return _make_summary(concurrency=c, total_requests=num_requests, ttft_p95_ms=700.0)
        return _make_summary(
            concurrency=c,
            total_requests=num_requests,
            ttft_p95_ms=120.0 if c <= 4 else 650.0,
            itl_p95_ms=20.0,
        )

    cfg = SloSearchConfig(
        targets=SloTargets(ttft_p95_ms=500.0, itl_p95_ms=50.0),
        max_concurrency=8,
        confirm_retries=1,
    )
    result = await search_slo_knee(
        probe_fn, cfg, run_id="retry-ok", backend="vllm", model_id="m"
    )

    assert attempts_at_c4 == 2
    assert result.max_passing_concurrency == 4
    assert result.first_failing_concurrency == 5


def test_bottleneck_classifier_covers_all_branches_and_degrades_cleanly() -> None:
    targets = SloTargets(ttft_p95_ms=500.0, itl_p95_ms=50.0, max_error_rate=0.0)
    base = evaluate_step(_make_summary(concurrency=4, ttft_p95_ms=200.0, itl_p95_ms=20.0), targets)

    # 1. error_spike takes top priority even if KV/latency also spiked
    err_eval = evaluate_step(
        _make_summary(
            concurrency=8,
            failed_requests=2,
            ttft_p95_ms=900.0,
            peak_kv_cache_perc=0.95,
            preemptions_delta=3.0,
        ),
        targets,
    )
    diag_err = classify_bottleneck(err_eval, base, targets=targets)
    assert diag_err.primary_bottleneck == "error_spike"
    assert "kv_cache_saturation" in diag_err.contributing_factors

    # 2a. kv_cache_saturation via preemptions_delta > 0
    kv_preempt = evaluate_step(
        _make_summary(
            concurrency=8,
            ttft_p95_ms=650.0,
            peak_kv_cache_perc=0.70,
            preemptions_delta=2.0,
        ),
        targets,
    )
    diag_kv1 = classify_bottleneck(kv_preempt, base, targets=targets)
    assert diag_kv1.primary_bottleneck == "kv_cache_saturation"
    assert diag_kv1.telemetry_limitations == ()

    # 2b. kv_cache_saturation via peak_kv_cache_perc >= 0.85
    kv_fill = evaluate_step(
        _make_summary(
            concurrency=8,
            itl_p95_ms=80.0,
            peak_kv_cache_perc=0.89,
            preemptions_delta=0.0,
        ),
        targets,
    )
    diag_kv2 = classify_bottleneck(kv_fill, base, targets=targets)
    assert diag_kv2.primary_bottleneck == "kv_cache_saturation"

    # 3. prefill_queueing (TTFT breached, ITL OK)
    prefill_eval = evaluate_step(
        _make_summary(
            concurrency=8,
            ttft_p95_ms=650.0,
            itl_p95_ms=30.0,
            peak_kv_cache_perc=0.40,
            peak_waiting_requests=4.0,
        ),
        targets,
    )
    diag_prefill = classify_bottleneck(prefill_eval, base, targets=targets)
    assert diag_prefill.primary_bottleneck == "prefill_queueing"

    # 4. decode_bandwidth (ITL breached, TTFT OK)
    decode_eval = evaluate_step(
        _make_summary(concurrency=8, ttft_p95_ms=250.0, itl_p95_ms=65.0, peak_kv_cache_perc=0.35),
        targets,
    )
    diag_decode = classify_bottleneck(decode_eval, base, targets=targets)
    assert diag_decode.primary_bottleneck == "decode_bandwidth"

    # 5. mixed_saturation (both TTFT and ITL breached, KV healthy)
    mixed_eval = evaluate_step(
        _make_summary(concurrency=8, ttft_p95_ms=650.0, itl_p95_ms=65.0, peak_kv_cache_perc=0.35),
        targets,
    )
    diag_mixed = classify_bottleneck(mixed_eval, base, targets=targets)
    assert diag_mixed.primary_bottleneck == "mixed_saturation"
    assert "prefill_queueing" in diag_mixed.contributing_factors
    assert "decode_bandwidth" in diag_mixed.contributing_factors

    # 6. Graceful degradation when server KV/waiting metrics are None (e.g. llama-cpp or remote)
    partial_eval = evaluate_step(
        _make_summary(
            concurrency=8,
            ttft_p95_ms=650.0,
            itl_p95_ms=28.0,
            peak_kv_cache_perc=None,
            preemptions_delta=None,
            peak_waiting_requests=None,
        ),
        targets,
    )
    diag_partial = classify_bottleneck(partial_eval, base, targets=targets)
    assert diag_partial.primary_bottleneck == "prefill_queueing"
    joined_lims = "\n".join(diag_partial.telemetry_limitations)
    assert "kv_cache_usage_perc" in joined_lims
    assert "preemptions" in joined_lims
    assert "num_requests_waiting" in joined_lims


def test_evaluate_step_supports_tpot_decode_metric() -> None:
    # Raw ITL p95 is high (70ms due to batching), but TPOT p95 is 22ms
    s = _make_summary(
        concurrency=4,
        ttft_p95_ms=150.0,
        itl_p95_ms=70.0,
        tpot_p95_ms=22.0,
        batched_chunk_requests=4,
    )
    itl_eval = evaluate_step(
        s, SloTargets(ttft_p95_ms=500.0, itl_p95_ms=50.0, decode_metric="itl")
    )
    tpot_eval = evaluate_step(
        s, SloTargets(ttft_p95_ms=500.0, itl_p95_ms=50.0, decode_metric="tpot")
    )
    assert itl_eval.passed is False
    assert "itl_p95_ms" in itl_eval.violated_slos
    assert tpot_eval.passed is True


class FastSseStream(httpx.AsyncByteStream):
    async def __aiter__(self) -> AsyncIterator[bytes]:
        for idx, tok in enumerate(["a", "b", "c"]):
            finish = "length" if idx == 2 else None
            chunk = {"choices": [{"text": tok, "finish_reason": finish}]}
            yield f"data: {json.dumps(chunk)}\n\n".encode()
        usage = {
            "choices": [],
            "usage": {"prompt_tokens": 8, "completion_tokens": 3, "total_tokens": 11},
        }
        yield f"data: {json.dumps(usage)}\n\n".encode()
        yield b"data: [DONE]\n\n"


async def test_cli_execute_find_slo_writes_run_store_and_slo_result_json(tmp_path: Path) -> None:
    metrics_text = (FIXTURES / "vllm_metrics_sample.txt").read_text(encoding="utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200)
        if request.url.path == "/v1/models":
            return httpx.Response(200, json=MODELS_JSON)
        if request.url.path == "/metrics":
            return httpx.Response(200, text=metrics_text)
        if request.url.path == "/v1/completions":
            return httpx.Response(200, stream=FastSseStream())
        return httpx.Response(404)

    args = parse_args(
        [
            "find-slo",
            "--backend",
            "vllm",
            "--slo-ttft-p95",
            "500",
            "--slo-itl-p95",
            "50",
            "--max-concurrency",
            "4",
            "--min-requests",
            "4",
            "--waves",
            "1",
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
    assert args.command == "find-slo"

    store, slo_result = await execute_find_slo(
        args,
        transport=httpx.MockTransport(handler),
        gpu_sampler=NullGpuSampler(),
    )

    slo_path = store.run_dir / "slo_result.json"
    summary_path = store.run_dir / "summary.json"
    assert slo_path.is_file()
    assert summary_path.is_file()

    # Path-free JSON serialization
    raw_slo = slo_path.read_text(encoding="utf-8")
    assert str(tmp_path) not in raw_slo
    parsed = json.loads(raw_slo)
    assert parsed["max_passing_concurrency"] == 4
    assert parsed["first_failing_concurrency"] is None
    assert parsed["diagnosis"]["primary_bottleneck"] == "none_within_limit"

    # RunStore remains fully rebuildable via inferbench report
    rebuilt = build_report(store.run_dir)
    assert [s.concurrency for s in rebuilt.summaries] == [1, 2, 4]
    reopened = RunStore.open(store.run_dir)
    assert reopened.read_manifest().concurrency_levels == (1, 2, 4)

    md = format_slo_markdown(slo_result)
    assert "C*" in md
    assert "none_within_limit" in md

    # write_slo_result_json stays idempotent
    p2 = write_slo_result_json(store.run_dir, slo_result)
    assert p2.read_text(encoding="utf-8") == raw_slo


def test_shared_cross_language_slo_parity_fixture() -> None:
    fixture = json.loads((FIXTURES / "slo_parity_cases.json").read_text(encoding="utf-8"))
    for case in fixture["cases"]:
        t = case["targets"]
        targets = SloTargets(
            ttft_p95_ms=t["ttft_p95_ms"],
            itl_p95_ms=t["itl_p95_ms"],
            max_error_rate=t["max_error_rate"],
            decode_metric=t["decode_metric"],
        )
        base_ev = (
            evaluate_step(_make_summary(**case["baseline"]), targets)
            if case["baseline"] is not None
            else None
        )
        fail_ev = evaluate_step(_make_summary(**case["failing"]), targets)
        assert fail_ev.passed is False, case["name"]
        diag = classify_bottleneck(
            fail_ev,
            base_ev,
            targets=targets,
            kv_saturation_threshold=case["kv_saturation_threshold"],
        )
        assert diag.primary_bottleneck == case["expected_bottleneck"], case["name"]
        assert list(diag.contributing_factors) == case["expected_factors"], case["name"]
        assert len(diag.telemetry_limitations) == case["expected_limitations_count"], case["name"]
