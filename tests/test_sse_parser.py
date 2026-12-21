import json
from collections.abc import AsyncIterator

import httpx
import pytest

from inferbench.adapters.vllm import VllmAdapter
from inferbench.harness.sse import stream_completion
from inferbench.types import InferenceRequestSpec


class FakeClock:
    """Deterministic monotonic clock returning preset timestamps (seconds)."""

    def __init__(self, times_s: list[float]) -> None:
        self._times = iter(times_s)
        self._last = times_s[-1]

    def __call__(self) -> float:
        try:
            self._last = next(self._times)
        except StopIteration:
            pass
        return self._last


class AsyncChunkStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            yield chunk


def sse_event(obj: dict | str) -> bytes:
    payload = obj if isinstance(obj, str) else json.dumps(obj)
    return f"data: {payload}\n\n".encode()


async def test_stream_completion_extracts_exact_ttft_itl_and_skips_usage_chunk() -> None:
    """Replays #1 vLLM SSE structure: 3 tokens, trailing empty-choices usage chunk, [DONE]."""
    chunks = [
        sse_event({"choices": [{"text": " Key", "finish_reason": None}], "usage": None}),
        sse_event({"choices": [{"text": "-", "finish_reason": None}], "usage": None}),
        sse_event({"choices": [{"text": "Value", "finish_reason": "length"}], "usage": None}),
        # Trailing usage-only chunk (~0.12 ms after last token in #1): MUST NOT count as ITL!
        sse_event(
            {
                "choices": [],
                "usage": {"prompt_tokens": 13, "completion_tokens": 3, "total_tokens": 16},
            }
        ),
        sse_event("[DONE]"),
    ]
    # Timestamps (seconds):
    # start=10.000, tok1=10.046 (TTFT=46ms), tok2=10.062 (ITL=16ms), tok3=10.079 (ITL=17ms),
    # end=10.0792 (total=79.2ms). Notice clock is NOT consumed by usage chunk or [DONE] for ITL.
    clock = FakeClock([10.000, 10.046, 10.062, 10.079, 10.0792])

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=AsyncChunkStream(chunks),
        )

    adapter = VllmAdapter(base_url="http://127.0.0.1:8000")
    spec = InferenceRequestSpec(model="Qwen/Qwen2.5-3B-Instruct", prompt="test", max_tokens=3)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        rec = await stream_completion(
            client=client,
            adapter=adapter,
            spec=spec,
            request_id="req-0001",
            concurrency=1,
            is_warmup=False,
            clock=clock,
        )

    assert rec.error is None
    assert rec.request_id == "req-0001"
    assert rec.concurrency == 1
    assert rec.is_warmup is False
    assert rec.ttft_ms == pytest.approx(46.0)
    assert len(rec.itl_ms) == 2
    assert rec.itl_ms == pytest.approx([16.0, 17.0])
    assert rec.total_ms == pytest.approx(79.2)
    assert rec.prompt_tokens == 13
    assert rec.completion_tokens == 3
    assert rec.finish_reason == "length"


async def test_stream_completion_skips_empty_text_deltas_and_falls_back_when_no_usage() -> None:
    chunks = [
        sse_event({"choices": [{"text": "", "finish_reason": None}]}),
        sse_event({"choices": [{"text": "only", "finish_reason": "stop"}]}),
        sse_event("[DONE]"),
    ]
    clock = FakeClock([1.000, 1.030, 1.031])

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=AsyncChunkStream(chunks))

    adapter = VllmAdapter(base_url="http://127.0.0.1:8000")
    spec = InferenceRequestSpec(model="Qwen/Qwen2.5-3B-Instruct", prompt="hi", max_tokens=1)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        rec = await stream_completion(
            client=client,
            adapter=adapter,
            spec=spec,
            request_id="req-0002",
            concurrency=1,
            is_warmup=False,
            clock=clock,
        )

    assert rec.error is None
    assert rec.ttft_ms == pytest.approx(30.0)
    assert rec.itl_ms == []
    assert rec.prompt_tokens is None
    assert rec.completion_tokens == 1
    assert rec.finish_reason == "stop"


async def test_stream_completion_records_http_error_without_raising() -> None:
    clock = FakeClock([5.000, 5.012])

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="overloaded")

    adapter = VllmAdapter(base_url="http://127.0.0.1:8000")
    spec = InferenceRequestSpec(model="Qwen/Qwen2.5-3B-Instruct", prompt="hi", max_tokens=8)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        rec = await stream_completion(
            client=client,
            adapter=adapter,
            spec=spec,
            request_id="req-err",
            concurrency=4,
            is_warmup=False,
            clock=clock,
        )

    assert rec.error == "HTTP 503"
    assert rec.ttft_ms is None
    assert rec.itl_ms == []
    assert rec.completion_tokens == 0
    assert rec.total_ms == pytest.approx(12.0)


async def test_stream_completion_preserves_partial_timings_on_midstream_timeout() -> None:
    class FailingStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield sse_event({"choices": [{"text": "first", "finish_reason": None}]})
            raise httpx.ReadTimeout("timed out mid-stream")

    clock = FakeClock([2.000, 2.040, 12.040])

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=FailingStream())

    adapter = VllmAdapter(base_url="http://127.0.0.1:8000")
    spec = InferenceRequestSpec(model="Qwen/Qwen2.5-3B-Instruct", prompt="hi", max_tokens=8)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        rec = await stream_completion(
            client=client,
            adapter=adapter,
            spec=spec,
            request_id="req-timeout",
            concurrency=2,
            is_warmup=False,
            clock=clock,
        )

    assert rec.error is not None
    assert "ReadTimeout" in rec.error
    assert rec.ttft_ms == pytest.approx(40.0)
    assert rec.completion_tokens == 1
    assert rec.total_ms == pytest.approx(10040.0)
