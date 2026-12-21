import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path

import httpx

from inferbench.adapters.vllm import VllmAdapter
from inferbench.harness.runner import SweepConfig, run_sweep
from inferbench.storage.run_store import RunStore
from inferbench.workload import WorkloadConfig


class DelayedSseStream(httpx.AsyncByteStream):
    def __init__(self, tokens: list[str], delay_s: float, on_finish) -> None:
        self._tokens = tokens
        self._delay_s = delay_s
        self._on_finish = on_finish
        self._closed = False

    def _mark_done(self) -> None:
        if not self._closed:
            self._closed = True
            self._on_finish()

    async def __aiter__(self) -> AsyncIterator[bytes]:
        try:
            for i, tok in enumerate(self._tokens):
                await asyncio.sleep(self._delay_s)
                finish = "length" if i == len(self._tokens) - 1 else None
                chunk = {"choices": [{"text": tok, "finish_reason": finish}]}
                yield f"data: {json.dumps(chunk)}\n\n".encode()
            usage = {
                "choices": [],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": len(self._tokens),
                    "total_tokens": 10 + len(self._tokens),
                },
            }
            yield f"data: {json.dumps(usage)}\n\n".encode()
            yield b"data: [DONE]\n\n"
        finally:
            self._mark_done()

    async def aclose(self) -> None:
        self._mark_done()


async def test_run_sweep_enforces_closed_loop_concurrency_and_warmup_and_hooks(
    tmp_path: Path,
) -> None:
    in_flight = 0
    max_in_flight_by_step: dict[int, int] = {}
    current_step = 0
    hook_events: list[tuple[str, int]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal in_flight
        in_flight += 1
        if current_step > 0:
            prev = max_in_flight_by_step.get(current_step, 0)
            max_in_flight_by_step[current_step] = max(prev, in_flight)

        def done() -> None:
            nonlocal in_flight
            in_flight -= 1

        return httpx.Response(
            200,
            stream=DelayedSseStream(["a", "b", "c"], delay_s=0.01, on_finish=done),
        )

    async def on_start(c: int) -> None:
        nonlocal current_step
        current_step = c
        hook_events.append(("start", c))

    async def on_end(c: int) -> None:
        nonlocal current_step
        hook_events.append(("end", c))
        current_step = 0

    store = RunStore.create(tmp_path)
    adapter = VllmAdapter(base_url="http://127.0.0.1:8000")
    cfg = SweepConfig(
        workload=WorkloadConfig(
            model="Qwen/Qwen2.5-3B-Instruct",
            seed=42,
            num_requests=9,
            prompt_words=16,
            max_tokens=3,
        ),
        concurrency_levels=(1, 3),
        warmup_requests=2,
        timeout_s=5.0,
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await run_sweep(
            client=client,
            adapter=adapter,
            store=store,
            config=cfg,
            on_step_start=on_start,
            on_step_end=on_end,
        )

    assert max_in_flight_by_step[1] == 1
    assert max_in_flight_by_step[3] == 3
    assert hook_events == [("start", 1), ("end", 1), ("start", 3), ("end", 3)]

    records = store.read_requests()
    warmup_recs = [r for r in records if r.is_warmup]
    measured_recs = [r for r in records if not r.is_warmup]

    assert len(warmup_recs) == 2
    assert len(measured_recs) == 18  # 9 requests at C=1 + 9 requests at C=3
    assert len([r for r in measured_recs if r.concurrency == 1]) == 9
    assert len([r for r in measured_recs if r.concurrency == 3]) == 9
    assert all(r.error is None for r in records)
    assert all(r.completion_tokens == 3 for r in records)
    assert result.total_requests == 18
    assert result.failed_requests == 0


async def test_run_sweep_continues_after_injected_errors_and_timeouts(tmp_path: Path) -> None:
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            return httpx.Response(500, text="internal error")
        if call_count == 4:
            raise httpx.ReadTimeout("simulated timeout", request=request)
        return httpx.Response(
            200,
            stream=DelayedSseStream(["ok", "!"], delay_s=0.002, on_finish=lambda: None),
        )

    store = RunStore.create(tmp_path)
    adapter = VllmAdapter(base_url="http://127.0.0.1:8000")
    cfg = SweepConfig(
        workload=WorkloadConfig(
            model="Qwen/Qwen2.5-3B-Instruct",
            seed=11,
            num_requests=6,
            prompt_words=16,
            max_tokens=2,
        ),
        concurrency_levels=(2,),
        warmup_requests=0,
        timeout_s=5.0,
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await run_sweep(client=client, adapter=adapter, store=store, config=cfg)

    records = store.read_requests()
    assert len(records) == 6
    errors = [r.error for r in records if r.error is not None]
    assert len(errors) == 2
    assert any("HTTP 500" in e for e in errors)
    assert any("ReadTimeout" in e for e in errors)
    assert result.total_requests == 6
    assert result.failed_requests == 2
