"""Closed-loop fixed-concurrency sweep runner (ADR 0003)."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace

import httpx

from inferbench.adapters.base import BackendAdapter
from inferbench.harness.sse import ClockFn, stream_completion
from inferbench.storage.run_store import RequestRecord, RunStore
from inferbench.types import InferenceRequestSpec
from inferbench.workload import WorkloadConfig, generate_workload

StepHook = Callable[[int], Awaitable[None]]


@dataclass(frozen=True, slots=True)
class SweepConfig:
    """Parameters governing a closed-loop concurrency sweep."""

    workload: WorkloadConfig
    concurrency_levels: tuple[int, ...] = (1, 2, 4)
    warmup_requests: int = 2
    timeout_s: float = 120.0

    def __post_init__(self) -> None:
        if not self.concurrency_levels:
            raise ValueError("concurrency_levels must be non-empty")
        if any(c < 1 for c in self.concurrency_levels):
            raise ValueError("all concurrency_levels must be >= 1")
        if self.warmup_requests < 0:
            raise ValueError("warmup_requests must be >= 0")
        if self.timeout_s <= 0.0:
            raise ValueError("timeout_s must be > 0")


@dataclass(frozen=True, slots=True)
class SweepResult:
    """High-level execution counts and wall durations for a completed sweep."""

    total_requests: int
    failed_requests: int
    warmup_requests: int
    step_durations_s: dict[int, float]


async def _run_closed_loop_step(
    *,
    client: httpx.AsyncClient,
    adapter: BackendAdapter,
    store: RunStore,
    specs: list[InferenceRequestSpec],
    concurrency: int,
    prefix_tag: str,
    is_warmup: bool,
    timeout_s: float,
    clock: ClockFn,
) -> list[RequestRecord]:
    queue: asyncio.Queue[tuple[str, InferenceRequestSpec]] = asyncio.Queue()
    for idx, spec in enumerate(specs, start=1):
        queue.put_nowait((f"{prefix_tag}-{idx:04d}", spec))

    records: list[RequestRecord] = []

    async def worker() -> None:
        while True:
            try:
                request_id, spec = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            try:
                rec = await stream_completion(
                    client=client,
                    adapter=adapter,
                    spec=spec,
                    request_id=request_id,
                    concurrency=concurrency,
                    is_warmup=is_warmup,
                    timeout_s=timeout_s,
                    clock=clock,
                )
                store.append_request(rec)
                records.append(rec)
            finally:
                queue.task_done()

    worker_count = min(concurrency, len(specs))
    await asyncio.gather(*(worker() for _ in range(worker_count)))
    return records


async def run_sweep(
    *,
    client: httpx.AsyncClient,
    adapter: BackendAdapter,
    store: RunStore,
    config: SweepConfig,
    on_step_start: StepHook | None = None,
    on_step_end: StepHook | None = None,
    clock: ClockFn = time.perf_counter,
) -> SweepResult:
    """Run one-time pre-sweep warmup followed by closed-loop concurrency steps."""
    if config.warmup_requests > 0:
        warmup_cfg = replace(config.workload, num_requests=config.warmup_requests)
        warmup_specs = generate_workload(warmup_cfg, prefix_tag="warmup")
        await _run_closed_loop_step(
            client=client,
            adapter=adapter,
            store=store,
            specs=warmup_specs,
            concurrency=1,
            prefix_tag="warmup",
            is_warmup=True,
            timeout_s=config.timeout_s,
            clock=clock,
        )

    total_requests = 0
    failed_requests = 0
    step_durations_s: dict[int, float] = {}

    for concurrency in config.concurrency_levels:
        tag = f"c{concurrency}"
        specs = generate_workload(config.workload, prefix_tag=tag)

        if on_step_start is not None:
            await on_step_start(concurrency)
        step_t0 = clock()
        try:
            records = await _run_closed_loop_step(
                client=client,
                adapter=adapter,
                store=store,
                specs=specs,
                concurrency=concurrency,
                prefix_tag=tag,
                is_warmup=False,
                timeout_s=config.timeout_s,
                clock=clock,
            )
        finally:
            step_durations_s[concurrency] = clock() - step_t0
            if on_step_end is not None:
                await on_step_end(concurrency)

        total_requests += len(records)
        failed_requests += sum(1 for r in records if r.error is not None)

    return SweepResult(
        total_requests=total_requests,
        failed_requests=failed_requests,
        warmup_requests=config.warmup_requests,
        step_durations_s=step_durations_s,
    )
