"""Periodic background telemetry sampler loop (ADR 0002)."""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Callable

import httpx

from inferbench.adapters.base import BackendAdapter
from inferbench.storage.run_store import RunStore, TelemetryRecord
from inferbench.telemetry.gpu import GpuSampler

ClockFn = Callable[[], float]


class TelemetryLoop:
    """Polls backend /metrics and optional local GpuSampler during a concurrency step."""

    def __init__(
        self,
        *,
        client: httpx.AsyncClient,
        adapter: BackendAdapter,
        gpu_sampler: GpuSampler,
        store: RunStore,
        interval_s: float = 0.25,
        clock: ClockFn = time.perf_counter,
    ) -> None:
        if interval_s <= 0.0:
            raise ValueError("interval_s must be > 0")
        self._client = client
        self._adapter = adapter
        self._gpu_sampler = gpu_sampler
        self._store = store
        self._interval_s = interval_s
        self._clock = clock
        self._task: asyncio.Task[None] | None = None
        self._stop_event: asyncio.Event | None = None
        self._active_concurrency: int | None = None

    @property
    def is_running(self) -> bool:
        return self._task is not None and not self._task.done()

    async def start(self, concurrency: int) -> None:
        """Capture an initial sample and start periodic sampling for `concurrency`."""
        if self.is_running:
            await self.stop()
        self._active_concurrency = concurrency
        await self._sample_once(concurrency)
        self._stop_event = asyncio.Event()
        self._task = asyncio.create_task(self._poll(concurrency))

    async def stop(self) -> None:
        """Stop sampling cleanly and record a final sample; safe to call repeatedly."""
        if self._stop_event is not None:
            self._stop_event.set()
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        if self._active_concurrency is not None:
            concurrency = self._active_concurrency
            self._active_concurrency = None
            with contextlib.suppress(Exception):
                await self._sample_once(concurrency)

    async def _sample_once(self, concurrency: int) -> None:
        # Run synchronous nvidia-smi subprocess in a worker thread so it never
        # blocks the asyncio event loop or injects ITL jitter into SSE streams.
        server_metrics, gpu_sample = await asyncio.gather(
            self._adapter.scrape_metrics(self._client),
            asyncio.to_thread(self._gpu_sampler.sample),
        )
        record = TelemetryRecord(
            timestamp_s=self._clock(),
            concurrency=concurrency,
            gpu=gpu_sample,
            server_metrics=server_metrics,
        )
        self._store.append_telemetry(record)

    async def _poll(self, concurrency: int) -> None:
        assert self._stop_event is not None
        while not self._stop_event.is_set():
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self._interval_s)
            except TimeoutError:
                await self._sample_once(concurrency)
