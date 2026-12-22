import asyncio
from pathlib import Path

import httpx
import pytest

from inferbench.adapters.vllm import VllmAdapter
from inferbench.storage.run_store import RunStore
from inferbench.telemetry.gpu import NullGpuSampler
from inferbench.telemetry.loop import TelemetryLoop
from inferbench.types import GpuSample

FIXTURES = Path(__file__).parent / "fixtures"


class StaticGpuSampler:
    def __init__(self, sample: GpuSample | None) -> None:
        self._sample = sample

    def sample(self) -> GpuSample | None:
        return self._sample


async def test_telemetry_loop_tags_concurrency_and_stops_cleanly(tmp_path: Path) -> None:
    metrics_text = (FIXTURES / "vllm_metrics_sample.txt").read_text(encoding="utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/metrics":
            return httpx.Response(200, text=metrics_text)
        return httpx.Response(404)

    store = RunStore.create(tmp_path)
    adapter = VllmAdapter(base_url="http://127.0.0.1:8000")
    gpu = StaticGpuSampler(GpuSample(vram_used_mib=13682, vram_total_mib=16376, gpu_util_pct=99.0))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        loop = TelemetryLoop(
            client=client,
            adapter=adapter,
            gpu_sampler=gpu,
            store=store,
            interval_s=0.01,
        )
        await loop.start(concurrency=4)
        await asyncio.sleep(0.035)
        await loop.stop()

    samples = store.read_telemetry()
    assert len(samples) >= 2
    assert all(s.concurrency == 4 for s in samples)
    assert all(s.gpu is not None and s.gpu.vram_used_mib == 13682 for s in samples)
    assert all(
        s.server_metrics is not None and s.server_metrics.num_requests_running == 4.0
        for s in samples
    )


async def test_telemetry_loop_degrades_gracefully_with_none_metrics_and_gpu(
    tmp_path: Path,
) -> None:
    store = RunStore.create(tmp_path)
    adapter = VllmAdapter(base_url="http://127.0.0.1:8000")

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(404))
    ) as client:
        loop = TelemetryLoop(
            client=client,
            adapter=adapter,
            gpu_sampler=NullGpuSampler(),
            store=store,
            interval_s=0.01,
        )
        await loop.start(concurrency=2)
        await asyncio.sleep(0.025)
        await loop.stop()

    samples = store.read_telemetry()
    assert len(samples) >= 1
    assert all(s.concurrency == 2 for s in samples)
    assert all(s.gpu is None and s.server_metrics is None for s in samples)


async def test_telemetry_loop_cancels_cleanly_on_sweep_exception(tmp_path: Path) -> None:
    store = RunStore.create(tmp_path)
    adapter = VllmAdapter(base_url="http://127.0.0.1:8000")

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(404))
    ) as client:
        loop = TelemetryLoop(
            client=client,
            adapter=adapter,
            gpu_sampler=NullGpuSampler(),
            store=store,
            interval_s=0.01,
        )
        with pytest.raises(RuntimeError, match="boom"):
            await loop.start(concurrency=8)
            try:
                await asyncio.sleep(0.02)
                raise RuntimeError("boom")
            finally:
                await loop.stop()

        assert loop.is_running is False
        # Stopping twice must be a safe no-op.
        await loop.stop()


def test_telemetry_loop_rejects_non_positive_interval(tmp_path: Path) -> None:
    store = RunStore.create(tmp_path)
    adapter = VllmAdapter(base_url="http://127.0.0.1:8000")
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200)))
    with pytest.raises(ValueError, match="interval_s"):
        TelemetryLoop(
            client=client,
            adapter=adapter,
            gpu_sampler=NullGpuSampler(),
            store=store,
            interval_s=0.0,
        )
