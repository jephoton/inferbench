import json
from collections.abc import AsyncIterator
from pathlib import Path

import httpx

from inferbench.adapters.base import BackendAdapter
from inferbench.adapters.llama_cpp import LlamaCppAdapter
from inferbench.cli import execute_run, parse_args
from inferbench.storage.run_store import RunStore
from inferbench.telemetry.gpu import NullGpuSampler
from inferbench.types import InferenceRequestSpec

FIXTURES = Path(__file__).parent / "fixtures"

LLAMA_MODELS_FIXTURE = {
    "object": "list",
    "data": [
        {
            "id": "Qwen/Qwen2.5-3B-Instruct",
            "object": "model",
            "owned_by": "llamacpp",
            "meta": {
                "vocab_type": 2,
                "n_vocab": 151936,
                "n_ctx": 4096,
                "n_ctx_train": 32768,
                "ftype": "F16",
            },
        }
    ],
}


class LlamaServerSseStream(httpx.AsyncByteStream):
    """Replays real llama-server b13656 SSE layout (trailing empty-text usage chunk)."""

    def __init__(self, *, include_usage: bool = True, batch_two: bool = False) -> None:
        self._include_usage = include_usage
        self._batch_two = batch_two

    async def __aiter__(self) -> AsyncIterator[bytes]:
        tokens = ["one two", "three four"] if self._batch_two else ["one", "two", "three", "four"]
        for tok in tokens:
            chunk = {"choices": [{"text": tok, "index": 0, "finish_reason": None}]}
            yield f"data: {json.dumps(chunk)}\n\n".encode()
        tail: dict[str, object] = {
            "choices": [{"text": "", "index": 0, "finish_reason": "length"}],
        }
        if self._include_usage:
            tail["usage"] = {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16}
        yield f"data: {json.dumps(tail)}\n\n".encode()
        yield b"data: [DONE]\n\n"


def test_llama_cpp_adapter_conforms_to_backend_adapter_protocol() -> None:
    adapter = LlamaCppAdapter(base_url="http://127.0.0.1:8081")
    assert isinstance(adapter, BackendAdapter)
    assert adapter.name == "llama-cpp"


async def test_llama_cpp_adapter_works_without_client_base_url() -> None:
    adapter = LlamaCppAdapter(base_url="http://127.0.0.1:8081")
    metrics_text = (FIXTURES / "llama_cpp_metrics_sample.txt").read_text(encoding="utf-8")
    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/v1/models":
            return httpx.Response(200, json=LLAMA_MODELS_FIXTURE)
        if request.url.path == "/metrics":
            return httpx.Response(200, text=metrics_text)
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        assert await adapter.health_check(client) is True
        meta = await adapter.server_metadata(client)
        assert meta.backend == "llama-cpp"
        assert meta.model_id == "Qwen/Qwen2.5-3B-Instruct"
        assert meta.max_model_len == 4096
        assert meta.owned_by == "llamacpp"

        snap = await adapter.scrape_metrics(client)
        assert snap is not None
        assert snap.kv_cache_usage_perc is None
        assert snap.num_requests_running == 4.0
        assert snap.num_requests_waiting == 2.0
        assert snap.num_requests_waiting_deferred == 2.0
        assert snap.num_preemptions_total == 1.0
        assert snap.prefix_cache_queries_total == 128.0
        assert snap.prefix_cache_hits_total == 0.0

    prepared = adapter.build_request(
        InferenceRequestSpec(model="Qwen/Qwen2.5-3B-Instruct", prompt="hi", max_tokens=16, seed=7)
    )
    assert prepared.url == "http://127.0.0.1:8081/v1/completions"
    assert prepared.payload["ignore_eos"] is True
    assert prepared.payload["seed"] == 7
    assert seen_urls == [
        "http://127.0.0.1:8081/health",
        "http://127.0.0.1:8081/v1/models",
        "http://127.0.0.1:8081/metrics",
    ]


async def test_llama_cpp_health_and_metrics_degrade_gracefully() -> None:
    adapter = LlamaCppAdapter(base_url="http://127.0.0.1:8081")

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(503))
    ) as client:
        assert await adapter.health_check(client) is False
        assert await adapter.scrape_metrics(client) is None

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(501))
    ) as client:
        assert await adapter.scrape_metrics(client) is None

    def fail_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(fail_handler)) as client:
        assert await adapter.health_check(client) is False
        assert await adapter.scrape_metrics(client) is None


async def test_llama_cpp_runs_end_to_end_through_execute_run_without_harness_changes(
    tmp_path: Path,
) -> None:
    metrics_text = (FIXTURES / "llama_cpp_metrics_sample.txt").read_text(encoding="utf-8")
    req_idx = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal req_idx
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/v1/models":
            return httpx.Response(200, json=LLAMA_MODELS_FIXTURE)
        if request.url.path == "/metrics":
            return httpx.Response(200, text=metrics_text)
        if request.url.path == "/v1/completions":
            req_idx += 1
            # Exercise both no-usage fallback and batched-chunk detection cleanly.
            if req_idx == 2:
                return httpx.Response(200, stream=LlamaServerSseStream(include_usage=False))
            if req_idx == 3:
                return httpx.Response(200, stream=LlamaServerSseStream(batch_two=True))
            return httpx.Response(200, stream=LlamaServerSseStream())
        return httpx.Response(404)

    args = parse_args(
        [
            "run",
            "--backend",
            "llama-cpp",
            "--base-url",
            "http://127.0.0.1:8081",
            "--concurrency",
            "1,2",
            "--num-requests",
            "3",
            "--prompt-words",
            "16",
            "--max-tokens",
            "4",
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
    assert reopened.read_manifest().server.backend == "llama-cpp"
    assert [s.concurrency for s in summaries] == [1, 2]
    assert all(s.failed_requests == 0 for s in summaries)
    # Request #3 (the 2nd measured request at C=1) had batched chunks -> flagged!
    assert summaries[0].batched_chunk_requests == 1
    assert all(r.completion_tokens == 4 for r in reopened.read_requests())
