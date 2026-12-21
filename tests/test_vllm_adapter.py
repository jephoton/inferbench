from pathlib import Path

import httpx
import pytest

from inferbench.adapters.base import BackendAdapter
from inferbench.adapters.vllm import VllmAdapter
from inferbench.types import InferenceRequestSpec

FIXTURES = Path(__file__).parent / "fixtures"

MODELS_RESPONSE_FIXTURE = {
    "object": "list",
    "data": [
        {
            "id": "Qwen/Qwen2.5-3B-Instruct",
            "object": "model",
            "created": 1797756670,
            "owned_by": "vllm",
            "root": "Qwen/Qwen2.5-3B-Instruct",
            "parent": None,
            "max_model_len": 4096,
        }
    ],
}


def make_client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        base_url="http://127.0.0.1:8000",
        transport=httpx.MockTransport(handler),
    )


def test_vllm_adapter_conforms_to_backend_adapter_protocol() -> None:
    adapter = VllmAdapter(base_url="http://127.0.0.1:8000")
    assert isinstance(adapter, BackendAdapter)
    assert adapter.name == "vllm"


async def test_health_check_returns_true_on_200() -> None:
    adapter = VllmAdapter(base_url="http://127.0.0.1:8000")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/health"
        return httpx.Response(200)

    async with make_client(handler) as client:
        assert await adapter.health_check(client) is True


async def test_health_check_returns_false_on_non_200_or_network_error() -> None:
    adapter = VllmAdapter(base_url="http://127.0.0.1:8000")

    async with make_client(lambda _: httpx.Response(503)) as client:
        assert await adapter.health_check(client) is False

    def fail_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    async with make_client(fail_handler) as client:
        assert await adapter.health_check(client) is False


async def test_server_metadata_parses_vllm_models_response() -> None:
    adapter = VllmAdapter(base_url="http://127.0.0.1:8000")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/models"
        return httpx.Response(200, json=MODELS_RESPONSE_FIXTURE)

    async with make_client(handler) as client:
        meta = await adapter.server_metadata(client)

    assert meta.backend == "vllm"
    assert meta.base_url == "http://127.0.0.1:8000"
    assert meta.model_id == "Qwen/Qwen2.5-3B-Instruct"
    assert meta.max_model_len == 4096
    assert meta.owned_by == "vllm"


async def test_server_metadata_raises_when_no_models_loaded() -> None:
    adapter = VllmAdapter(base_url="http://127.0.0.1:8000")

    def empty_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"object": "list", "data": []})

    async with make_client(empty_handler) as client:
        with pytest.raises(ValueError, match="no models"):
            await adapter.server_metadata(client)


def test_build_request_defaults_to_completions_streaming_with_ignore_eos() -> None:
    adapter = VllmAdapter(base_url="http://127.0.0.1:8000")
    spec = InferenceRequestSpec(
        model="Qwen/Qwen2.5-3B-Instruct",
        prompt="[req-0001] Explain PagedAttention.",
        max_tokens=128,
    )

    prepared = adapter.build_request(spec)

    assert prepared.method == "POST"
    assert prepared.path == "/v1/completions"
    assert prepared.payload == {
        "model": "Qwen/Qwen2.5-3B-Instruct",
        "prompt": "[req-0001] Explain PagedAttention.",
        "max_tokens": 128,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "ignore_eos": True,
    }


def test_build_request_passes_optional_seed_and_ignore_eos_false() -> None:
    adapter = VllmAdapter(base_url="http://127.0.0.1:8000")
    spec = InferenceRequestSpec(
        model="Qwen/Qwen2.5-3B-Instruct",
        prompt="[req-0002] Hello",
        max_tokens=32,
        temperature=0.2,
        ignore_eos=False,
        seed=42,
    )

    prepared = adapter.build_request(spec)

    assert prepared.payload["ignore_eos"] is False
    assert prepared.payload["temperature"] == 0.2
    assert prepared.payload["seed"] == 42


async def test_scrape_metrics_parses_vllm_v1_prometheus_fixture() -> None:
    adapter = VllmAdapter(base_url="http://127.0.0.1:8000")
    metrics_text = (FIXTURES / "vllm_metrics_sample.txt").read_text(encoding="utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/metrics"
        return httpx.Response(200, text=metrics_text)

    async with make_client(handler) as client:
        snap = await adapter.scrape_metrics(client)

    assert snap is not None
    assert snap.kv_cache_usage_perc == pytest.approx(0.004077471967380175)
    assert snap.num_requests_running == 4.0
    assert snap.num_requests_waiting == 1.0
    assert snap.num_requests_waiting_capacity == 1.0
    assert snap.num_requests_waiting_deferred == 0.0
    assert snap.num_preemptions_total == 2.0
    assert snap.prefix_cache_queries_total == 64.0
    assert snap.prefix_cache_hits_total == 0.0


async def test_scrape_metrics_degrades_gracefully_when_unavailable() -> None:
    adapter = VllmAdapter(base_url="http://127.0.0.1:8000")

    async with make_client(lambda _: httpx.Response(404)) as client:
        assert await adapter.scrape_metrics(client) is None

    def fail_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("metrics blocked", request=request)

    async with make_client(fail_handler) as client:
        assert await adapter.scrape_metrics(client) is None


async def test_vllm_adapter_works_with_client_without_base_url() -> None:
    adapter = VllmAdapter(base_url="http://127.0.0.1:8000")
    metrics_text = (FIXTURES / "vllm_metrics_sample.txt").read_text(encoding="utf-8")
    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        if request.url.path == "/health":
            return httpx.Response(200)
        if request.url.path == "/v1/models":
            return httpx.Response(200, json=MODELS_RESPONSE_FIXTURE)
        if request.url.path == "/metrics":
            return httpx.Response(200, text=metrics_text)
        return httpx.Response(404)

    # Deliberately omit base_url on AsyncClient to verify adapter builds full URLs.
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        assert await adapter.health_check(client) is True
        meta = await adapter.server_metadata(client)
        assert meta.model_id == "Qwen/Qwen2.5-3B-Instruct"
        snap = await adapter.scrape_metrics(client)
        assert snap is not None
        assert snap.num_requests_running == 4.0

    prepared = adapter.build_request(
        InferenceRequestSpec(model="Qwen/Qwen2.5-3B-Instruct", prompt="hi", max_tokens=8)
    )
    assert prepared.url == "http://127.0.0.1:8000/v1/completions"
    assert seen_urls == [
        "http://127.0.0.1:8000/health",
        "http://127.0.0.1:8000/v1/models",
        "http://127.0.0.1:8000/metrics",
    ]
