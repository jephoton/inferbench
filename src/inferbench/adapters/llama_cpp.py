"""llama.cpp (llama-server) OpenAI-compatible serving backend adapter."""

from __future__ import annotations

import re
from typing import Any

import httpx

from inferbench.types import (
    InferenceRequestSpec,
    PreparedRequest,
    ServerMetadata,
    ServerMetricsSnapshot,
)

_METRIC_LINE_RE = re.compile(
    r"^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+(?P<value>[-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)$"
)


def parse_llama_cpp_prometheus_metrics(text: str) -> ServerMetricsSnapshot:
    """Parse key llama-server Prometheus metrics into ServerMetricsSnapshot."""
    values: dict[str, float] = {}

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _METRIC_LINE_RE.match(line)
        if not match:
            continue
        name = match.group("name")
        if name in {
            "llamacpp:requests_processing",
            "llamacpp:requests_deferred",
            "llamacpp:kv_preemptions_total",
            "llamacpp:prompt_tokens_total",
            "llamacpp:prompt_tokens_cached_total",
        }:
            values[name] = float(match.group("value"))

    deferred = values.get("llamacpp:requests_deferred")
    return ServerMetricsSnapshot(
        kv_cache_usage_perc=None,
        num_requests_running=values.get("llamacpp:requests_processing"),
        num_requests_waiting=deferred,
        num_requests_waiting_capacity=None,
        num_requests_waiting_deferred=deferred,
        num_preemptions_total=values.get("llamacpp:kv_preemptions_total"),
        prefix_cache_queries_total=values.get("llamacpp:prompt_tokens_total"),
        prefix_cache_hits_total=values.get("llamacpp:prompt_tokens_cached_total"),
    )


class LlamaCppAdapter:
    """BackendAdapter for llama.cpp's OpenAI-compatible llama-server."""

    def __init__(self, base_url: str) -> None:
        self._base_url = base_url.rstrip("/")

    @property
    def name(self) -> str:
        return "llama-cpp"

    @property
    def base_url(self) -> str:
        return self._base_url

    def _url(self, path: str) -> str:
        return f"{self._base_url}{path}"

    async def health_check(self, client: httpx.AsyncClient) -> bool:
        try:
            response = await client.get(self._url("/health"))
        except httpx.HTTPError:
            return False
        return response.status_code == 200

    async def server_metadata(self, client: httpx.AsyncClient) -> ServerMetadata:
        response = await client.get(self._url("/v1/models"))
        response.raise_for_status()
        body = response.json()
        models = body.get("data") or []
        if not models:
            raise ValueError(f"llama-server endpoint {self._base_url} reported no models")

        first = models[0]
        meta = first.get("meta") if isinstance(first.get("meta"), dict) else {}
        raw_ctx = first.get("max_model_len") or meta.get("n_ctx")
        max_model_len = int(raw_ctx) if raw_ctx is not None else None
        return ServerMetadata(
            backend=self.name,
            base_url=self._base_url,
            model_id=str(first["id"]),
            max_model_len=max_model_len,
            owned_by=first.get("owned_by"),
        )

    def build_request(self, spec: InferenceRequestSpec) -> PreparedRequest:
        payload: dict[str, Any] = {
            "model": spec.model,
            "prompt": spec.prompt,
            "max_tokens": spec.max_tokens,
            "temperature": spec.temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
            "ignore_eos": spec.ignore_eos,
        }
        if spec.seed is not None:
            payload["seed"] = spec.seed
        path = "/v1/completions"
        return PreparedRequest(
            method="POST",
            path=path,
            url=self._url(path),
            payload=payload,
        )

    async def scrape_metrics(
        self, client: httpx.AsyncClient
    ) -> ServerMetricsSnapshot | None:
        try:
            response = await client.get(self._url("/metrics"))
        except httpx.HTTPError:
            return None
        if response.status_code != 200:
            return None
        return parse_llama_cpp_prometheus_metrics(response.text)
