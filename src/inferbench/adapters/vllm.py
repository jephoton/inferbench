"""vLLM V1 OpenAI-compatible serving backend adapter."""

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
    r"^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{(?P<labels>[^}]*)\})?\s+(?P<value>[-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)$"
)
_LABEL_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="([^"]*)"')


def parse_vllm_prometheus_metrics(text: str) -> ServerMetricsSnapshot:
    """Parse key vLLM V1 scheduler, KV-cache, and prefix-cache metrics."""
    values: dict[str, float] = {}
    waiting_by_reason: dict[str, float] = {}

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _METRIC_LINE_RE.match(line)
        if not match:
            continue

        name = match.group("name")
        value = float(match.group("value"))
        labels_str = match.group("labels") or ""

        if name == "vllm:num_requests_waiting_by_reason":
            labels = dict(_LABEL_RE.findall(labels_str))
            reason = labels.get("reason")
            if reason is not None:
                waiting_by_reason[reason] = waiting_by_reason.get(reason, 0.0) + value
            continue

        if name in {
            "vllm:kv_cache_usage_perc",
            "vllm:num_requests_running",
            "vllm:num_requests_waiting",
            "vllm:num_preemptions_total",
            "vllm:prefix_cache_queries_total",
            "vllm:prefix_cache_hits_total",
        }:
            values[name] = value

    return ServerMetricsSnapshot(
        kv_cache_usage_perc=values.get("vllm:kv_cache_usage_perc"),
        num_requests_running=values.get("vllm:num_requests_running"),
        num_requests_waiting=values.get("vllm:num_requests_waiting"),
        num_requests_waiting_capacity=waiting_by_reason.get("capacity"),
        num_requests_waiting_deferred=waiting_by_reason.get("deferred"),
        num_preemptions_total=values.get("vllm:num_preemptions_total"),
        prefix_cache_queries_total=values.get("vllm:prefix_cache_queries_total"),
        prefix_cache_hits_total=values.get("vllm:prefix_cache_hits_total"),
    )


class VllmAdapter:
    """BackendAdapter for a vLLM V1 OpenAI-compatible server."""

    def __init__(self, base_url: str) -> None:
        self._base_url = base_url.rstrip("/")

    @property
    def name(self) -> str:
        return "vllm"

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
            raise ValueError(f"vLLM endpoint {self._base_url} reported no models")

        first = models[0]
        return ServerMetadata(
            backend=self.name,
            base_url=self._base_url,
            model_id=str(first["id"]),
            max_model_len=first.get("max_model_len"),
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
        return parse_vllm_prometheus_metrics(response.text)
