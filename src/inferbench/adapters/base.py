"""Swappable serving backend adapter protocol (ADR 0002)."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import httpx

from inferbench.types import (
    InferenceRequestSpec,
    PreparedRequest,
    ServerMetadata,
    ServerMetricsSnapshot,
)


@runtime_checkable
class BackendAdapter(Protocol):
    """Narrow interface isolating engine-specific HTTP and metrics details."""

    @property
    def name(self) -> str:
        """Short identifier for the backend (e.g. 'vllm', 'llama.cpp')."""

    @property
    def base_url(self) -> str:
        """Base HTTP URL of the serving endpoint."""

    async def health_check(self, client: httpx.AsyncClient) -> bool:
        """Return True if the serving backend is ready to accept requests."""

    async def server_metadata(self, client: httpx.AsyncClient) -> ServerMetadata:
        """Fetch loaded model and server metadata for the run manifest."""

    def build_request(self, spec: InferenceRequestSpec) -> PreparedRequest:
        """Translate a generic inference spec into a backend HTTP request."""

    async def scrape_metrics(
        self, client: httpx.AsyncClient
    ) -> ServerMetricsSnapshot | None:
        """Scrape normalized server metrics, or return None if unavailable."""
