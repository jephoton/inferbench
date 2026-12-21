"""Shared value types for backend adapters, workloads, and telemetry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class InferenceRequestSpec:
    """Backend-agnostic specification for one streaming inference request."""

    model: str
    prompt: str
    max_tokens: int
    temperature: float = 0.0
    ignore_eos: bool = True
    seed: int | None = None


@dataclass(frozen=True, slots=True)
class PreparedRequest:
    """HTTP request parameters constructed by a BackendAdapter."""

    method: str
    path: str
    url: str
    payload: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ServerMetadata:
    """Serving engine metadata discovered prior to a benchmark run."""

    backend: str
    base_url: str
    model_id: str
    max_model_len: int | None = None
    owned_by: str | None = None


@dataclass(frozen=True, slots=True)
class ServerMetricsSnapshot:
    """Normalized server-side scheduler and KV-cache metrics from one scrape."""

    kv_cache_usage_perc: float | None = None
    num_requests_running: float | None = None
    num_requests_waiting: float | None = None
    num_requests_waiting_capacity: float | None = None
    num_requests_waiting_deferred: float | None = None
    num_preemptions_total: float | None = None
    prefix_cache_queries_total: float | None = None
    prefix_cache_hits_total: float | None = None


@dataclass(frozen=True, slots=True)
class GpuSample:
    """Single point-in-time reading from a local GPU sampler."""

    vram_used_mib: int
    vram_total_mib: int
    gpu_util_pct: float
