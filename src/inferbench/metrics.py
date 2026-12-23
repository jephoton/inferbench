"""Rebuildable per-concurrency summary metrics derived from raw RunStore records."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from inferbench.storage.run_store import RequestRecord, TelemetryRecord


def percentile(values: list[float], pct: float) -> float | None:
    """Linear-interpolated percentile (0..100), or None if values is empty."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    frac = rank - lo
    return ordered[lo] + (ordered[hi] - ordered[lo]) * frac


@dataclass(frozen=True, slots=True)
class ConcurrencySummary:
    """Derived summary metrics for one concurrency level."""

    concurrency: int
    total_requests: int
    failed_requests: int
    ttft_p50_ms: float | None
    ttft_p95_ms: float | None
    ttft_p99_ms: float | None
    itl_p50_ms: float | None
    itl_p95_ms: float | None
    itl_p99_ms: float | None
    tpot_p50_ms: float | None
    tpot_p95_ms: float | None
    output_tok_per_s: float | None
    req_per_s: float | None
    peak_kv_cache_perc: float | None
    peak_vram_used_mib: int | None
    prefix_cache_hits_delta: float | None
    batched_chunk_requests: int
    peak_waiting_requests: float | None = None
    preemptions_delta: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "concurrency": self.concurrency,
            "total_requests": self.total_requests,
            "failed_requests": self.failed_requests,
            "ttft_p50_ms": self.ttft_p50_ms,
            "ttft_p95_ms": self.ttft_p95_ms,
            "ttft_p99_ms": self.ttft_p99_ms,
            "itl_p50_ms": self.itl_p50_ms,
            "itl_p95_ms": self.itl_p95_ms,
            "itl_p99_ms": self.itl_p99_ms,
            "tpot_p50_ms": self.tpot_p50_ms,
            "tpot_p95_ms": self.tpot_p95_ms,
            "output_tok_per_s": self.output_tok_per_s,
            "req_per_s": self.req_per_s,
            "peak_kv_cache_perc": self.peak_kv_cache_perc,
            "peak_vram_used_mib": self.peak_vram_used_mib,
            "prefix_cache_hits_delta": self.prefix_cache_hits_delta,
            "batched_chunk_requests": self.batched_chunk_requests,
            "peak_waiting_requests": self.peak_waiting_requests,
            "preemptions_delta": self.preemptions_delta,
        }


def collect_warnings(summaries: list[ConcurrencySummary]) -> list[str]:
    """Emit explicit data-quality warnings for a run's derived summaries."""
    warnings: list[str] = []
    for s in summaries:
        if s.prefix_cache_hits_delta is not None and s.prefix_cache_hits_delta > 0.0:
            warnings.append(
                f"C={s.concurrency}: prefix_cache_hits_delta={s.prefix_cache_hits_delta:.0f} "
                "(prefill TTFT may be understated due to prefix-cache hits)"
            )
        if s.batched_chunk_requests > 0:
            warnings.append(
                f"C={s.concurrency}: {s.batched_chunk_requests}/{s.total_requests} requests "
                "showed batched SSE chunks (len(itl_ms) + 1 < completion_tokens); "
                "compare ITL against TPOT"
            )
        if s.failed_requests > 0:
            warnings.append(
                f"C={s.concurrency}: {s.failed_requests}/{s.total_requests} failed requests"
            )
        if s.preemptions_delta is not None and s.preemptions_delta > 0.0:
            warnings.append(
                f"C={s.concurrency}: preemptions_delta={s.preemptions_delta:.0f} "
                "(KV-cache preemptions occurred during step)"
            )
    return warnings


def summarize_run(
    requests: list[RequestRecord],
    telemetry: list[TelemetryRecord],
    *,
    step_durations_s: dict[int, float] | None = None,
) -> list[ConcurrencySummary]:
    """Derive per-concurrency summary statistics strictly from raw run records."""
    req_by_c: dict[int, list[RequestRecord]] = defaultdict(list)
    for rec in requests:
        if not rec.is_warmup:
            req_by_c[rec.concurrency].append(rec)

    tel_by_c: dict[int, list[TelemetryRecord]] = defaultdict(list)
    for sample in telemetry:
        tel_by_c[sample.concurrency].append(sample)

    summaries: list[ConcurrencySummary] = []
    for concurrency in sorted(req_by_c):
        recs = req_by_c[concurrency]
        ok_recs = [r for r in recs if r.error is None]
        failed = len(recs) - len(ok_recs)

        ttfts = [r.ttft_ms for r in ok_recs if r.ttft_ms is not None]
        itls = [gap for r in ok_recs for gap in r.itl_ms]
        tpots = [
            (r.total_ms - r.ttft_ms) / (r.completion_tokens - 1)
            for r in ok_recs
            if r.ttft_ms is not None
            and r.completion_tokens > 1
            and r.total_ms >= r.ttft_ms
        ]
        total_out_tokens = sum(r.completion_tokens for r in ok_recs)

        duration_s: float | None = None
        if step_durations_s is not None and concurrency in step_durations_s:
            duration_s = step_durations_s[concurrency]
        elif recs:
            start_min = min(r.started_at_s for r in recs)
            end_max = max(r.started_at_s + (r.total_ms / 1000.0) for r in recs)
            if end_max > start_min:
                duration_s = end_max - start_min

        output_tok_per_s = (
            total_out_tokens / duration_s if duration_s and duration_s > 0 else None
        )
        req_per_s = len(ok_recs) / duration_s if duration_s and duration_s > 0 else None

        batched = sum(
            1
            for r in ok_recs
            if r.completion_tokens > 0 and (len(r.itl_ms) + 1) < r.completion_tokens
        )

        samples = tel_by_c.get(concurrency, [])
        kv_vals = [
            s.server_metrics.kv_cache_usage_perc
            for s in samples
            if s.server_metrics is not None
            and s.server_metrics.kv_cache_usage_perc is not None
        ]
        vram_vals = [s.gpu.vram_used_mib for s in samples if s.gpu is not None]
        hit_vals = [
            s.server_metrics.prefix_cache_hits_total
            for s in samples
            if s.server_metrics is not None
            and s.server_metrics.prefix_cache_hits_total is not None
        ]
        waiting_vals = [
            s.server_metrics.num_requests_waiting
            for s in samples
            if s.server_metrics is not None
            and s.server_metrics.num_requests_waiting is not None
        ]
        preempt_vals = [
            s.server_metrics.num_preemptions_total
            for s in samples
            if s.server_metrics is not None
            and s.server_metrics.num_preemptions_total is not None
        ]

        peak_kv = max(kv_vals) if kv_vals else None
        peak_vram = max(vram_vals) if vram_vals else None
        hits_delta = (max(hit_vals) - min(hit_vals)) if hit_vals else None
        peak_waiting = max(waiting_vals) if waiting_vals else None
        preemptions_delta = (max(preempt_vals) - min(preempt_vals)) if preempt_vals else None

        summaries.append(
            ConcurrencySummary(
                concurrency=concurrency,
                total_requests=len(recs),
                failed_requests=failed,
                ttft_p50_ms=percentile(ttfts, 50.0),
                ttft_p95_ms=percentile(ttfts, 95.0),
                ttft_p99_ms=percentile(ttfts, 99.0),
                itl_p50_ms=percentile(itls, 50.0),
                itl_p95_ms=percentile(itls, 95.0),
                itl_p99_ms=percentile(itls, 99.0),
                tpot_p50_ms=percentile(tpots, 50.0),
                tpot_p95_ms=percentile(tpots, 95.0),
                output_tok_per_s=output_tok_per_s,
                req_per_s=req_per_s,
                peak_kv_cache_perc=peak_kv,
                peak_vram_used_mib=peak_vram,
                prefix_cache_hits_delta=hits_delta,
                batched_chunk_requests=batched,
                peak_waiting_requests=peak_waiting,
                preemptions_delta=preemptions_delta,
            )
        )

    return summaries
