"""Automated SLO knee finder (galloping search) and bottleneck classifier (ADR 0004)."""

from __future__ import annotations

import json
import os
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from inferbench.metrics import ConcurrencySummary, collect_warnings
from inferbench.storage.run_store import SCHEMA_VERSION

DecodeMetric = Literal["itl", "tpot"]
ProbeFn = Callable[[int, int, int], Awaitable[ConcurrencySummary]]


@dataclass(frozen=True, slots=True)
class SloTargets:
    """Explicit latency and error-rate SLO bounds evaluated per concurrency step."""

    ttft_p95_ms: float | None = 500.0
    itl_p95_ms: float | None = 50.0
    max_error_rate: float = 0.0
    decode_metric: DecodeMetric = "itl"

    def __post_init__(self) -> None:
        if self.ttft_p95_ms is None and self.itl_p95_ms is None:
            raise ValueError("at least one of ttft_p95_ms or itl_p95_ms must be set")
        if self.ttft_p95_ms is not None and self.ttft_p95_ms <= 0.0:
            raise ValueError("ttft_p95_ms must be > 0")
        if self.itl_p95_ms is not None and self.itl_p95_ms <= 0.0:
            raise ValueError("itl_p95_ms must be > 0")
        if not (0.0 <= self.max_error_rate <= 1.0):
            raise ValueError("max_error_rate must be in [0.0, 1.0]")
        if self.decode_metric not in ("itl", "tpot"):
            raise ValueError("decode_metric must be 'itl' or 'tpot'")

    def to_dict(self) -> dict[str, Any]:
        return {
            "ttft_p95_ms": self.ttft_p95_ms,
            "itl_p95_ms": self.itl_p95_ms,
            "max_error_rate": self.max_error_rate,
            "decode_metric": self.decode_metric,
        }


@dataclass(frozen=True, slots=True)
class SloSearchConfig:
    """Configuration for galloping concurrency search and bottleneck classification."""

    targets: SloTargets
    max_concurrency: int = 32
    min_requests: int = 8
    waves: int = 2
    confirm_retries: int = 0
    kv_saturation_threshold: float = 0.85

    def __post_init__(self) -> None:
        if self.max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")
        if self.min_requests < 1:
            raise ValueError("min_requests must be >= 1")
        if self.waves < 1:
            raise ValueError("waves must be >= 1")
        if self.confirm_retries < 0:
            raise ValueError("confirm_retries must be >= 0")
        if not (0.0 < self.kv_saturation_threshold <= 1.0):
            raise ValueError("kv_saturation_threshold must be in (0.0, 1.0]")

    def requests_for_concurrency(self, concurrency: int) -> int:
        """Dynamic request count N(C) = max(min_requests, waves * C)."""
        return max(self.min_requests, self.waves * concurrency)


@dataclass(frozen=True, slots=True)
class SloStepEvaluation:
    """SLO pass/fail evaluation for a single probed concurrency step."""

    concurrency: int
    probe_index: int
    passed: bool
    violated_slos: tuple[str, ...]
    error_rate: float
    summary: ConcurrencySummary

    def to_dict(self) -> dict[str, Any]:
        return {
            "concurrency": self.concurrency,
            "probe_index": self.probe_index,
            "passed": self.passed,
            "violated_slos": list(self.violated_slos),
            "error_rate": self.error_rate,
            "summary": self.summary.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class BottleneckDiagnosis:
    """Explainable root-cause diagnosis for the first failing concurrency step."""

    primary_bottleneck: str
    contributing_factors: tuple[str, ...]
    evidence: dict[str, Any]
    telemetry_limitations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "primary_bottleneck": self.primary_bottleneck,
            "contributing_factors": list(self.contributing_factors),
            "evidence": dict(self.evidence),
            "telemetry_limitations": list(self.telemetry_limitations),
        }


@dataclass(frozen=True, slots=True)
class SloSearchResult:
    """Complete output persisted to slo_result.json alongside RunStore artifacts."""

    schema_version: int
    run_id: str
    backend: str
    model_id: str
    targets: SloTargets
    max_concurrency: int
    max_passing_concurrency: int | None
    first_failing_concurrency: int | None
    peak_passing_tok_per_s: float | None
    peak_passing_req_per_s: float | None
    diagnosis: BottleneckDiagnosis
    probes: list[SloStepEvaluation]
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "backend": self.backend,
            "model_id": self.model_id,
            "targets": self.targets.to_dict(),
            "max_concurrency": self.max_concurrency,
            "max_passing_concurrency": self.max_passing_concurrency,
            "first_failing_concurrency": self.first_failing_concurrency,
            "peak_passing_tok_per_s": self.peak_passing_tok_per_s,
            "peak_passing_req_per_s": self.peak_passing_req_per_s,
            "diagnosis": self.diagnosis.to_dict(),
            "probes": [p.to_dict() for p in self.probes],
            "warnings": list(self.warnings),
        }


def _decode_value_and_label(
    summary: ConcurrencySummary, targets: SloTargets
) -> tuple[float | None, str]:
    if targets.decode_metric == "tpot":
        return summary.tpot_p95_ms, "tpot_p95_ms"
    return summary.itl_p95_ms, "itl_p95_ms"


def evaluate_step(
    summary: ConcurrencySummary,
    targets: SloTargets,
    *,
    probe_index: int = 1,
) -> SloStepEvaluation:
    """Check one ConcurrencySummary against explicit latency and error SLOs."""
    violated: list[str] = []
    if summary.total_requests <= 0:
        return SloStepEvaluation(
            concurrency=summary.concurrency,
            probe_index=probe_index,
            passed=False,
            violated_slos=("no_requests",),
            error_rate=1.0,
            summary=summary,
        )

    error_rate = summary.failed_requests / summary.total_requests
    if error_rate > targets.max_error_rate:
        violated.append("error_rate")

    if targets.ttft_p95_ms is not None:
        if summary.ttft_p95_ms is None or summary.ttft_p95_ms > targets.ttft_p95_ms:
            violated.append("ttft_p95_ms")

    if targets.itl_p95_ms is not None:
        decode_val, decode_label = _decode_value_and_label(summary, targets)
        if decode_val is None or decode_val > targets.itl_p95_ms:
            violated.append(decode_label)

    return SloStepEvaluation(
        concurrency=summary.concurrency,
        probe_index=probe_index,
        passed=len(violated) == 0,
        violated_slos=tuple(violated),
        error_rate=error_rate,
        summary=summary,
    )


def classify_bottleneck(
    failing_step: SloStepEvaluation | None,
    baseline_step: SloStepEvaluation | None,
    *,
    targets: SloTargets,
    kv_saturation_threshold: float = 0.85,
) -> BottleneckDiagnosis:
    """Diagnose why C_fail broke SLO using priority-ordered rules (ADR 0004)."""
    if failing_step is None:
        return BottleneckDiagnosis(
            primary_bottleneck="none_within_limit",
            contributing_factors=(),
            evidence={
                "baseline_concurrency": (
                    baseline_step.concurrency if baseline_step is not None else None
                ),
            },
            telemetry_limitations=(),
        )

    s = failing_step.summary
    decode_val, decode_label = _decode_value_and_label(s, targets)

    limitations: list[str] = []
    if s.peak_kv_cache_perc is None:
        limitations.append(
            "kv_cache_usage_perc unavailable (cannot confirm or rule out KV-cache fill level)"
        )
    if s.preemptions_delta is None:
        limitations.append(
            "preemptions_total unavailable (cannot confirm or rule out KV-cache preemptions)"
        )
    if s.peak_waiting_requests is None:
        limitations.append(
            "num_requests_waiting unavailable (queue depth inferred from client TTFT only)"
        )

    error_triggered = "error_rate" in failing_step.violated_slos
    kv_preempted = s.preemptions_delta is not None and s.preemptions_delta > 0.0
    kv_high = (
        s.peak_kv_cache_perc is not None and s.peak_kv_cache_perc >= kv_saturation_threshold
    )
    kv_saturated = kv_preempted or kv_high
    ttft_violated = "ttft_p95_ms" in failing_step.violated_slos
    decode_violated = decode_label in failing_step.violated_slos
    waiting_detected = (
        s.peak_waiting_requests is not None and s.peak_waiting_requests > 0.0
    )

    factors: list[str] = []
    if error_triggered:
        factors.append("error_spike")
    if kv_saturated:
        factors.append("kv_cache_saturation")
    if ttft_violated or waiting_detected:
        factors.append("prefill_queueing")
    if decode_violated:
        factors.append("decode_bandwidth")

    if error_triggered:
        primary = "error_spike"
    elif kv_saturated:
        primary = "kv_cache_saturation"
    elif ttft_violated and not decode_violated:
        primary = "prefill_queueing"
    elif decode_violated and not ttft_violated:
        primary = "decode_bandwidth"
    elif ttft_violated and decode_violated:
        primary = "mixed_saturation"
    else:
        primary = "unknown"

    evidence: dict[str, Any] = {
        "failing_concurrency": failing_step.concurrency,
        "baseline_concurrency": baseline_step.concurrency if baseline_step is not None else None,
        "violated_slos": list(failing_step.violated_slos),
        "error_rate": failing_step.error_rate,
        "ttft_p95_ms": s.ttft_p95_ms,
        "decode_metric": decode_label,
        "decode_p95_ms": decode_val,
        "peak_kv_cache_perc": s.peak_kv_cache_perc,
        "kv_saturation_threshold": kv_saturation_threshold,
        "preemptions_delta": s.preemptions_delta,
        "peak_waiting_requests": s.peak_waiting_requests,
        "batched_chunk_requests": s.batched_chunk_requests,
    }

    if baseline_step is not None:
        base_s = baseline_step.summary
        base_decode, _ = _decode_value_and_label(base_s, targets)
        if base_s.ttft_p95_ms and s.ttft_p95_ms is not None and base_s.ttft_p95_ms > 0:
            evidence["ttft_p95_ratio_vs_baseline"] = s.ttft_p95_ms / base_s.ttft_p95_ms
        if base_decode and decode_val is not None and base_decode > 0:
            evidence["decode_p95_ratio_vs_baseline"] = decode_val / base_decode

    return BottleneckDiagnosis(
        primary_bottleneck=primary,
        contributing_factors=tuple(factors),
        evidence=evidence,
        telemetry_limitations=tuple(limitations),
    )


async def search_slo_knee(
    probe_fn: ProbeFn,
    config: SloSearchConfig,
    *,
    run_id: str,
    backend: str,
    model_id: str,
) -> SloSearchResult:
    """Locate maximum passing concurrency C* via galloping search and diagnose C_fail."""
    probes: list[SloStepEvaluation] = []
    probe_counter = 0

    async def run_probe(concurrency: int) -> SloStepEvaluation:
        nonlocal probe_counter
        num_requests = config.requests_for_concurrency(concurrency)
        probe_counter += 1
        summary = await probe_fn(concurrency, num_requests, probe_counter)
        ev = evaluate_step(summary, config.targets, probe_index=probe_counter)
        probes.append(ev)

        if not ev.passed and config.confirm_retries > 0:
            for _ in range(config.confirm_retries):
                probe_counter += 1
                retry_summary = await probe_fn(concurrency, num_requests, probe_counter)
                retry_ev = evaluate_step(
                    retry_summary, config.targets, probe_index=probe_counter
                )
                probes.append(retry_ev)
                ev = retry_ev
                if retry_ev.passed:
                    break
        return ev

    low_pass: SloStepEvaluation | None = None
    high_fail: SloStepEvaluation | None = None

    # Phase 1: Exponential ramp (1, 2, 4, 8, ... capped at max_concurrency)
    c = 1
    while True:
        ev = await run_probe(c)
        if not ev.passed:
            high_fail = ev
            break
        low_pass = ev
        if c >= config.max_concurrency:
            break
        c = min(c * 2, config.max_concurrency)

    # Phase 2: Binary search inside (low_pass, high_fail)
    if low_pass is not None and high_fail is not None:
        while high_fail.concurrency - low_pass.concurrency > 1:
            mid = (low_pass.concurrency + high_fail.concurrency) // 2
            ev = await run_probe(mid)
            if ev.passed:
                low_pass = ev
            else:
                high_fail = ev

    diagnosis = classify_bottleneck(
        high_fail,
        low_pass,
        targets=config.targets,
        kv_saturation_threshold=config.kv_saturation_threshold,
    )

    warnings = collect_warnings([p.summary for p in probes])
    if (
        high_fail is not None
        and config.targets.decode_metric == "itl"
        and high_fail.summary.batched_chunk_requests > 0
    ):
        warnings.append(
            f"C={high_fail.concurrency}: batched SSE chunks detected at C_fail; "
            "consider re-running with --decode-metric tpot"
        )

    return SloSearchResult(
        schema_version=SCHEMA_VERSION,
        run_id=run_id,
        backend=backend,
        model_id=model_id,
        targets=config.targets,
        max_concurrency=config.max_concurrency,
        max_passing_concurrency=low_pass.concurrency if low_pass is not None else None,
        first_failing_concurrency=high_fail.concurrency if high_fail is not None else None,
        peak_passing_tok_per_s=(
            low_pass.summary.output_tok_per_s if low_pass is not None else None
        ),
        peak_passing_req_per_s=low_pass.summary.req_per_s if low_pass is not None else None,
        diagnosis=diagnosis,
        probes=probes,
        warnings=warnings,
    )


def write_slo_result_json(run_dir: Path, result: SloSearchResult) -> Path:
    """Write deterministic, path-free slo_result.json atomically into run_dir."""
    target = run_dir / "slo_result.json"
    tmp_path = run_dir / ".slo_result.json.tmp"
    payload = json.dumps(result.to_dict(), indent=2) + "\n"
    tmp_path.write_text(payload, encoding="utf-8")
    os.replace(tmp_path, target)
    return target


def _fmt_opt(val: float | None, fmt: str = ".1f", suffix: str = "") -> str:
    if val is None:
        return "n/a"
    return f"{val:{fmt}}{suffix}"


def format_slo_markdown(result: SloSearchResult) -> str:
    """Render an SloSearchResult as readable Markdown for CLI output or reports."""
    t = result.targets
    d = result.diagnosis
    c_star = (
        str(result.max_passing_concurrency)
        if result.max_passing_concurrency is not None
        else "none (C=1 failed)"
    )
    c_fail = (
        str(result.first_failing_concurrency)
        if result.first_failing_concurrency is not None
        else "none within limit"
    )
    decode_hdr = "TPOT p95" if t.decode_metric == "tpot" else "ITL p95"

    lines = [
        f"# InferBench SLO Knee Finder: `{result.run_id}`",
        "",
        f"- **Backend:** `{result.backend}` | **Model:** `{result.model_id}`",
        f"- **SLOs:** TTFT p95 <= `{_fmt_opt(t.ttft_p95_ms, '.1f', 'ms')}`, "
        f"{decode_hdr} <= `{_fmt_opt(t.itl_p95_ms, '.1f', 'ms')}`, "
        f"error rate <= `{t.max_error_rate * 100.0:.1f}%` (max C = `{result.max_concurrency}`)",
        f"- **Result:** `C* = {c_star}` | `C_fail = {c_fail}` | "
        f"Peak compliant throughput: `{_fmt_opt(result.peak_passing_tok_per_s, '.1f')} tok/s` "
        f"(`{_fmt_opt(result.peak_passing_req_per_s, '.2f')} req/s`)",
        f"- **Primary bottleneck:** `{d.primary_bottleneck}`",
    ]
    if d.contributing_factors:
        factors_str = ", ".join(f"`{f}`" for f in d.contributing_factors)
        lines.append(f"- **Contributing factors:** {factors_str}")
    if d.telemetry_limitations:
        lines.append("- **Telemetry limitations:** " + "; ".join(d.telemetry_limitations))

    lines.extend(
        [
            "",
            f"| Probe | C | N | Status | TTFT p95 | {decode_hdr} "
            "| tok/s | req/s | KV% peak | Wait peak | Preempts |",
            "|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for p in result.probes:
        s = p.summary
        decode_val = s.tpot_p95_ms if t.decode_metric == "tpot" else s.itl_p95_ms
        kv_pct = s.peak_kv_cache_perc * 100.0 if s.peak_kv_cache_perc is not None else None
        status = "PASS" if p.passed else f"FAIL ({', '.join(p.violated_slos)})"
        lines.append(
            f"| {p.probe_index} | {p.concurrency} | {s.total_requests} | {status} | "
            f"{_fmt_opt(s.ttft_p95_ms, '.1f', 'ms')} | {_fmt_opt(decode_val, '.1f', 'ms')} | "
            f"{_fmt_opt(s.output_tok_per_s, '.1f')} | {_fmt_opt(s.req_per_s, '.2f')} | "
            f"{_fmt_opt(kv_pct, '.2f', '%')} | {_fmt_opt(s.peak_waiting_requests, '.0f')} | "
            f"{_fmt_opt(s.preemptions_delta, '.0f')} |"
        )

    if result.warnings:
        lines.append("")
        lines.append("## Warnings")
        lines.append("")
        for w in result.warnings:
            lines.append(f"- {w}")

    return "\n".join(lines) + "\n"
