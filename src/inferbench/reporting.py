"""Rebuildable Markdown + JSON reports and side-by-side run diffs."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from inferbench.metrics import ConcurrencySummary, collect_warnings, summarize_run
from inferbench.storage.run_store import SCHEMA_VERSION, RunManifest, RunStore


@dataclass(frozen=True, slots=True)
class RunReport:
    """Self-contained derived report rebuilt strictly from raw RunStore files."""

    schema_version: int
    manifest: RunManifest
    summaries: list[ConcurrencySummary]
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "manifest": self.manifest.to_dict(),
            "summaries": [s.to_dict() for s in self.summaries],
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True, slots=True)
class ConcurrencyDiff:
    """Side-by-side delta (B minus A) for one overlapping concurrency level."""

    concurrency: int
    ttft_p50_a_ms: float | None
    ttft_p50_b_ms: float | None
    ttft_p50_delta_ms: float | None
    ttft_p50_delta_pct: float | None
    ttft_p95_a_ms: float | None
    ttft_p95_b_ms: float | None
    ttft_p95_delta_ms: float | None
    ttft_p95_delta_pct: float | None
    itl_p50_a_ms: float | None
    itl_p50_b_ms: float | None
    itl_p50_delta_ms: float | None
    itl_p50_delta_pct: float | None
    itl_p95_a_ms: float | None
    itl_p95_b_ms: float | None
    itl_p95_delta_ms: float | None
    itl_p95_delta_pct: float | None
    tok_s_a: float | None
    tok_s_b: float | None
    tok_s_delta: float | None
    tok_s_delta_pct: float | None
    req_s_a: float | None
    req_s_b: float | None
    req_s_delta: float | None
    req_s_delta_pct: float | None
    kv_peak_a: float | None
    kv_peak_b: float | None
    kv_peak_delta: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "concurrency": self.concurrency,
            "ttft_p50_a_ms": self.ttft_p50_a_ms,
            "ttft_p50_b_ms": self.ttft_p50_b_ms,
            "ttft_p50_delta_ms": self.ttft_p50_delta_ms,
            "ttft_p50_delta_pct": self.ttft_p50_delta_pct,
            "ttft_p95_a_ms": self.ttft_p95_a_ms,
            "ttft_p95_b_ms": self.ttft_p95_b_ms,
            "ttft_p95_delta_ms": self.ttft_p95_delta_ms,
            "ttft_p95_delta_pct": self.ttft_p95_delta_pct,
            "itl_p50_a_ms": self.itl_p50_a_ms,
            "itl_p50_b_ms": self.itl_p50_b_ms,
            "itl_p50_delta_ms": self.itl_p50_delta_ms,
            "itl_p50_delta_pct": self.itl_p50_delta_pct,
            "itl_p95_a_ms": self.itl_p95_a_ms,
            "itl_p95_b_ms": self.itl_p95_b_ms,
            "itl_p95_delta_ms": self.itl_p95_delta_ms,
            "itl_p95_delta_pct": self.itl_p95_delta_pct,
            "tok_s_a": self.tok_s_a,
            "tok_s_b": self.tok_s_b,
            "tok_s_delta": self.tok_s_delta,
            "tok_s_delta_pct": self.tok_s_delta_pct,
            "req_s_a": self.req_s_a,
            "req_s_b": self.req_s_b,
            "req_s_delta": self.req_s_delta,
            "req_s_delta_pct": self.req_s_delta_pct,
            "kv_peak_a": self.kv_peak_a,
            "kv_peak_b": self.kv_peak_b,
            "kv_peak_delta": self.kv_peak_delta,
        }


@dataclass(frozen=True, slots=True)
class RunDiff:
    """Comparison of two benchmark runs rebuilt from their raw RunStore directories."""

    run_a: RunManifest
    run_b: RunManifest
    rows: list[ConcurrencyDiff]
    only_in_a: tuple[int, ...]
    only_in_b: tuple[int, ...]
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "run_a": {
                "run_id": self.run_a.run_id,
                "backend": self.run_a.server.backend,
                "model_id": self.run_a.server.model_id,
            },
            "run_b": {
                "run_id": self.run_b.run_id,
                "backend": self.run_b.server.backend,
                "model_id": self.run_b.server.model_id,
            },
            "rows": [r.to_dict() for r in self.rows],
            "only_in_a": list(self.only_in_a),
            "only_in_b": list(self.only_in_b),
            "warnings": list(self.warnings),
        }


def _delta(a: float | None, b: float | None) -> tuple[float | None, float | None]:
    if a is None or b is None:
        return None, None
    diff = b - a
    pct = (diff / a * 100.0) if a != 0.0 else None
    return diff, pct


def build_report(run_dir: Path) -> RunReport:
    """Rebuild a RunReport strictly from manifest.json, requests.jsonl, and telemetry.jsonl."""
    store = RunStore.open(run_dir)
    manifest = store.read_manifest()
    summaries = summarize_run(store.read_requests(), store.read_telemetry())
    warnings = collect_warnings(summaries)
    return RunReport(
        schema_version=SCHEMA_VERSION,
        manifest=manifest,
        summaries=summaries,
        warnings=warnings,
    )


def write_summary_json(run_dir: Path, report: RunReport) -> Path:
    """Write deterministic summary.json atomically into run_dir."""
    target = run_dir / "summary.json"
    tmp_path = run_dir / ".summary.json.tmp"
    payload = json.dumps(report.to_dict(), indent=2) + "\n"
    tmp_path.write_text(payload, encoding="utf-8")
    os.replace(tmp_path, target)
    return target


def _fmt(val: float | None, fmt: str = ".1f", suffix: str = "") -> str:
    if val is None:
        return "n/a"
    return f"{val:{fmt}}{suffix}"


def _fmt_delta(delta: float | None, pct: float | None, suffix: str = "") -> str:
    if delta is None:
        return "n/a"
    if pct is None:
        return f"{delta:+.1f}{suffix}"
    return f"{delta:+.1f}{suffix} ({pct:+.1f}%)"


def format_report_markdown(report: RunReport) -> str:
    """Render a RunReport as a Markdown document with metadata, table, and warnings."""
    m = report.manifest
    lines = [
        f"# InferBench report: `{m.run_id}`",
        "",
        f"- **Backend:** `{m.server.backend}` | **Model:** `{m.server.model_id}`",
        f"- **Workload:** seed `{m.workload.seed}`, `{m.workload.num_requests}` req/step, "
        f"`{m.workload.prompt_words}` prompt words, `{m.workload.max_tokens}` max tokens "
        f"(`ignore_eos={m.workload.ignore_eos}`)",
        f"- **Hardware:** `{m.hardware.gpu_name or 'CPU/remote'}` "
        f"(`{m.hardware.gpu_vram_total_mib or 'n/a'}` MiB VRAM) | "
        f"**Git:** `{m.git_commit or 'n/a'}`",
        "",
        "| C | OK/Tot | TTFT p50 | TTFT p95 | TTFT p99 | ITL p50 | ITL p95 | "
        "TPOT p50 | TPOT p95 | tok/s | req/s | KV% peak | VRAM MiB |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in report.summaries:
        ok = s.total_requests - s.failed_requests
        kv_pct = s.peak_kv_cache_perc * 100.0 if s.peak_kv_cache_perc is not None else None
        vram = str(s.peak_vram_used_mib) if s.peak_vram_used_mib is not None else "n/a"
        lines.append(
            f"| {s.concurrency} | {ok}/{s.total_requests} | "
            f"{_fmt(s.ttft_p50_ms, '.1f', 'ms')} | {_fmt(s.ttft_p95_ms, '.1f', 'ms')} | "
            f"{_fmt(s.ttft_p99_ms, '.1f', 'ms')} | {_fmt(s.itl_p50_ms, '.1f', 'ms')} | "
            f"{_fmt(s.itl_p95_ms, '.1f', 'ms')} | {_fmt(s.tpot_p50_ms, '.1f', 'ms')} | "
            f"{_fmt(s.tpot_p95_ms, '.1f', 'ms')} | {_fmt(s.output_tok_per_s, '.1f')} | "
            f"{_fmt(s.req_per_s, '.2f')} | {_fmt(kv_pct, '.2f', '%')} | {vram} |"
        )

    if report.warnings:
        lines.append("")
        lines.append("## Warnings")
        lines.append("")
        for w in report.warnings:
            lines.append(f"- {w}")

    return "\n".join(lines) + "\n"


def diff_runs(run_a_dir: Path, run_b_dir: Path) -> RunDiff:
    """Compare two benchmark runs across overlapping concurrency levels (B minus A)."""
    rep_a = build_report(run_a_dir)
    rep_b = build_report(run_b_dir)

    map_a = {s.concurrency: s for s in rep_a.summaries}
    map_b = {s.concurrency: s for s in rep_b.summaries}
    common = sorted(set(map_a) & set(map_b))
    only_a = tuple(sorted(set(map_a) - set(map_b)))
    only_b = tuple(sorted(set(map_b) - set(map_a)))

    rows: list[ConcurrencyDiff] = []
    for c in common:
        a = map_a[c]
        b = map_b[c]
        ttft50_d, ttft50_p = _delta(a.ttft_p50_ms, b.ttft_p50_ms)
        ttft95_d, ttft95_p = _delta(a.ttft_p95_ms, b.ttft_p95_ms)
        itl50_d, itl50_p = _delta(a.itl_p50_ms, b.itl_p50_ms)
        itl95_d, itl95_p = _delta(a.itl_p95_ms, b.itl_p95_ms)
        tok_d, tok_p = _delta(a.output_tok_per_s, b.output_tok_per_s)
        req_d, req_p = _delta(a.req_per_s, b.req_per_s)
        kv_d, _ = _delta(a.peak_kv_cache_perc, b.peak_kv_cache_perc)

        rows.append(
            ConcurrencyDiff(
                concurrency=c,
                ttft_p50_a_ms=a.ttft_p50_ms,
                ttft_p50_b_ms=b.ttft_p50_ms,
                ttft_p50_delta_ms=ttft50_d,
                ttft_p50_delta_pct=ttft50_p,
                ttft_p95_a_ms=a.ttft_p95_ms,
                ttft_p95_b_ms=b.ttft_p95_ms,
                ttft_p95_delta_ms=ttft95_d,
                ttft_p95_delta_pct=ttft95_p,
                itl_p50_a_ms=a.itl_p50_ms,
                itl_p50_b_ms=b.itl_p50_ms,
                itl_p50_delta_ms=itl50_d,
                itl_p50_delta_pct=itl50_p,
                itl_p95_a_ms=a.itl_p95_ms,
                itl_p95_b_ms=b.itl_p95_ms,
                itl_p95_delta_ms=itl95_d,
                itl_p95_delta_pct=itl95_p,
                tok_s_a=a.output_tok_per_s,
                tok_s_b=b.output_tok_per_s,
                tok_s_delta=tok_d,
                tok_s_delta_pct=tok_p,
                req_s_a=a.req_per_s,
                req_s_b=b.req_per_s,
                req_s_delta=req_d,
                req_s_delta_pct=req_p,
                kv_peak_a=a.peak_kv_cache_perc,
                kv_peak_b=b.peak_kv_cache_perc,
                kv_peak_delta=kv_d,
            )
        )

    warnings: list[str] = []
    wa = rep_a.manifest.workload
    wb = rep_b.manifest.workload
    for field in ("prompt_words", "max_tokens", "ignore_eos", "seed"):
        val_a = getattr(wa, field)
        val_b = getattr(wb, field)
        if val_a != val_b:
            warnings.append(
                f"Workload mismatch on `{field}`: Run A={val_a!r} vs. Run B={val_b!r}"
            )

    return RunDiff(
        run_a=rep_a.manifest,
        run_b=rep_b.manifest,
        rows=rows,
        only_in_a=only_a,
        only_in_b=only_b,
        warnings=warnings,
    )


def format_diff_markdown(diff: RunDiff) -> str:
    """Render a RunDiff as a readable side-by-side Markdown comparison."""
    lines = [
        f"# InferBench diff: `{diff.run_a.run_id}` (A) vs. `{diff.run_b.run_id}` (B)",
        "",
        f"- **Run A:** `{diff.run_a.server.backend}` / `{diff.run_a.server.model_id}`",
        f"- **Run B:** `{diff.run_b.server.backend}` / `{diff.run_b.server.model_id}`",
        "- Deltas show `B - A` (negative latency delta = faster; positive tok/s delta = faster).",
        "",
    ]
    if diff.rows:
        lines.extend(
            [
                "| C | TTFT p50 Δ | TTFT p95 Δ | ITL p50 Δ | ITL p95 Δ | tok/s Δ | KV% peak Δ |",
                "|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in diff.rows:
            kv_delta_pp = (
                f"{r.kv_peak_delta * 100.0:+.2f}pp" if r.kv_peak_delta is not None else "n/a"
            )
            lines.append(
                f"| {r.concurrency} | "
                f"{_fmt_delta(r.ttft_p50_delta_ms, r.ttft_p50_delta_pct, 'ms')} | "
                f"{_fmt_delta(r.ttft_p95_delta_ms, r.ttft_p95_delta_pct, 'ms')} | "
                f"{_fmt_delta(r.itl_p50_delta_ms, r.itl_p50_delta_pct, 'ms')} | "
                f"{_fmt_delta(r.itl_p95_delta_ms, r.itl_p95_delta_pct, 'ms')} | "
                f"{_fmt_delta(r.tok_s_delta, r.tok_s_delta_pct)} | "
                f"{kv_delta_pp} |"
            )
    else:
        lines.append("No overlapping concurrency levels between Run A and Run B.")

    if diff.only_in_a or diff.only_in_b:
        lines.append("")
        if diff.only_in_a:
            lines.append(f"- Only in A: {', '.join(str(c) for c in diff.only_in_a)}")
        if diff.only_in_b:
            lines.append(f"- Only in B: {', '.join(str(c) for c in diff.only_in_b)}")

    if diff.warnings:
        lines.append("")
        lines.append("## Warnings")
        lines.append("")
        for w in diff.warnings:
            lines.append(f"- {w}")

    return "\n".join(lines) + "\n"
