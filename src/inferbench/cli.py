"""Command-line interface for running reproducible inferbench sweeps."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import httpx

from inferbench.adapters.base import BackendAdapter
from inferbench.adapters.llama_cpp import LlamaCppAdapter
from inferbench.adapters.vllm import VllmAdapter
from inferbench.harness.runner import (
    SweepConfig,
    run_concurrency_step,
    run_sweep,
    run_warmup,
)
from inferbench.metrics import ConcurrencySummary, summarize_run
from inferbench.reporting import (
    build_report,
    diff_runs,
    format_diff_markdown,
    format_report_markdown,
    write_summary_json,
)
from inferbench.slo import (
    SloSearchConfig,
    SloSearchResult,
    SloTargets,
    format_slo_markdown,
    search_slo_knee,
    write_slo_result_json,
)
from inferbench.storage.run_store import (
    SCHEMA_VERSION,
    RunManifest,
    RunStore,
    collect_git_commit,
    collect_hardware_info,
)
from inferbench.telemetry.gpu import GpuSampler, NullGpuSampler, NvidiaSmiGpuSampler
from inferbench.telemetry.loop import TelemetryLoop
from inferbench.workload import WorkloadConfig


def build_http_limits(concurrency_levels: Sequence[int]) -> httpx.Limits:
    """Size httpx connection pool above max concurrency + telemetry headroom."""
    peak_c = max(concurrency_levels) if concurrency_levels else 1
    pool_size = max(100, peak_c + 8)
    return httpx.Limits(
        max_connections=pool_size,
        max_keepalive_connections=pool_size,
    )


def _parse_concurrency(raw: str) -> tuple[int, ...]:
    try:
        values = tuple(int(part.strip()) for part in raw.split(",") if part.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"invalid concurrency list {raw!r}: expected comma-separated positive integers"
        ) from exc
    if not values or any(v < 1 for v in values):
        raise argparse.ArgumentTypeError("all concurrency levels must be >= 1")
    return values


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="inferbench",
        description="Reproducible LLM inference serving and concurrency load-testing testbed",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run a closed-loop concurrency sweep")
    run_p.add_argument("--backend", choices=["vllm", "llama-cpp"], default="vllm")
    run_p.add_argument("--base-url", default="http://127.0.0.1:8000")
    run_p.add_argument(
        "--model",
        default=None,
        help="Model ID (auto-discovered from /v1/models when omitted)",
    )
    run_p.add_argument(
        "--concurrency",
        dest="concurrency_levels",
        type=_parse_concurrency,
        default=(1, 2, 4),
        help="Comma-separated concurrency levels (default: 1,2,4)",
    )
    run_p.add_argument("--num-requests", type=int, default=8)
    run_p.add_argument("--prompt-words", type=int, default=64)
    run_p.add_argument("--max-tokens", type=int, default=64)
    run_p.add_argument("--seed", type=int, default=42)
    run_p.add_argument("--warmup", type=int, default=2)
    run_p.add_argument("--timeout", type=float, default=120.0)
    run_p.add_argument("--telemetry-interval", type=float, default=0.25)
    run_p.add_argument("--output-dir", type=Path, default=Path("runs"))
    run_p.add_argument("--no-gpu-sampler", action="store_true")
    run_p.add_argument("--no-ignore-eos", action="store_true")

    rep_p = sub.add_parser("report", help="Rebuild summary.json and Markdown report from a run dir")
    rep_p.add_argument("run_dir", type=Path, help="Path to a RunStore directory")
    rep_p.add_argument(
        "--markdown-out",
        type=Path,
        default=None,
        help="Optional path to write Markdown report",
    )
    rep_p.add_argument(
        "--no-write-json",
        action="store_true",
        help="Print report without writing summary.json into run_dir",
    )

    diff_p = sub.add_parser("diff", help="Compare two saved benchmark run directories")
    diff_p.add_argument("run_a", type=Path, help="Baseline run directory (A)")
    diff_p.add_argument("run_b", type=Path, help="Comparison run directory (B)")
    diff_p.add_argument("--json", dest="as_json", action="store_true", help="Output JSON diff")

    slo_p = sub.add_parser(
        "find-slo",
        help="Search max concurrency C* under latency/error SLOs and diagnose bottleneck",
    )
    slo_p.add_argument("--backend", choices=["vllm", "llama-cpp"], default="vllm")
    slo_p.add_argument("--base-url", default="http://127.0.0.1:8000")
    slo_p.add_argument(
        "--model",
        default=None,
        help="Model ID (auto-discovered from /v1/models when omitted)",
    )
    slo_p.add_argument("--slo-ttft-p95", type=float, default=500.0)
    slo_p.add_argument("--slo-itl-p95", type=float, default=50.0)
    slo_p.add_argument("--slo-max-error-rate", type=float, default=0.0)
    slo_p.add_argument("--decode-metric", choices=["itl", "tpot"], default="itl")
    slo_p.add_argument("--max-concurrency", type=int, default=32)
    slo_p.add_argument("--min-requests", type=int, default=8)
    slo_p.add_argument("--waves", type=int, default=2)
    slo_p.add_argument("--confirm-retries", type=int, default=0)
    slo_p.add_argument("--kv-threshold", type=float, default=0.85)
    slo_p.add_argument("--prompt-words", type=int, default=64)
    slo_p.add_argument("--max-tokens", type=int, default=64)
    slo_p.add_argument("--seed", type=int, default=42)
    slo_p.add_argument("--warmup", type=int, default=2)
    slo_p.add_argument("--timeout", type=float, default=120.0)
    slo_p.add_argument("--telemetry-interval", type=float, default=0.25)
    slo_p.add_argument("--output-dir", type=Path, default=Path("runs"))
    slo_p.add_argument("--no-gpu-sampler", action="store_true")
    slo_p.add_argument("--no-ignore-eos", action="store_true")

    return parser.parse_args(argv)


def _fmt_opt(val: float | None, fmt: str = ".1f", suffix: str = "") -> str:
    if val is None:
        return "n/a"
    return f"{val:{fmt}}{suffix}"


def format_summary_table(summaries: list[ConcurrencySummary]) -> str:
    headers = [
        "C",
        "OK/Tot",
        "TTFT p50",
        "TTFT p95",
        "ITL p50",
        "ITL p95",
        "tok/s",
        "req/s",
        "KV% peak",
        "VRAM MiB",
    ]
    rows: list[list[str]] = []
    for s in summaries:
        ok = s.total_requests - s.failed_requests
        kv_pct = s.peak_kv_cache_perc * 100.0 if s.peak_kv_cache_perc is not None else None
        rows.append(
            [
                str(s.concurrency),
                f"{ok}/{s.total_requests}",
                _fmt_opt(s.ttft_p50_ms, ".1f", "ms"),
                _fmt_opt(s.ttft_p95_ms, ".1f", "ms"),
                _fmt_opt(s.itl_p50_ms, ".1f", "ms"),
                _fmt_opt(s.itl_p95_ms, ".1f", "ms"),
                _fmt_opt(s.output_tok_per_s, ".1f"),
                _fmt_opt(s.req_per_s, ".2f"),
                _fmt_opt(kv_pct, ".2f", "%"),
                str(s.peak_vram_used_mib) if s.peak_vram_used_mib is not None else "n/a",
            ]
        )

    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
    sep = "  "
    lines = [
        sep.join(h.rjust(widths[i]) for i, h in enumerate(headers)),
        sep.join("-" * w for w in widths),
    ]
    for row in rows:
        lines.append(sep.join(row[i].rjust(widths[i]) for i in range(len(headers))))
    return "\n".join(lines)


def _build_adapter(backend: str, base_url: str) -> BackendAdapter:
    if backend == "vllm":
        return VllmAdapter(base_url=base_url)
    if backend == "llama-cpp":
        return LlamaCppAdapter(base_url=base_url)
    raise ValueError(f"Unsupported backend: {backend}")


async def execute_run(
    args: argparse.Namespace,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    gpu_sampler: GpuSampler | None = None,
) -> tuple[RunStore, list[ConcurrencySummary]]:
    """Run one full benchmark sweep and persist all raw artifacts."""
    adapter = _build_adapter(args.backend, args.base_url)
    sampler: GpuSampler = (
        gpu_sampler
        if gpu_sampler is not None
        else (NullGpuSampler() if args.no_gpu_sampler else NvidiaSmiGpuSampler())
    )

    client_kwargs: dict[str, object] = {"limits": build_http_limits(args.concurrency_levels)}
    if transport is not None:
        client_kwargs["transport"] = transport

    async with httpx.AsyncClient(**client_kwargs) as client:  # type: ignore[arg-type]
        if not await adapter.health_check(client):
            raise RuntimeError(f"Serving backend at {adapter.base_url} is not healthy")

        server_meta = await adapter.server_metadata(client)
        model_id = args.model or server_meta.model_id

        workload_cfg = WorkloadConfig(
            model=model_id,
            seed=args.seed,
            num_requests=args.num_requests,
            prompt_words=args.prompt_words,
            max_tokens=args.max_tokens,
            ignore_eos=not args.no_ignore_eos,
        )
        sweep_cfg = SweepConfig(
            workload=workload_cfg,
            concurrency_levels=args.concurrency_levels,
            warmup_requests=args.warmup,
            timeout_s=args.timeout,
        )

        store = RunStore.create(args.output_dir)
        manifest = RunManifest(
            schema_version=SCHEMA_VERSION,
            run_id=store.run_id,
            created_at_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            git_commit=collect_git_commit(),
            hardware=collect_hardware_info(),
            server=server_meta,
            workload=workload_cfg,
            concurrency_levels=sweep_cfg.concurrency_levels,
            warmup_requests=sweep_cfg.warmup_requests,
        )
        store.write_manifest(manifest)

        tel_loop = TelemetryLoop(
            client=client,
            adapter=adapter,
            gpu_sampler=sampler,
            store=store,
            interval_s=args.telemetry_interval,
        )

        async def on_start(c: int) -> None:
            await tel_loop.start(concurrency=c)

        async def on_end(_: int) -> None:
            await tel_loop.stop()

        result = await run_sweep(
            client=client,
            adapter=adapter,
            store=store,
            config=sweep_cfg,
            on_step_start=on_start,
            on_step_end=on_end,
        )

    summaries = summarize_run(
        store.read_requests(),
        store.read_telemetry(),
        step_durations_s=result.step_durations_s,
    )
    return store, summaries


async def execute_find_slo(
    args: argparse.Namespace,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    gpu_sampler: GpuSampler | None = None,
) -> tuple[RunStore, SloSearchResult]:
    """Run automated SLO knee search, persist RunStore + summary.json + slo_result.json."""
    adapter = _build_adapter(args.backend, args.base_url)
    sampler: GpuSampler = (
        gpu_sampler
        if gpu_sampler is not None
        else (NullGpuSampler() if args.no_gpu_sampler else NvidiaSmiGpuSampler())
    )

    targets = SloTargets(
        ttft_p95_ms=args.slo_ttft_p95,
        itl_p95_ms=args.slo_itl_p95,
        max_error_rate=args.slo_max_error_rate,
        decode_metric=args.decode_metric,
    )
    search_cfg = SloSearchConfig(
        targets=targets,
        max_concurrency=args.max_concurrency,
        min_requests=args.min_requests,
        waves=args.waves,
        confirm_retries=args.confirm_retries,
        kv_saturation_threshold=args.kv_threshold,
    )

    client_kwargs: dict[str, object] = {
        "limits": build_http_limits((args.max_concurrency,))
    }
    if transport is not None:
        client_kwargs["transport"] = transport

    async with httpx.AsyncClient(**client_kwargs) as client:  # type: ignore[arg-type]
        if not await adapter.health_check(client):
            raise RuntimeError(f"Serving backend at {adapter.base_url} is not healthy")

        server_meta = await adapter.server_metadata(client)
        model_id = args.model or server_meta.model_id

        base_workload = WorkloadConfig(
            model=model_id,
            seed=args.seed,
            num_requests=args.min_requests,
            prompt_words=args.prompt_words,
            max_tokens=args.max_tokens,
            ignore_eos=not args.no_ignore_eos,
        )

        store = RunStore.create(args.output_dir)
        manifest = RunManifest(
            schema_version=SCHEMA_VERSION,
            run_id=store.run_id,
            created_at_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            git_commit=collect_git_commit(),
            hardware=collect_hardware_info(),
            server=server_meta,
            workload=base_workload,
            concurrency_levels=(),
            warmup_requests=args.warmup,
        )
        store.write_manifest(manifest)

        await run_warmup(
            client=client,
            adapter=adapter,
            store=store,
            workload=base_workload,
            warmup_requests=args.warmup,
            timeout_s=args.timeout,
        )

        tel_loop = TelemetryLoop(
            client=client,
            adapter=adapter,
            gpu_sampler=sampler,
            store=store,
            interval_s=args.telemetry_interval,
        )

        async def on_start(c: int) -> None:
            await tel_loop.start(concurrency=c)

        async def on_end(_: int) -> None:
            await tel_loop.stop()

        async def probe_fn(
            concurrency: int, num_requests: int, probe_idx: int
        ) -> ConcurrencySummary:
            step_workload = replace(base_workload, num_requests=num_requests)
            tel_before = len(store.read_telemetry())
            records, duration_s = await run_concurrency_step(
                client=client,
                adapter=adapter,
                store=store,
                workload=step_workload,
                concurrency=concurrency,
                prefix_tag=f"c{concurrency}-p{probe_idx}",
                timeout_s=args.timeout,
                on_step_start=on_start,
                on_step_end=on_end,
            )
            step_telemetry = store.read_telemetry()[tel_before:]
            summaries = summarize_run(
                records,
                step_telemetry,
                step_durations_s={concurrency: duration_s},
            )
            return summaries[0]

        slo_result = await search_slo_knee(
            probe_fn,
            search_cfg,
            run_id=store.run_id,
            backend=server_meta.backend,
            model_id=model_id,
        )

        probed_levels = tuple(sorted({p.concurrency for p in slo_result.probes}))
        store.write_manifest(replace(manifest, concurrency_levels=probed_levels))

    report = build_report(store.run_dir)
    write_summary_json(store.run_dir, report)
    write_slo_result_json(store.run_dir, slo_result)
    return store, slo_result


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.command == "run":
        try:
            store, summaries = asyncio.run(execute_run(args))
        except RuntimeError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(format_summary_table(summaries))
        print(f"\nRun artifacts written to: {store.run_dir}")
        return 0
    if args.command == "report":
        try:
            report = build_report(args.run_dir)
        except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        if not args.no_write_json:
            write_summary_json(args.run_dir, report)
        md = format_report_markdown(report)
        if args.markdown_out is not None:
            args.markdown_out.write_text(md, encoding="utf-8")
        print(md, end="")
        return 0
    if args.command == "diff":
        try:
            diff = diff_runs(args.run_a, args.run_b)
        except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        if args.as_json:
            print(json.dumps(diff.to_dict(), indent=2))
        else:
            print(format_diff_markdown(diff), end="")
        return 0
    if args.command == "find-slo":
        try:
            store, slo_result = asyncio.run(execute_find_slo(args))
        except (RuntimeError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(format_slo_markdown(slo_result), end="")
        print(f"\nRun and SLO artifacts written to: {store.run_dir}")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
