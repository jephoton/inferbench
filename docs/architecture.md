# Architecture

> Status: Live architecture reflecting completed M0 (`M0-1`..`M0-2`), M1 (`M1-1`..`M1-3`), M2 (`M2-1`..`M2-3`), and M3 (`M3-1`..`M3-2`).

## Goal

Serve one small LLM locally and run reproducible concurrency load tests that measure:
- Time to first token (TTFT), reported as percentiles (`p50`, `p95`, `p99`)
- Inter-token latency (ITL `p50`, `p95`, `p99`) and derived time per output token (TPOT `p50`, `p95`)
- Throughput: output tokens/s and completed requests/s
- Memory usage: host GPU VRAM (`nvidia-smi`) and server KV-cache / scheduler metrics (`/metrics`)

The serving backend stays swappable behind `BackendAdapter` so the exact same workload, SSE harness, telemetry loop, `RunStore`, reporting pipeline, and SLO knee finder target local vLLM (WSL2), local `llama.cpp` (`llama-server`), or future remote Nebius AI Cloud GPUs with zero harness changes.

## Implemented pipeline and milestone map

Each pipeline node is tagged with the milestone slice (`Mx-y`) that built it:

```mermaid
flowchart LR
    W["workload.py (M1-1)<br/>Seeded prompts + unique prefixes"] --> H["harness/ (M1-2, ADR 0003)<br/>Closed-loop C workers + SSE parser"]
    H <--> A["adapters/ (M0-2, M2-2, ADR 0002)<br/>BackendAdapter: VllmAdapter | LlamaCppAdapter"]
    A <--> S["Serving Engine (M0-1, M2-2)<br/>vLLM (WSL2) | llama-server | future Nebius"]
    H --> R["storage/run_store.py (M1-1)<br/>manifest.json + requests.jsonl + telemetry.jsonl"]
    T["telemetry/ (M0-2, M1-3)<br/>TelemetryLoop + optional GpuSampler"] --> R
    A -. "/metrics (optional)" .-> T
    R --> P["metrics.py & reporting.py (M1-3, M2-1)<br/>inferbench report (summary.json) & diff"]
    H --> K["slo.py (M2-3, ADR 0004)<br/>inferbench find-slo + bottleneck classifier"]
    P --> K
    P --> B["benchmarks/ (M3-1)<br/>Controlled AC-powered JSON bundles"]
    K --> B
    B --> E["web/ Static Explorer (M3-2)<br/>React+Vite+Chart.js Live Link + SLO sliders"]
```

## Components and contracts

1. **Serving backend adapters (`src/inferbench/adapters/`)** — *`M0-2` (#2), `M2-2` (#12), ADR 0002*
   - `BackendAdapter` protocol isolates `health_check()`, `server_metadata()`, `build_request()`, and optional `scrape_metrics() -> ServerMetricsSnapshot | None`.
   - `VllmAdapter` (`--backend vllm`) parses vLLM V1 `/metrics` (`vllm:kv_cache_usage_perc`, `num_requests_running`, `num_requests_waiting`, `num_preemptions_total`, `prefix_cache_hits_total`).
   - `LlamaCppAdapter` (`--backend llama-cpp`) parses `llama-server` `/v1/models` (`meta.n_ctx`) and `/metrics` (`llamacpp:requests_processing`, `requests_deferred`, `kv_preemptions_total`, `prompt_tokens_cached_total`), degrading cleanly to `None` when `/metrics` is disabled.

2. **Workload generator (`src/inferbench/workload.py`)** — *`M1-1` (#5)*
   - Deterministic per-request SHA-256-seeded prompts with unique leading prefixes (`[c1-0001 seed-42] ...`, `[warmup-0001 ...]`) and configurable word count + `max_tokens`.

3. **Async SSE load harness (`src/inferbench/harness/`)** — *`M1-2` (#6), ADR 0003*
   - `sse.py`: backend-agnostic SSE client measuring client `ttft_ms` and raw per-token `itl_ms`, skipping trailing empty-`choices`/empty-`text` usage chunks and `[DONE]`, preserving partial timings on HTTP/timeout errors without aborting sweeps.
   - `runner.py`: closed-loop fixed-concurrency `C` async workers (`run_warmup`, `run_concurrency_step`, `run_sweep`), one-time pre-sweep warmup (`is_warmup=True`), unique per-step `prefix_tag`, and async `on_step_start`/`on_step_end` lifecycle hooks.

4. **Telemetry samplers (`src/inferbench/telemetry/`)** — *`M0-2` (#2), `M1-3` (#7), ADR 0002*
   - `GpuSampler`: optional `NvidiaSmiGpuSampler` (local host VRAM/utilization) or `NullGpuSampler` (remote targets).
   - `TelemetryLoop`: polls `adapter.scrape_metrics()` and offloads `gpu_sampler.sample()` via `asyncio.to_thread` so synchronous `nvidia-smi` never blocks the SSE event loop; brackets every concurrency step with start and end samples for accurate Prometheus counter deltas.

5. **Run store and rebuildable reporting (`src/inferbench/storage/`, `metrics.py`, `reporting.py`, `cli.py`)** — *`M1-1` (#5), `M1-3` (#7), `M2-1` (#11)*
   - `RunStore` writes non-overwriting run directories containing `manifest.json` (atomic `os.replace`) and per-line flushed `requests.jsonl` + `telemetry.jsonl` (`schema_version=1`) as the single system of record.
   - `inferbench report` rebuilds deterministic, path-free `summary.json` and Markdown tables (including `TPOT`, waiting/preemption peaks, and data-quality warnings for prefix-cache hits, batched SSE chunks, errors, and preemptions).
   - `inferbench diff` compares two saved runs (`B - A`) across overlapping concurrencies with explicit workload-mismatch warnings.

6. **Automated SLO knee finder and bottleneck classifier (`src/inferbench/slo.py`)** — *`M2-3` (#13), ADR 0004*
   - `inferbench find-slo` runs galloping search (exponential ramp `1, 2, 4, ...` + binary search) with dynamic per-probe sizing `N(C) = max(min_requests, waves * C)` and unique per-probe prefix tags (`c{C}-p{probe_idx}`) to locate maximum SLO-compliant concurrency `C*`.
   - Evaluates client-side TTFT p95, ITL/TPOT p95, and error rate across any backend, classifies `C_fail` via a priority-ordered causal rule tree (`error_spike` -> `kv_cache_saturation` -> `prefill_queueing` -> `decode_bandwidth` -> `mixed_saturation`), emits explicit evidence and `telemetry_limitations`, and writes atomic `slo_result.json` alongside `RunStore` artifacts and `summary.json`.

7. **Exported benchmark bundles and static Interactive Explorer (`benchmarks/`, `web/`, `.github/workflows/pages.yml`)** — *`M3-1` (#17), `M3-2` (#18)*
   - `benchmarks/index.json` catalogs clean, path-free `summary.json` and `slo_result.json` bundles validated by `tests/test_benchmarks_bundle.py`.
   - `web/` (Vite + React + TypeScript + Chart.js) bundles repo-root `benchmarks/` at build time without duplicating JSON in git, re-evaluates SLO targets client-side in `web/src/lib/sloEval.ts` (parity-tested via Vitest against live M3-1 JSONs), renders Pareto, scaling, and diff views, and supports client-side JSON drag-and-drop.

## Concurrency sweep and SLO search sequence

```mermaid
sequenceDiagram
    participant H as Harness / SLO Finder (runner.py, slo.py)
    participant A as BackendAdapter (vllm / llama-cpp)
    participant S as Serving Engine
    participant T as TelemetryLoop + GpuSampler

    H->>A: health_check() & server_metadata()
    A->>S: GET /health, GET /v1/models
    S-->>A: ready + model info
    A-->>H: ServerMetadata -> manifest.json

    H->>H: run_warmup() (is_warmup=True)

    loop Fixed sweep C or galloping search probe C
        H->>T: start(concurrency=C) [initial sample]
        par Closed-loop SSE workers (C)
            H->>S: POST /v1/completions (stream=true)
            S-->>H: SSE chunks -> requests.jsonl
        and Periodic telemetry
            T->>S: GET /metrics (optional via adapter)
            T->>T: asyncio.to_thread(gpu_sampler.sample) -> telemetry.jsonl
        end
        H->>T: stop() [final sample]
        H->>H: summarize_run() & evaluate_step() (find-slo)
    end

    H->>H: write summary.json (+ slo_result.json for find-slo)
```
