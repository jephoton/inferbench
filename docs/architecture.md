# Architecture

> Status: Live architecture reflecting M0 (`#1`–`#2`), M1 (`#5`–`#7`), and M2 (`#11`–`#12`); planned M2 `#13` and M3 components are marked explicitly.

## Goal

Serve one small LLM locally and run reproducible concurrency load tests that measure:
- Time to first token (TTFT), reported as percentiles (`p50`, `p95`, `p99`)
- Inter-token latency (ITL `p50`, `p95`, `p99`) and derived time per output token (TPOT `p50`, `p95`)
- Throughput: output tokens/s and completed requests/s
- Memory usage: host GPU VRAM (`nvidia-smi`) and server KV-cache / scheduler metrics (`/metrics`)

The serving backend stays swappable behind `BackendAdapter` so the exact same workload, SSE harness, telemetry loop, `RunStore`, and reporting pipeline target local vLLM (WSL2), local `llama.cpp` (`llama-server`), or future remote Nebius AI Cloud GPUs with zero harness changes.

## Implemented pipeline and issue map

This diagram maps each pipeline stage to its Python module and the GitHub issue that built it, helping track ownership and module boundaries as M2/M3 grow.

```mermaid
flowchart LR
    W["workload.py (#5)<br/>Seeded prompts + unique prefixes"] --> H["harness/ (#6, ADR 0003)<br/>Closed-loop C workers + SSE parser"]
    H <--> A["adapters/ (#2, #12, ADR 0002)<br/>BackendAdapter: VllmAdapter | LlamaCppAdapter"]
    A <--> S["Serving Engine<br/>vLLM (WSL2) | llama-server | future Nebius"]
    H --> R["storage/run_store.py (#5)<br/>manifest.json + requests.jsonl + telemetry.jsonl"]
    T["telemetry/ (#2, #7)<br/>TelemetryLoop + optional GpuSampler"] --> R
    A -. "/metrics (optional)" .-> T
    R --> P["metrics.py & reporting.py (#7, #11)<br/>inferbench report (summary.json) & diff"]
    P --> K["SLO Knee Finder (#13, M2 planned)<br/>inferbench find-slo + bottleneck classifier"]
    P --> E["Static Web Explorer (M3 planned)<br/>Option A Live Link + SLO sliders"]
    K --> E
```

## Components and contracts

1. **Serving backend adapters (`src/inferbench/adapters/`)** — *ADR 0002 (`#2`, `#12`)*
   - `BackendAdapter` protocol isolates `health_check()`, `server_metadata()`, `build_request()`, and optional `scrape_metrics() -> ServerMetricsSnapshot | None`.
   - `VllmAdapter` (`--backend vllm`) parses vLLM V1 `/metrics` (`vllm:kv_cache_usage_perc`, `num_requests_running`, `num_requests_waiting`, `num_preemptions_total`, `prefix_cache_hits_total`).
   - `LlamaCppAdapter` (`--backend llama-cpp`) parses `llama-server` `/v1/models` (`meta.n_ctx`) and `/metrics` (`llamacpp:requests_processing`, `requests_deferred`, `kv_preemptions_total`, `prompt_tokens_cached_total`), degrading cleanly to `None` when `/metrics` is disabled.

2. **Workload generator (`src/inferbench/workload.py`)** — *`#5`*
   - Deterministic per-request SHA-256-seeded prompts with unique leading prefixes (`[c1-0001 seed-42] ...`, `[warmup-0001 ...]`) and configurable word count + `max_tokens`.

3. **Async SSE load harness (`src/inferbench/harness/`)** — *ADR 0003 (`#6`)*
   - `sse.py`: backend-agnostic SSE client measuring client `ttft_ms` and raw per-token `itl_ms`, skipping trailing empty-`choices`/empty-`text` usage chunks and `[DONE]`, preserving partial timings on HTTP/timeout errors without aborting sweeps.
   - `runner.py`: closed-loop fixed-concurrency `C` async workers, one-time pre-sweep warmup (`is_warmup=True`), unique per-step `prefix_tag`, and async `on_step_start`/`on_step_end` lifecycle hooks.

4. **Telemetry samplers (`src/inferbench/telemetry/`)** — *ADR 0002 (`#2`, `#7`)*
   - `GpuSampler`: optional `NvidiaSmiGpuSampler` (local host VRAM/utilization) or `NullGpuSampler` (remote targets).
   - `TelemetryLoop`: polls `adapter.scrape_metrics()` and offloads `gpu_sampler.sample()` via `asyncio.to_thread` so synchronous `nvidia-smi` never blocks the SSE event loop; brackets every concurrency step with start and end samples for accurate Prometheus counter deltas.

5. **Run store and rebuildable reporting (`src/inferbench/storage/`, `metrics.py`, `reporting.py`, `cli.py`)** — *`#5`, `#7`, `#11`*
   - `RunStore` writes non-overwriting run directories containing `manifest.json` (atomic `os.replace`) and per-line flushed `requests.jsonl` + `telemetry.jsonl` (`schema_version=1`) as the single system of record.
   - `inferbench report` rebuilds deterministic, path-free `summary.json` and Markdown tables (including `TPOT` and data-quality warnings for prefix-cache hits, batched SSE chunks, and errors).
   - `inferbench diff` compares two saved runs (`B - A`) across overlapping concurrencies with explicit workload-mismatch warnings.

## Concurrency sweep sequence

```mermaid
sequenceDiagram
    participant H as Load Harness (runner.py)
    participant A as BackendAdapter (vllm / llama-cpp)
    participant S as Serving Engine
    participant T as TelemetryLoop + GpuSampler

    H->>A: health_check() & server_metadata()
    A->>S: GET /health, GET /v1/models
    S-->>A: ready + model info
    A-->>H: ServerMetadata -> manifest.json

    H->>H: run warmup requests (is_warmup=True)

    loop For each concurrency level C
        H->>T: start(concurrency=C) [initial sample]
        par Closed-loop SSE workers (C)
            H->>S: POST /v1/completions (stream=true)
            S-->>H: SSE chunks -> requests.jsonl
        and Periodic telemetry
            T->>S: GET /metrics (optional via adapter)
            T->>T: asyncio.to_thread(gpu_sampler.sample) -> telemetry.jsonl
        end
        H->>T: stop() [final sample]
    end

    H->>H: summarize_run() / inferbench report & diff
```
