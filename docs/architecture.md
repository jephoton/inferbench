# Architecture (provisional)

> Status: Provisional for M0/M1. Revisit as spike and benchmark evidence arrives.

## Goal

Serve one small LLM locally and run a reproducible concurrency load test that measures:
- Time to first token (TTFT), reported as percentiles (`p50`, `p95`, `p99`)
- Inter-token latency (ITL), reported as percentiles (`p50`, `p95`, `p99`)
- Throughput: output tokens/s and completed requests/s
- Memory usage: GPU VRAM (and backend KV-cache utilization where exposed)

The serving backend must stay swappable so the same load harness and reporting pipeline can target local vLLM (WSL2), local `llama.cpp`, or remote Nebius AI Cloud GPUs without changing workload or analysis code.

## System boundary and components

1. **Serving backend adapter (`BackendAdapter`)**
   - Owns backend-specific details: health check, OpenAI-compatible inference URL, optional local process launch/teardown, and backend-specific Prometheus/status metrics parsing.
   - All backends expose an OpenAI-compatible streaming endpoint (`/v1/chat/completions` or `/v1/completions`).
   - Initial target: `vllm` running in WSL2 Ubuntu on a 16 GB RTX 5000 Ada GPU.
   - Planned swap targets: `llama.cpp` (`llama-server`) and remote OpenAI-compatible endpoints on Nebius AI Cloud.

2. **Workload generator and load harness**
   - Sends deterministic prompt workloads (fixed seed, controlled prompt and output token lengths) across a configured concurrency sweep (for example `C = 1, 2, 4, 8, 16`).
   - Streams Server-Sent Events (SSE) chunks to record exact per-request timestamps: request start, first token arrival (TTFT), each subsequent token delta (ITL), finish time, token counts, and error/timeout status.
   - Runs warmup requests before each concurrency level so cold-start compilation or CUDA graph capture does not skew measurements.

3. **Telemetry sampler**
   - Collects memory and utilization samples in parallel with each concurrency step.
   - Splits into two independent sources:
     - **Server metrics (portable):** scrapes backend `/metrics` (for example vLLM KV-cache utilization, running/waiting request counts, preemptions) over HTTP. Works identically locally and against remote Nebius endpoints.
     - **Host GPU metrics (local/optional):** samples VRAM used/total and GPU utilization via NVML / `nvidia-smi` when running on the same host as the GPU; degrades cleanly to unavailable on remote endpoints without breaking a run.

4. **Run store and reporter**
   - Writes one self-contained directory per benchmark run: `manifest.json` (git commit, hardware info, backend config, model ID/revision, workload config), `requests.jsonl` (per-request raw timings), `telemetry.jsonl` (timestamped memory/KV samples), and `summary.json` / Markdown report + plots.
   - `requests.jsonl` + `telemetry.jsonl` + `manifest.json` are the system of record for a run; summaries and charts are derived and rebuildable from them.

## Main flow (concurrency sweep step)

This diagram helps settle one core boundary decision: how the harness coordinates streaming load, backend-agnostic inference requests, and optional GPU/server telemetry so swapping from local vLLM to `llama.cpp` or a remote Nebius GPU only changes the adapter configuration.

```mermaid
sequenceDiagram
    participant H as Load Harness
    participant A as BackendAdapter
    participant S as Serving Engine (vLLM / llama.cpp / Nebius)
    participant T as Telemetry Sampler

    H->>A: verify_ready() & metadata()
    A->>S: GET /health, GET /v1/models
    S-->>A: ready + model info
    A-->>H: server metadata

    H->>H: run warmup requests

    loop For each concurrency level C
        H->>T: start_sampling(step=C)
        par Concurrent SSE workers (C)
            H->>S: POST /v1/completions (stream=true)
            S-->>H: token chunks (record TTFT, ITL, finish)
        and Periodic telemetry
            T->>S: GET /metrics (optional, via adapter)
            T->>T: sample local GPU VRAM (optional NVML)
        end
        H->>T: stop_sampling(step=C)
        T-->>H: telemetry samples
        H->>H: write requests.jsonl & telemetry.jsonl
    end

    H->>H: compute summary percentiles & rebuildable report
```

## Key assumptions to test early

- **WSL2 vLLM serving stability:** vLLM can run reliably inside WSL2 Ubuntu (Python 3.12 via `uv`) on the RTX 5000 Ada 16 GB GPU with predictable KV-cache memory behavior and low host overhead.
- **SSE timing accuracy:** client-side SSE token arrival timestamps accurately separate TTFT and ITL (watch out for token batching in SSE chunks or `stream_options.include_usage` differences across backends).
- **Reproducible token lengths:** setting `ignore_eos=true` (or equivalent) vs natural stopping changes variance in throughput and ITL; we need to decide which mode to standardize on for apples-to-apples cross-backend sweeps.
