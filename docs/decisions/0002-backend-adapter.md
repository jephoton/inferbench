# ADR 0002: Swappable BackendAdapter contract and telemetry boundary

- **Status:** Accepted
- **Date:** 2026-12-20
- **Issue:** [#2 — Choose starter model and swappable BackendAdapter contract](https://github.com/jephoton/inferbench/issues/2)
- **Evidence:** [#1 — WSL2 vLLM serving spike](https://github.com/jephoton/inferbench/issues/1)

## Context and problem

The load harness must run reproducible concurrency sweeps against local vLLM in WSL2 first, prove backend swappability (for example `llama.cpp`) in M2, and stay adaptable to remote Nebius AI Cloud GPU endpoints in a later hackathon—without building Nebius-specific adapters prematurely. In `#1`, we observed four concrete serving details that shape this boundary:
1. `nvidia-smi` VRAM stays flat (`13,680–13,682 MiB`) after vLLM pre-allocates its KV cache, so real memory pressure requires scraping `vllm:kv_cache_usage_perc`, `vllm:num_requests_waiting`, and `vllm:num_preemptions_total`.
2. vLLM V1 renamed legacy `vllm:gpu_cache_usage_perc` to `vllm:kv_cache_usage_perc`.
3. vLLM V1 enables `enable_prefix_caching=True` by default, which can distort TTFT if identical prompts repeat across concurrent requests.
4. On remote endpoints, local host `nvidia-smi` is unavailable and `/metrics` may not be exposed.

## Decision criteria

1. **Swappability without YAGNI:** Keep inference request building, health/metadata discovery, and server metrics parsing behind a narrow adapter interface so adding `llama.cpp` or a future Nebius endpoint requires zero changes to the load harness or reporter, without writing unused remote adapters today.
2. **Measurement accuracy and reproducibility:** Control prompt and output token lengths cleanly across backends and prevent accidental prefix-cache hits in baseline sweeps.
3. **Graceful telemetry degradation:** Missing local GPU telemetry or unavailable server `/metrics` must degrade cleanly to `None` / unavailable rather than failing a benchmark run.

## Options considered

### 1. Inference endpoint

- **`POST /v1/completions` behind `BackendAdapter.build_request()` (selected):** Sends raw prompt text with exact token control and no server-injected chat-template overhead. Because `BackendAdapter.build_request()` returns both the path and JSON payload, a future adapter targeting a chat-only remote API (for example, a managed Nebius endpoint) can use `/v1/chat/completions` without changing the harness.
- **`POST /v1/chat/completions` as default (rejected for local baseline):** Applies model- and server-specific chat templates on the server, adding hidden system/role tokens that vary across engines and distort prompt token counts and TTFT.
- **Build both `/v1/completions` and Nebius `/v1/chat/completions` adapters now (rejected — YAGNI):** Adds untested remote code paths before M1 even runs locally.

### 2. Output length and prefix-cache control

- **Baseline sweeps with `ignore_eos=true` and unique deterministic prompt prefixes (selected):**
  - `ignore_eos=true` (with fixed `max_tokens`) forces every request to decode the exact target length, eliminating length-variance noise between concurrency levels (verified in `#1`: 2 tokens with `ignore_eos=false` vs. 32 tokens with `ignore_eos=true`).
  - Unique deterministic prefixes prepended at the **start** of each prompt force full prefill compute across every backend regardless of server flags, and `vllm:prefix_cache_hits_total` is captured in telemetry to verify zero accidental hits.
- **Natural EOS stopping by default (rejected for baseline):** High output-length variance across prompts makes concurrency sweeps noisy; remains configurable per workload spec (`ignore_eos: bool = True`).
- **Rely solely on server flag `--no-enable-prefix-caching` (rejected as sole mechanism):** Only controls local vLLM and does not carry over to servers where we do not own launch flags; client-side unique prefixes work everywhere.

### 3. Telemetry ownership and package structure

- **Option 3A — Split `BackendAdapter` + separate optional `GpuSampler` (selected):**
  - `BackendAdapter` owns engine-specific HTTP interactions: `health_check()`, `server_metadata()`, `build_request()`, and optional `scrape_metrics() -> ServerMetricsSnapshot | None`.
  - `GpuSampler` is an independent optional component (`NvidiaSmiGpuSampler` for local runs, `NullGpuSampler` for remote endpoints or environments without `nvidia-smi`).
  - Local vLLM and local `llama.cpp` reuse one `GpuSampler`, and a future remote vLLM instance reuses `VllmAdapter` with `NullGpuSampler`.
- **Option 3B — Embed `nvidia-smi` polling inside each `BackendAdapter` (rejected):** Duplicates GPU polling across adapters and conflates engine choice with host location (local vs. remote).
- **Option 3C — Rely solely on server `/metrics`, no `GpuSampler` (rejected):** Loses local GPU VRAM and utilization telemetry on engines that do not expose raw VRAM bytes in `/metrics`.

### 4. Package naming and layout

- Python package name: **`inferbench`** (`src/inferbench/` with `pyproject.toml`, `httpx`, `pytest`, `ruff`), matching the renamed GitHub repository `jephoton/inferbench`.

## Decision and rationale

Implement the `inferbench` package around two narrow protocols:
1. **`BackendAdapter` (`src/inferbench/adapters/base.py`):**
   - `name: str`
   - `async def health_check(client) -> bool`
   - `async def server_metadata(client) -> ServerMetadata`
   - `def build_request(spec: InferenceRequestSpec) -> PreparedRequest` (defaults to `/v1/completions`, `stream=True`, `stream_options={"include_usage": True}`, `ignore_eos=spec.ignore_eos`)
   - `async def scrape_metrics(client) -> ServerMetricsSnapshot | None` (returns `None` cleanly if `/metrics` is unreachable or returns non-200)
2. **`GpuSampler` (`src/inferbench/telemetry/gpu.py`):**
   - `def sample() -> GpuSample | None`
   - `NvidiaSmiGpuSampler` parses `nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits` and returns `None` cleanly if `nvidia-smi` is missing or exits non-zero.
   - `NullGpuSampler` always returns `None` for remote targets or unit tests.

## Consequences

- The M1 load harness depends only on `BackendAdapter`, `GpuSampler`, and the shared dataclasses in `inferbench.types`.
- Adding `llama.cpp` in M2 or a Nebius endpoint later requires implementing one new `BackendAdapter` subclass without touching harness, timing, or reporting code.
- Any SSE parser built in M1 must skip trailing empty-`choices` usage chunks (documented in `#1`) when computing ITL.
