# Nebius AI Cloud Runbook & Extension Handoff

InferBench's `BackendAdapter` and optional `GpuSampler` boundary (ADR 0002) lets the exact same CLI and Interactive Explorer target remote **Nebius AI Cloud** GPU instances (H100, H200, L40S, single-GPU or multi-GPU Tensor Parallelism) without changing the load harness.

## Running InferBench against a Nebius AI Cloud GPU VM

### 1. Launch vLLM on the Nebius GPU instance

Single-GPU example (H100 80 GB):

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --dtype bfloat16 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90 \
  --host 127.0.0.1 \
  --port 8000
```

Multi-GPU Tensor Parallel example (2x H100):

```bash
vllm serve Qwen/Qwen2.5-32B-Instruct \
  --tensor-parallel-size 2 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90 \
  --host 127.0.0.1 \
  --port 8000
```

### 2. Connect safely via SSH port-forwarding (or run InferBench directly on the VM)

From your local workstation (avoid exposing an unauthenticated port publicly):

```bash
ssh -N -L 8000:127.0.0.1:8000 <user>@<nebius-vm-ip>
```

Verify health and Prometheus metrics through the tunnel:

```bash
curl -sf http://127.0.0.1:8000/health && echo "OK"
curl -sf http://127.0.0.1:8000/metrics | grep -E "^vllm:(kv_cache_usage_perc|num_requests_waiting|num_preemptions_total)"
```

### 3. Run `inferbench` with `--no-gpu-sampler`

When driving a remote VM from your workstation, pass `--no-gpu-sampler` so `NullGpuSampler` is used instead of local `nvidia-smi` (server `/metrics` KV-cache, queue depth, and preemption telemetry still flow normally over HTTP):

```bash
inferbench find-slo \
  --backend vllm \
  --base-url http://127.0.0.1:8000 \
  --no-gpu-sampler \
  --slo-ttft-p95 500 \
  --slo-itl-p95 35 \
  --max-concurrency 64 \
  --min-requests 16 \
  --waves 2 \
  --confirm-retries 1 \
  --prompt-words 512 \
  --max-tokens 128 \
  --output-dir ./runs-nebius
```

*Tip:* For zero-network-jitter measurements on large multi-GPU clusters, install `inferbench` directly on the Nebius VM (omit `--no-gpu-sampler` to also record host GPU VRAM/utilization) and pull only the exported `summary.json` and `slo_result.json` back to drop into the Interactive Explorer.

---

## Planned Nebius AI Builder Hackathon extensions (handoff notes)

Target window: post-Syntax Hacks through **March 11, 2027 (12:00 PM PST)**.

The Vite + React + TypeScript explorer (`web/`) and swappable `BackendAdapter` contract were structured specifically to support four high-impact Nebius extensions without rewriting core modules:

1. **`TokenFactoryAdapter` (`src/inferbench/adapters/token_factory.py`):**
   - Implement `BackendAdapter` for **Nebius Token Factory** (OpenAI-compatible API with bearer auth via `NEBIUS_API_KEY` env var, `scrape_metrics() -> None` degrading cleanly with `telemetry_limitations`).
   - Enables direct `inferbench diff` and `inferbench find-slo` comparisons between self-hosted Nebius AI Cloud GPUs and managed Nebius Token Factory endpoints.
2. **Multi-GPU Tensor Parallelism & KV-cache FP8 campaign:**
   - Benchmark `1x H100` vs. `2x H100 (TP=2)` and `--kv-cache-dtype fp8` on Nebius AI Cloud to measure NVLink/NCCL AllReduce overhead vs. KV-pool capacity gain.
3. **Self-Host vs. Token Factory Break-Even Calculator (in `web/`):**
   - Add a cost tab accepting Nebius GPU hourly pricing (`$/hr`), Token Factory pricing (`$/1M input & output tokens`), target workload mix, and measured SLO-compliant throughput at `C*`.
   - Computes exact **cost per million tokens at `C*`** and the **QPS / monthly token break-even point** where renting a dedicated Nebius GPU beats serverless Token Factory.
4. **Live Nebius Token Factory Mini-Probe (`/api/probe` serverless proxy):**
   - Deploy `web/dist/` to **Cloudflare Pages** or **Vercel** (same Vite build, zero rewrite) with a rate-limited serverless function `/api/probe` holding `NEBIUS_API_KEY` server-side.
   - Lets judges fire a live streaming prompt against Nebius Token Factory from the browser and compare live TTFT/ITL directly against recorded Nebius GPU curves.
