# InferBench

Reproducible LLM inference serving and concurrency load-testing testbed with an automated SLO knee finder, causal bottleneck classifier, and static interactive explorer.

- **Interactive Explorer (Live Link):** https://jephoton.github.io/inferbench/
- **Architecture & ADRs:** [docs/architecture.md](docs/architecture.md) · [docs/decisions/](docs/decisions/)
- **Nebius AI Cloud Runbook & Extension Plan:** [docs/nebius-runbook.md](docs/nebius-runbook.md)

## Why InferBench

Standard load generators output raw latency tables and leave engineers guessing why tail latency broke. InferBench pairs a backend-swappable async SSE harness (`vLLM`, `llama.cpp`, or remote OpenAI-compatible endpoints) with:

1. **Automated SLO Knee Finder (`inferbench find-slo`):** Uses galloping search (exponential ramp + binary search) with dynamic per-probe request sizing `N(C) = max(min_requests, waves * C)` to locate maximum SLO-compliant concurrency `C*` in `O(log C_max)` probes.
2. **Causal Bottleneck Classifier:** Diagnoses *why* `C_fail` broke SLO (`error_spike`, `kv_cache_saturation`, `prefill_queueing`, `decode_bandwidth`, or `mixed_saturation`) with explicit numeric evidence and graceful `telemetry_limitations` when server `/metrics` are partial or absent.
3. **Rebuildable Artifacts & Interactive Explorer:** Writes append-only `RunStore` JSONL records as the single system of record, rebuilds deterministic path-free `summary.json` / `slo_result.json` bundles, and renders live Pareto curves, run diffs, and interactive SLO sliders in a zero-backend React web app (including client-side JSON drag-and-drop).

## Controlled benchmark highlights (16 GB RTX 5000 Ada, WSL2)

All comparative sweeps ran back-to-back on AC power (`C = 1..16`, `16` req/step, `128` prompt words, `64` max tokens, `seed = 42`, `0` errors, `0` prefix-cache hits). Exported JSON bundles live in [`benchmarks/`](benchmarks/index.json).

| Experiment | Backend / Model | Peak Throughput (`C = 16`) | TTFT p95 (`C = 16`) | ITL p95 (`C = 16`) | VRAM / KV% |
|---|---|---:|---:|---:|---:|
| Engine comparison | `vllm` / `Qwen2.5-3B-Instruct` (BF16) | `742.2 tok/s` | `289.5ms` | `19.9ms` | `13,868 MiB` / `2.15%` |
| Engine comparison | `llama-cpp` / `Qwen2.5-3B-Instruct` (F16) | `418.3 tok/s` | `781.9ms` | `29.5ms` | `7,428 MiB` / `n/a` |
| Quantization scaling | `vllm` / `Qwen2.5-7B-Instruct-FP8-dynamic` | `548.2 tok/s` | `474.8ms` | `26.3ms` | `13,778 MiB` / `5.56%` |

### Live `inferbench find-slo` bottleneck regimes verified

| Run | Target SLOs | `C*` (`tok/s`) | `C_fail` | Diagnosed Bottleneck |
|---|---|---:|---:|---|
| vLLM 3B BF16 | TTFT <= 250ms, ITL <= 35ms | `11` (`551.7 tok/s`) | `12` | `prefill_queueing` |
| `llama.cpp` 3B F16 | TTFT <= 250ms, ITL <= 35ms | `4` (`186.5 tok/s`) | `5` | `decode_bandwidth` (+ `telemetry_limitations`) |
| vLLM 7B FP8 (long prompt) | TTFT <= 3000ms, ITL <= 150ms | `22` (`460.0 tok/s`) | `23` | `kv_cache_saturation` (`92.62%` KV) |

## Quick start (CLI)

Install the lightweight dev/CLI environment (Python 3.12+):

```bash
uv venv --python 3.12 "$HOME/.venvs/inferbench-dev"
uv pip install --python "$HOME/.venvs/inferbench-dev/bin/python" -e ".[dev]"
```

Run a reproducible concurrency sweep against a running vLLM or `llama-server` endpoint:

```bash
inferbench run \
  --backend vllm \
  --base-url http://127.0.0.1:8000 \
  --concurrency 1,2,4,8,16 \
  --num-requests 16 --prompt-words 128 --max-tokens 64 --seed 42 \
  --output-dir "$HOME/inferbench-runs"
```

Find the maximum SLO-compliant concurrency `C*` and diagnose the knee:

```bash
inferbench find-slo \
  --backend vllm \
  --base-url http://127.0.0.1:8000 \
  --slo-ttft-p95 250 --slo-itl-p95 35 \
  --max-concurrency 16 --min-requests 8 --waves 2 --confirm-retries 1 \
  --prompt-words 128 --max-tokens 64 \
  --output-dir "$HOME/inferbench-runs"
```

Rebuild deterministic reports or compare two saved runs:

```bash
inferbench report "$HOME/inferbench-runs/<run_id>"
inferbench diff "$HOME/inferbench-runs/<run_a>" "$HOME/inferbench-runs/<run_b>"
```

## Quick start (Interactive Web Explorer)

```bash
cd web
npm install
npm test
npm run dev      # serves explorer locally using repo-root benchmarks/
npm run build    # compiles static bundle + benchmarks/ into web/dist/
```

## Verification

```bash
pytest -v                # 60 Python unit + benchmark-bundle validation tests
ruff check src tests     # linting
cd web && npm test && npm run build   # TypeScript SLO parity tests + production build
```

## Credits and disclosures

- **Inference engines & models:** [vLLM](https://github.com/vllm-project/vllm), [llama.cpp](https://github.com/ggml-org/llama.cpp), Qwen2.5-3B-Instruct (Alibaba Qwen Team), RedHatAI/Qwen2.5-7B-Instruct-FP8-dynamic, and bartowski/Qwen2.5-3B-Instruct-GGUF.
- **Python & frontend libraries:** `httpx`, `pytest`, `pytest-asyncio`, `ruff`, `React`, `Vite`, `TypeScript`, `Vitest`, and `Chart.js`.
- **AI-assisted development:** Designed, implemented, and reviewed interactively using AI coding assistants (Antigravity / Gemini and Claude) following an issue-based ADR and sprint-review workflow.
