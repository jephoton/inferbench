# Current state

- **Scoping level:** `guided`
- **Active issue:** None — Milestones M0–M3 complete (Syntax Hacks submission ready; Live Link: https://jephoton.github.io/inferbench/)
- **Project board:** [InferBench](https://github.com/users/jephoton/projects/1)
- **Active decision records:**
  - [ADR 0001 — Starter model and precision](decisions/0001-starter-model.md) (Accepted)
  - [ADR 0002 — Swappable BackendAdapter contract and telemetry boundary](decisions/0002-backend-adapter.md) (Accepted)
  - [ADR 0003 — Closed-loop load-generation model, warmup, and SSE timing rules](decisions/0003-load-harness-model.md) (Accepted)
  - [ADR 0004 — Automated SLO knee finder and bottleneck classifier](decisions/0004-slo-knee-finder.md) (Accepted)

## Environment baseline (verified)

- **Primary dev host:** WSL2 Ubuntu 26.04.1 LTS dev environment (62 GiB RAM allocated to WSL2)
- **GPU:** NVIDIA RTX 5000 Ada Generation Laptop GPU, 16,376 MiB VRAM, compute capability 8.9, driver 596.71 (CUDA 13.2)
- **WSL2:** Ubuntu 26.04.1 LTS (WSL 2), GPU passthrough verified (`nvidia-smi` inside WSL2 reports the RTX 5000 Ada)
- **Verified WSL2 serving toolchain:**
  - `gcc 15.2.0` (`build-essential`, required by Triton NVIDIA driver and `torch.compile`)
  - `uv 0.14.0`, Python `3.12.16` in `$HOME/.venvs/syntaxhacks-vllm` (kept on native WSL2 ext4, separate from system Python 3.14)
  - `vllm 0.35.0` (V1 engine), `torch 2.14.0+cu130` (CUDA 13.0), `triton 3.8.0`

## Verified commands (WSL2 Ubuntu)

### One-time WSL2 setup

```bash
sudo apt-get update && sudo apt-get install -y build-essential
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv venv --python 3.12 "$HOME/.venvs/syntaxhacks-vllm"
uv pip install --python "$HOME/.venvs/syntaxhacks-vllm/bin/python" vllm
```

### Dev and test environment (lightweight, separate from vLLM)

```bash
export PATH="$HOME/.local/bin:$PATH"
uv venv --python 3.12 "$HOME/.venvs/inferbench-dev"
uv pip install --python "$HOME/.venvs/inferbench-dev/bin/python" -e ".[dev]"
"$HOME/.venvs/inferbench-dev/bin/pytest" -v
"$HOME/.venvs/inferbench-dev/bin/ruff" check src tests
```

### Pre-cache model weights (faster unauthenticated download on WSL2)

```bash
HF_HUB_DISABLE_XET=1 "$HOME/.venvs/syntaxhacks-vllm/bin/python" -c \
  'from huggingface_hub import snapshot_download; print(snapshot_download("Qwen/Qwen2.5-3B-Instruct"))'
```

### Launch vLLM server locally (verified on RTX 5000 Ada 16 GB)

```bash
"$HOME/.venvs/syntaxhacks-vllm/bin/vllm" serve Qwen/Qwen2.5-3B-Instruct \
  --dtype bfloat16 \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.85 \
  --host 127.0.0.1 \
  --port 8000
```

### Verify health and metrics

```bash
curl -sf http://127.0.0.1:8000/health && echo "OK"
curl -sf http://127.0.0.1:8000/metrics | grep -E "^vllm:(kv_cache_usage_perc|num_requests_running|num_requests_waiting|num_preemptions_total)"
```

### Run a concurrency sweep via `inferbench run` (verified against live WSL2 vLLM)

```bash
"$HOME/.venvs/inferbench-dev/bin/inferbench" run \
  --concurrency 1,2,4 \
  --num-requests 8 \
  --prompt-words 64 \
  --max-tokens 64 \
  --warmup 2 \
  --telemetry-interval 0.25 \
  --output-dir "$HOME/inferbench-runs"
```

### Install and launch `llama-server` locally (verified CUDA 12.8 in WSL2)

```bash
mkdir -p "$HOME/.local/llama-cpp" "$HOME/.cache/gguf"
curl -fL -o /tmp/llama.tar.gz "https://github.com/ggml-org/llama.cpp/releases/download/b13656/llama-b13656-bin-ubuntu-cuda-12.8-x64.tar.gz"
curl -fL -o /tmp/cudart.tar.gz "https://github.com/ggml-org/llama.cpp/releases/download/b13656/cudart-llama-b13656-bin-ubuntu-cuda-12.8-x64.tar.gz"
tar -xzf /tmp/llama.tar.gz -C "$HOME/.local/llama-cpp" --strip-components=1
tar -xzf /tmp/cudart.tar.gz -C "$HOME/.local/llama-cpp" --strip-components=1
rm -f /tmp/llama.tar.gz /tmp/cudart.tar.gz

HF_HUB_DISABLE_XET=1 "$HOME/.venvs/syntaxhacks-vllm/bin/python" -c \
  'from huggingface_hub import hf_hub_download; print(hf_hub_download("bartowski/Qwen2.5-3B-Instruct-GGUF", "Qwen2.5-3B-Instruct-f16.gguf", local_dir="~/.cache/gguf"))'

LD_LIBRARY_PATH="$HOME/.local/llama-cpp:${LD_LIBRARY_PATH:-}" "$HOME/.local/llama-cpp/llama-server" \
  -m "$HOME/.cache/gguf/Qwen2.5-3B-Instruct-f16.gguf" \
  --alias "Qwen/Qwen2.5-3B-Instruct" \
  --host 127.0.0.1 --port 8081 -ngl 99 -c 32768 -np 16 --no-cache-prompt --metrics
```

### Run a concurrency sweep against `llama-server`

```bash
"$HOME/.venvs/inferbench-dev/bin/inferbench" run \
  --backend llama-cpp --base-url http://127.0.0.1:8081 \
  --concurrency 1,2,4 --num-requests 8 --prompt-words 64 --max-tokens 64 \
  --seed 42 --warmup 2 --output-dir "$HOME/inferbench-runs"
```

### Rebuild reports and diff saved runs (verified on live M1/M2 runs)

```bash
"$HOME/.venvs/inferbench-dev/bin/inferbench" report "$HOME/inferbench-runs/<run_id>"
"$HOME/.venvs/inferbench-dev/bin/inferbench" diff "$HOME/inferbench-runs/<run_a>" "$HOME/inferbench-runs/<run_b>"
```

### Find maximum SLO-compliant concurrency `C*` via `inferbench find-slo` (verified live on WSL2 vLLM)

```bash
"$HOME/.venvs/inferbench-dev/bin/inferbench" find-slo \
  --backend vllm --base-url http://127.0.0.1:8000 \
  --slo-ttft-p95 250 --slo-itl-p95 35 \
  --max-concurrency 16 --min-requests 8 --waves 2 \
  --prompt-words 128 --max-tokens 64 --warmup 2 \
  --output-dir "$HOME/inferbench-runs"
```

## Current state and next step

- **M0 complete:**
  - `#1` ([PR #3](https://github.com/jephoton/inferbench/pull/3)): verified `vllm 0.35.0` in WSL2 on RTX 5000 Ada for both `Qwen/Qwen2.5-3B-Instruct` (BF16) and `RedHatAI/Qwen2.5-7B-Instruct-FP8-dynamic` (FP8).
  - `#2` ([PR #4](https://github.com/jephoton/inferbench/pull/4)): accepted ADR 0001 and ADR 0002, scaffolded `inferbench`, implemented `BackendAdapter` protocol, `VllmAdapter`, and optional `GpuSampler` (`14` unit tests + `ruff` passing).
- Repository renamed to `jephoton/inferbench`; Python package is `inferbench`.
- Planned direction for future milestones (M1–M3): M1 core load harness & raw run artifacts, M2 rebuildable reporter + second backend (`llama.cpp`) + Option C SLO knee finder/bottleneck classifier, M3 Option A static interactive explorer (Syntax Hacks Live Link) + Nebius runbook.
- **M1 complete ([Milestone #2](https://github.com/jephoton/inferbench/milestone/2)):**
  - `#5` ([PR #8](https://github.com/jephoton/inferbench/pull/8)): deterministic seeded workload generator (`src/inferbench/workload.py`) and append-only `RunStore` (`src/inferbench/storage/run_store.py`, `schema_version=1`).
  - `#6` ([PR #9](https://github.com/jephoton/inferbench/pull/9)): ADR 0003 accepted; SSE stream parser and closed-loop concurrency sweep runner (`src/inferbench/harness/`).
  - `#7` ([PR #10](https://github.com/jephoton/inferbench/pull/10)): `TelemetryLoop`, summary metrics, `inferbench run` CLI, and live WSL2 smoke sweep (`Qwen/Qwen2.5-3B-Instruct`, BF16, `C = 1, 2, 4`, `0` errors, `0.0` prefix-cache hits delta, `0` batched chunks, linear KV% `0.10% -> 0.20% -> 0.40%`).
- **M2 complete ([Milestone #3](https://github.com/jephoton/inferbench/milestone/3)):**
  - `#11` ([PR #14](https://github.com/jephoton/inferbench/pull/14)): derived `TPOT p50/p95`, data-quality warnings, rebuildable `inferbench report` (`summary.json` + Markdown), and `inferbench diff` with workload-mismatch warnings.
  - `#12` ([PR #15](https://github.com/jephoton/inferbench/pull/15)): `LlamaCppAdapter` (`--backend llama-cpp`) plugged into `inferbench` with zero changes to `harness/` or `telemetry/loop.py`, live-verified against `llama-server b13656` (`Qwen2.5-3B-Instruct-f16.gguf`) and diffed against vLLM.
  - `#13` ([PR #16](https://github.com/jephoton/inferbench/pull/16)): accepted ADR 0004 (`docs/decisions/0004-slo-knee-finder.md`), added `peak_waiting_requests` and `preemptions_delta` to `ConcurrencySummary`, exposed `run_warmup`/`run_concurrency_step` in `runner.py`, implemented galloping SLO search + causal bottleneck classifier (`src/inferbench/slo.py`) and `inferbench find-slo` CLI, and refreshed `docs/architecture.md` with `Mx-y` milestone-slice labels.
- **M3 complete ([Milestone #4](https://github.com/jephoton/inferbench/milestone/4)):**
  - `#17` ([PR #20](https://github.com/jephoton/inferbench/pull/20)): ran controlled AC-powered benchmark campaign on RTX 5000 Ada (6 runs exported cleanly to `benchmarks/` with `benchmarks/index.json` and automated validation test `tests/test_benchmarks_bundle.py`):
    - **vLLM 3B BF16 vs. `llama.cpp` 3B F16** (`C=1..16`, `16` req/step, `128` prompt words, `64` max tokens, `--no-cache-prompt`, `0` prefix-cache hits, `0` errors): vLLM reached `742.2 tok/s` (`289.5ms` TTFT p95, `19.9ms` ITL p95, `13,868 MiB` VRAM) vs. `llama.cpp` at `418.3 tok/s` (`781.9ms` TTFT p95, `29.5ms` ITL p95, `7,428 MiB` VRAM).
    - **vLLM 3B BF16 vs. 7B FP8** (identical workload): 7B FP8 reached `548.2 tok/s` (`474.8ms` TTFT p95, `26.3ms` ITL p95, `5.56%` KV) vs. 3B BF16 `742.2 tok/s` (`-26.1%` throughput for a 2.3x larger model).
    - **Live `find-slo` verification across 3 distinct bottleneck regimes:** vLLM 3B BF16 (`C* = 11`, `551.7 tok/s`, `prefill_queueing`), `llama.cpp` 3B F16 (`C* = 4`, `186.5 tok/s`, `decode_bandwidth` + `telemetry_limitations`), and vLLM 7B FP8 long-prompt (`--gpu-memory-utilization 0.70`, `900` prompt words, `C* = 22`, `C_fail = 23` at `92.62%` KV / `96.64%` at `C=24`, `kv_cache_saturation`).
  - `#18` ([PR #21](https://github.com/jephoton/inferbench/pull/21)): built Theme C **Precision Quant Terminal** static Interactive Explorer (`web/`, Vite + React + TypeScript + Chart.js, lean 3-tab layout, untested `C*` gap reporting, shared cross-language `tests/fixtures/slo_parity_cases.json`, PR CI `.github/workflows/ci.yml`, GitHub Pages `.github/workflows/pages.yml`), wrote `README.md` and `docs/nebius-runbook.md`, refreshed `docs/architecture.md`, and verified live at https://jephoton.github.io/inferbench/ (HTTP 200, `0` console/network errors).
  - `#19`: completed post-build synthesis readthrough (vLLM V1 chunked prefill, FlashAttention/CUDA graphs, DDIA Ch. 1 + coordinated omission, multi-GPU DP/TP/PP + KV FP8) and 2-minute interview readiness pass.
- **Next step:** Submit to Syntax Hacks before **Jan 18, 2027 6:00 AM SGT**, then begin M4 Nebius AI Builder Hackathon extensions (`docs/nebius-runbook.md`, due Mar 11, 2027).

## Known risks and open questions

- **`llama.cpp` token-level prefix-cache hits (caught live by `#11` warnings in `#12`):** `llama-server` matches KV cache token-by-token from token 0 (not 16-token blocks like vLLM), so shared leading characters in `[c1-0001 seed-42]` vs. `[c1-0002 seed-42]` caused `24–28` cached prompt tokens per step. For strict zero-cache `llama.cpp` sweeps in M3, either pass `--no-cache-prompt` or randomize token 0 of the prefix.

- **Laptop GPU power/clock ramp-up (observed in `#7` smoke sweep):** `C = 1` showed `157.7 ms` `p50` ITL (`7.1 tok/s`) before dropping to `40.1–40.8 ms` `p50` ITL at `C = 2` and `C = 4` (`46.1` -> `85.8 tok/s`), consistent with laptop GPU power-cap/P-state ramp-up under low utilization (`40W` laptop power limit observed earlier). Ensure AC power and adequate warmup (or log GPU power/clock state) before recording formal M2/M3 benchmark curves.

- **Prefix caching is enabled by default** in vLLM V1 (`enable_prefix_caching=True`); ADR 0002 mitigates this for baseline sweeps via unique deterministic prompt prefixes and `vllm:prefix_cache_hits_total` verification.
- **FlashInfer kernels disabled** in WSL2 without `nvcc` / CUDA toolkit (falls back cleanly to FlashAttention 2 + native PyTorch sampling; Ada FP8 GEMMs still use `CutlassFP8ScaledMMLinearKernel`).
- **WSL2 pinned host memory warning:** UVA buffers fall back to pageable host memory with explicit H2D copies (fine for local dev; keep in mind when comparing local WSL2 latency to native Linux on Nebius GPUs).
- **SSE usage chunk handling:** final `include_usage` chunk has empty `choices`; the M1 SSE parser must ignore it for token counting and ITL deltas.
- **Unauthenticated HF Hub throttling:** large downloads can throttle down to ~3–5 MB/s after the first ~6 GB without `HF_TOKEN`.
