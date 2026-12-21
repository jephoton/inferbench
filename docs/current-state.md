# Current state

- **Scoping level:** `guided`
- **Active issue:** [#6 — Async SSE load harness and concurrency sweep runner](https://github.com/jephoton/inferbench/issues/6) (M1, `learning`)
- **Project board:** [InferBench](https://github.com/users/jephoton/projects/1)
- **Active decision records:**
  - [ADR 0001 — Starter model and precision](decisions/0001-starter-model.md) (Accepted)
  - [ADR 0002 — Swappable BackendAdapter contract and telemetry boundary](decisions/0002-backend-adapter.md) (Accepted)
  - [ADR 0003 — Closed-loop load-generation model, warmup, and SSE timing rules](decisions/0003-load-harness-model.md) (Accepted)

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

## Current state and next step

- **M0 complete:**
  - `#1` ([PR #3](https://github.com/jephoton/inferbench/pull/3)): verified `vllm 0.35.0` in WSL2 on RTX 5000 Ada for both `Qwen/Qwen2.5-3B-Instruct` (BF16) and `RedHatAI/Qwen2.5-7B-Instruct-FP8-dynamic` (FP8).
  - `#2` ([PR #4](https://github.com/jephoton/inferbench/pull/4)): accepted ADR 0001 and ADR 0002, scaffolded `inferbench`, implemented `BackendAdapter` protocol, `VllmAdapter`, and optional `GpuSampler` (`14` unit tests + `ruff` passing).
- Repository renamed to `jephoton/inferbench`; Python package is `inferbench`.
- Planned direction for future milestones (M1–M3): M1 core load harness & raw run artifacts, M2 rebuildable reporter + second backend (`llama.cpp`) + Option C SLO knee finder/bottleneck classifier, M3 Option A static interactive explorer (Syntax Hacks Live Link) + Nebius runbook.
- **M1 in progress ([Milestone #2](https://github.com/jephoton/inferbench/milestone/2)):**
  - `#5` ([PR #8](https://github.com/jephoton/inferbench/pull/8)): deterministic seeded workload generator (`src/inferbench/workload.py`) and append-only `RunStore` (`src/inferbench/storage/run_store.py`, `schema_version=1`).
  - `#6` in progress (`learning`): ADR 0003 accepted; implementing SSE stream parser and closed-loop concurrency sweep runner (`src/inferbench/harness/`).
- **Next step:** Review and merge `#6`, then start [#7](https://github.com/jephoton/inferbench/issues/7) (`TelemetryLoop`, `inferbench run` CLI, and live WSL2 vLLM smoke sweep).

## Known risks and open questions

- **Prefix caching is enabled by default** in vLLM V1 (`enable_prefix_caching=True`); ADR 0002 mitigates this for baseline sweeps via unique deterministic prompt prefixes and `vllm:prefix_cache_hits_total` verification.
- **FlashInfer kernels disabled** in WSL2 without `nvcc` / CUDA toolkit (falls back cleanly to FlashAttention 2 + native PyTorch sampling; Ada FP8 GEMMs still use `CutlassFP8ScaledMMLinearKernel`).
- **WSL2 pinned host memory warning:** UVA buffers fall back to pageable host memory with explicit H2D copies (fine for local dev; keep in mind when comparing local WSL2 latency to native Linux on Nebius GPUs).
- **SSE usage chunk handling:** final `include_usage` chunk has empty `choices`; the M1 SSE parser must ignore it for token counting and ITL deltas.
- **Unauthenticated HF Hub throttling:** large downloads can throttle down to ~3–5 MB/s after the first ~6 GB without `HF_TOKEN`.
