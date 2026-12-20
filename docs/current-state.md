# Current state

- **Scoping level:** `guided`
- **Active issue:** [#1 — Spike: verify vLLM serving, SSE streaming, and /metrics in WSL2 on RTX 5000 Ada](https://github.com/jephoton/syntaxhacks/issues/1) (M0)
- **Project board:** [Syntax Hacks](https://github.com/users/jephoton/projects/1)
- **Active decision records:** None yet (see [docs/decisions/](decisions/README.md); planned in [#2](https://github.com/jephoton/syntaxhacks/issues/2))

## Environment baseline (verified)

- **Primary dev host:** HP ZBook Fury 16 G10 (Intel Core i9-13950HX, 128 GB RAM; 62 GiB allocated to WSL2)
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

- `#1` spike measurements completed for two candidate models on RTX 5000 Ada 16 GB (`--max-model-len 4096 --gpu-memory-utilization 0.85`):
  - **`Qwen/Qwen2.5-3B-Instruct` (BF16):** cached cold startup `66.31 s` (`34.99 s` init); `5.78 GiB` weights (`6.09 GiB` consumed), `0.53 GiB` peak activations, `0.50 GiB` CUDA graphs, `6.47 GiB` KV cache (`2,944` blocks = `188,416` tokens = `46.0x` max concurrency at 4,096 tokens/req); `nvidia-smi` flat at `13,680–13,682 MiB`. 4-request burst (`max_tokens=128`, `ignore_eos=true`): `2.142 s` (~`239 tok/s` aggregate), TTFT `34.6–49.9 ms`, `p50` ITL `16.06–16.09 ms`, `p95` ITL `35.4–36.0 ms`, peak KV usage `0.41%`.
  - **`RedHatAI/Qwen2.5-7B-Instruct-FP8-dynamic` (W8A8 dynamic FP8, `CutlassFP8ScaledMMLinearKernel` verified without `nvcc`):** cached cold startup `71.33 s` (`40.31 s` init); `8.17 GiB` weights (`8.60 GiB` consumed), `0.99 GiB` peak activations, `0.47 GiB` CUDA graphs, `3.50 GiB` KV cache (`1,024` blocks = `65,536` tokens = `16.0x` max concurrency at 4,096 tokens/req); `nvidia-smi` flat at `13,186 MiB`. 4-request burst (`max_tokens=128`, `ignore_eos=true`): `2.808 s` (~`182 tok/s` aggregate), TTFT `46.7–69.2 ms`, `p50` ITL `21.11–21.16 ms`, `p95` ITL `47.2–47.5 ms`, peak KV usage `1.17%`.
  - Both models released VRAM cleanly back to `0 MiB` on server stop, and both confirm that `nvidia-smi` stays flat after KV pre-allocation so real memory pressure must be tracked via `vllm:kv_cache_usage_perc`.
  - SSE `/v1/completions` delivers 1 token per SSE chunk, followed by one usage-only chunk (`choices: []`) when `stream_options.include_usage=true`, then `[DONE]`.
- Planned stretch direction for future milestones (M2/M3, not yet created as GitHub milestones): static interactive benchmark explorer + SLO calculator (for Syntax Hacks Live Link) and automated SLO knee finder + bottleneck classifier.
- **Next step:** Complete `#1` review/PR, then begin [#2](https://github.com/jephoton/syntaxhacks/issues/2) (`learning`) to lock ADR 0001 (starter model) and ADR 0002 (`BackendAdapter` contract).

## Known risks and open questions

- **Prefix caching is enabled by default** in vLLM V1 (`enable_prefix_caching=True`); identical prompts across concurrency steps will hit prefix cache unless prompts are varied or `--no-enable-prefix-caching` is set explicitly.
- **FlashInfer kernels disabled** in WSL2 without `nvcc` / CUDA toolkit (falls back cleanly to FlashAttention 2 + native PyTorch sampling; Ada FP8 GEMMs still use `CutlassFP8ScaledMMLinearKernel`).
- **WSL2 pinned host memory warning:** UVA buffers fall back to pageable host memory with explicit H2D copies (fine for local dev; keep in mind when comparing local WSL2 latency to native Linux on Nebius GPUs).
- **SSE usage chunk handling:** final `include_usage` chunk has empty `choices`; the M1 SSE parser must ignore it for token counting and ITL deltas.
- **Unauthenticated HF Hub throttling:** large downloads can throttle down to ~3–5 MB/s after the first ~6 GB without `HF_TOKEN`.
