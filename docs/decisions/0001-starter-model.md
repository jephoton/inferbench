# ADR 0001: Starter model and precision for local concurrency benchmarks

- **Status:** Accepted
- **Date:** 2026-12-20
- **Issue:** [#2 — Choose starter model and swappable BackendAdapter contract](https://github.com/jephoton/inferbench/issues/2)
- **Evidence:** [#1 — WSL2 vLLM serving spike](https://github.com/jephoton/inferbench/issues/1)

## Context and problem

We need one primary small LLM and precision configuration to standardize M1/M2 concurrency load tests on a 16 GB VRAM laptop GPU (NVIDIA RTX 5000 Ada, compute capability 8.9, WSL2 Ubuntu 26.04). The model must leave enough VRAM headroom for the KV cache so concurrency sweeps show realistic throughput scaling and latency curves rather than failing immediately with out-of-memory errors, while keeping future comparisons against `llama.cpp` interpretable.

## Decision criteria

1. **Controlled cross-engine comparison:** Supports apples-to-apples comparison between vLLM and `llama.cpp` later without confounding engine differences with quantization differences.
2. **Concurrency and KV-cache headroom on 16 GB VRAM:** Leaves enough KV-cache capacity to sweep concurrency cleanly without premature OOM.
3. **Reproducibility and setup friction:** Ungated Hugging Face checkpoint with pinned revision and low download/startup friction.
4. **Local iteration speed:** Fast enough per-token decode and startup for rapid benchmark iteration.

## Options considered

### Option A: `Qwen/Qwen2.5-3B-Instruct` in BF16 (selected)

Measured in `#1` (`vllm 0.35.0`, `--max-model-len 4096 --gpu-memory-utilization 0.85`):
- Weights: `5.78 GiB` (`6.09 GiB` consumed), peak activations `0.53 GiB`, CUDA graphs `0.50 GiB`.
- KV cache: `6.47 GiB` (`2,944` blocks = `188,416` tokens = `46.0x` max concurrency at 4,096 tokens/req).
- 4-request burst (`max_tokens=128`, `ignore_eos=true`): `2.142 s` (~`239 tok/s`), TTFT `34.6–49.9 ms`, `p50` ITL `16.06–16.09 ms`.
- **Pros:** Unquantized 16-bit baseline; matches an unquantized `BF16`/`F16` GGUF in `llama.cpp` for a clean 1:1 engine comparison; fast iteration; ungated HF checkpoint.
- **Cons:** `188,416` KV tokens is large enough that reaching KV-cache saturation locally requires high concurrency, long prompts, or a lower `--gpu-memory-utilization` stress profile.

### Option B: `RedHatAI/Qwen2.5-7B-Instruct-FP8-dynamic` in W8A8 FP8

Measured in `#1` (`vllm 0.35.0`, `--max-model-len 4096 --gpu-memory-utilization 0.85`):
- Weights: `8.17 GiB` (`8.60 GiB` consumed), peak activations `0.99 GiB`, CUDA graphs `0.47 GiB`; all 112 linear layers ran `CutlassFP8ScaledMMLinearKernel` without `nvcc`.
- KV cache: `3.50 GiB` (`1,024` blocks = `65,536` tokens = `16.0x` max concurrency at 4,096 tokens/req).
- 4-request burst (`max_tokens=128`, `ignore_eos=true`): `2.808 s` (~`182 tok/s`), TTFT `46.7–69.2 ms`, `p50` ITL `21.11–21.16 ms`.
- **Pros:** Exercises native Ada/Hopper FP8 Tensor Cores (matching Nebius L40S/H100 FP8 serving) and reaches KV-cache saturation at moderate concurrency (`C=16–32`).
- **Cons:** `llama.cpp` does not run Ada W8A8 FP8 Tensor Core GEMMs (its 8-bit format is integer `Q8_0`), so comparing vLLM FP8 against `llama.cpp` GGUF changes both the serving engine and the numeric format at the same time.

### Ruled out upfront

- **`Qwen/Qwen2.5-7B-Instruct` (BF16):** ~`14.5 GiB` weights leave almost no VRAM for KV cache on a 16 GB GPU at concurrency > 1.
- **`meta-llama/Llama-3.2-3B-Instruct` (BF16):** Gated Hugging Face repository requiring license acceptance and an auth token, adding friction to reproducible runs.

## Decision and rationale

Adopt **`Qwen/Qwen2.5-3B-Instruct` (BF16)** as the primary baseline model with pinned local vLLM defaults:

```text
--dtype bfloat16 --max-model-len 4096 --gpu-memory-utilization 0.85
```

- Satisfies Criterion 1 cleanly: we can later benchmark `vLLM` vs. `llama.cpp` on the same 16-bit weights without quantization confounders.
- Keeps local M1 iteration fast (`16.1 ms` `p50` ITL, `66 s` cached startup) and ungated.
- **Secondary choice (KV saturation & FP8 comparisons):** Retain the already-cached `RedHatAI/Qwen2.5-7B-Instruct-FP8-dynamic` checkpoint as an optional secondary benchmark configuration for M2/M3 (for example, testing KV-cache saturation in the SLO knee finder or comparing 3B BF16 vs. 7B FP8 on vLLM), and allow lowering `--gpu-memory-utilization` on 3B BF16 when explicitly testing memory-constrained regimes.

## Consequences

- M1 default configs, manifest fixtures, and baseline concurrency sweeps target `Qwen/Qwen2.5-3B-Instruct` (BF16).
- Any run manifest must pin the exact model ID, Hugging Face snapshot revision (when local), dtype, `max_model_len`, and `gpu_memory_utilization` so results remain reproducible.
