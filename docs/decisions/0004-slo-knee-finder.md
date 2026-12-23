# ADR 0004: Automated SLO knee finder and bottleneck classifier

- **Status:** Accepted
- **Date:** 2026-12-23
- **Issue:** [#13 — Option C: Automated SLO Knee Finder and Bottleneck Classifier](https://github.com/jephoton/inferbench/issues/13)
- **Evidence:** [#7 — Live WSL2 vLLM smoke sweep](https://github.com/jephoton/inferbench/issues/7), [#12 — LlamaCppAdapter live verification](https://github.com/jephoton/inferbench/issues/12), ADR 0003 (`docs/decisions/0003-load-harness-model.md`)

## Context and problem

Manual concurrency sweeps (`--concurrency 1,2,4`) require guessing which concurrency levels to test on every new model, quantization, or GPU (from a 16 GB laptop GPU to future Nebius AI Cloud GPUs). Real capacity planning needs an automated command (`inferbench find-slo`) that:

1. Finds the highest concurrency `C*` still meeting explicit latency and error SLOs (`ttft_p95_ms`, `itl_p95_ms` or `tpot_p95_ms`, `error_rate`).
2. Diagnoses *why* the first failing concurrency `C_fail` broke SLO, using server telemetry when available and degrading cleanly when server metrics are partial (such as `llama.cpp`'s `kv_cache_usage_perc=None`) or unavailable (remote endpoints).

## Decision criteria

1. **Probe efficiency:** Locate `C*` in `O(log C_max)` probes so runs finish quickly locally and avoid wasting rented GPU time on Nebius.
2. **Steady-state accuracy and reproducibility:** Ensure every probe actually saturates `C` concurrent workers, and persist all probed steps to `RunStore` so `inferbench report` rebuilds the same run deterministically.
3. **Backend portability:** Evaluate SLO compliance purely from client-observed latency and error metrics so it works identically across vLLM, `llama.cpp`, and remote endpoints; degrade bottleneck diagnosis cleanly when `/metrics` is partial or absent.
4. **Explainability:** Emit explicit numerical evidence, contributing factors, and telemetry limitations for every bottleneck diagnosis rather than an opaque score.

## Options considered

### 1. Concurrency search strategy

- **Option 1A: Exponential ramp + binary search / galloping search (selected):**
  - Starts at `C = 1` and doubles (`1, 2, 4, 8, ...` capped at `--max-concurrency`) until finding the first failing `C_fail` (or passing at `--max-concurrency`).
  - Binary-searches the bracket `(C_pass, C_fail)` until `C_fail - C_pass == 1`, finding exact `C*` in `O(log C_max)` probes (about 9 probes up to `C = 32`).
  - Handles boundary cases cleanly: stops immediately if `C = 1` already fails (`C* = None`, `C_fail = 1`), and stops cleanly if `C = max_concurrency` passes (`C* = max_concurrency`, `C_fail = None`).
- **Option 1B: Fixed-step linear sweep (rejected):**
  - *Why not:* Scales `O(C_max)`, taking 32+ probes on moderate GPUs and 100+ on datacenter GPUs.
  - *Strongest case for 1B:* Produces an evenly spaced full Pareto curve and cannot mis-bracket if a GPU exhibits non-monotonic latency dips at very low `C`.
- **Ruled out upfront:** Open-loop Poisson arrival-rate search (`--rate`) is out of scope for `#13` and ADR 0003; it remains a possible future verification pass once closed-loop locates sustainable capacity.

### 2. Per-probe request sizing `N(C)`

- **Option 2A: Dynamic `N(C) = max(min_requests, waves * C)` (selected):**
  - Defaults to `min_requests=8`, `waves=2` (for example: `C=1 -> 8`, `C=4 -> 8`, `C=16 -> 32`).
  - Avoids the silent concurrency cap in `runner.py` (`worker_count = min(concurrency, len(specs))`), guarantees every worker executes at least two back-to-back requests at steady state, and preserves at least 8 samples for `p95` at small `C`.
- **Option 2B: Fixed `--num-requests` across all probes (rejected):**
  - *Why not:* A small fixed `N` silently caps concurrency below `C` during high-`C` probes, whereas a large fixed `N` wastes time at `C = 1`.
  - *Strongest case for 2B:* Keeps sample count identical across every concurrency level so `p95` statistical variance is uniform across all steps.

### 3. Bottleneck classifier

- **Option 3A: Deterministic priority-ordered rule tree with explicit evidence and telemetry limitations (selected):**
  - Evaluates `C_fail` (against the configured SLOs and baseline passing step) in causal priority order:
    1. `error_spike`: `error_rate > slo_max_error_rate` (HTTP 5xx, timeouts, broken streams, OOM crashes).
    2. `kv_cache_saturation`: server telemetry present AND (`preemptions_delta > 0` OR `peak_kv_cache_perc >= 0.85`).
    3. `prefill_queueing`: TTFT SLO breached while decode SLO passed (or TTFT grew markedly faster than decode latency), strengthened by `peak_waiting_requests > 0`.
    4. `decode_bandwidth`: decode latency SLO (`itl_p95_ms` or `tpot_p95_ms`) breached while TTFT remained within SLO.
    5. `mixed_saturation`: both TTFT and decode SLOs breached without confirmed KV-cache saturation.
  - Emits `primary_bottleneck`, `contributing_factors`, numeric `evidence`, and `telemetry_limitations` (explicitly noting when `kv_cache_usage_perc` or `server_metrics` is `None` so absent telemetry is never mistaken for healthy KV headroom).
- **Option 3B: Continuous weighted-score / ML classifier (rejected):**
  - *Why not:* Requires GPU- and model-specific calibration and obscures which concrete threshold triggered the diagnosis.
  - *Strongest case for 3B:* Naturally represents overlapping saturation regimes without forcing a single primary label; Option 3A mitigates this by emitting `contributing_factors` alongside `primary_bottleneck`.

### 4. Secondary design choices

- **Decode SLO metric:** Defaults to `itl_p95_ms` (matching `#13`), with optional `--decode-metric tpot` fallback; warnings remain surfaced if batched SSE chunks occurred at `C_fail`.
- **Flaky-knee protection:** Defaults to `--confirm-retries 0` for fast deterministic runs, with optional `--confirm-retries N` to re-probe a failing concurrency (with a fresh unique `prefix_tag` to avoid prefix-cache contamination) before accepting a failure.
- **Storage and shared metrics:** Writes all probed steps into a standard `RunStore` directory plus `summary.json` and atomic `slo_result.json` (path-free, `schema_version=1`). Extends `ConcurrencySummary` in `src/inferbench/metrics.py` with `peak_waiting_requests` and `preemptions_delta` so `inferbench report` and `inferbench find-slo` share one calculation path.

## Decision and rationale

Implement `src/inferbench/slo.py` and the `inferbench find-slo` subcommand using galloping search (`1A`), dynamic per-probe request sizing `N(C) = max(min_requests, waves * C)` (`2A`), and a deterministic priority-ordered bottleneck classifier with explicit evidence and graceful telemetry degradation (`3A`). Reuse the existing closed-loop step runner, `TelemetryLoop`, and `RunStore` so every SLO search run is inspectable and rebuildable via `inferbench report`.

## Consequences

- `inferbench find-slo` works across `vllm`, `llama-cpp`, and future remote backends with zero harness changes.
- Re-probing the same concurrency under `--confirm-retries` uses unique per-probe prefix tags (`c{C}-p{probe_idx}`) so retries never contaminate TTFT via prefix caching.
- M3's static web explorer can load `slo_result.json` alongside `summary.json` from the same run directory.
