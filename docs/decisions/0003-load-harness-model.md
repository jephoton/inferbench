# ADR 0003: Closed-loop load-generation model, warmup, and SSE timing rules

- **Status:** Accepted
- **Date:** 2026-12-22
- **Issue:** [#6 — Async SSE load harness and concurrency sweep runner](https://github.com/jephoton/inferbench/issues/6)
- **Evidence:** [#1 — WSL2 vLLM serving spike](https://github.com/jephoton/inferbench/issues/1), [#5 — Workload generator and RunStore](https://github.com/jephoton/inferbench/issues/5)

## Context and problem

`inferbench` needs an async load harness that drives any `BackendAdapter` across concurrency sweeps (`C = 1, 2, 4, 8, ...`), measures client-observed TTFT and per-token ITL from SSE streams, records errors/timeouts cleanly, and scales cleanly onto future machines (such as Nebius AI Cloud GPUs) and M2's automated SLO knee finder.

## Decision criteria

1. **Cross-machine SLO capacity curves:** Produces stable, repeatable latency-vs-throughput sweeps on any unknown GPU (laptop or datacenter) without requiring prior knowledge of peak request rate.
2. **Honest tail-latency measurement:** Captures per-token ITL spikes (not just averaged TPOT) and records failures/timeouts transparently, while acknowledging coordinated-omission limits.
3. **Engine independence and clean testability:** Depends only on `BackendAdapter` (zero vLLM-specific imports) and supports deterministic unit tests via injected transports and clocks.

## Options considered

### 1. Load-generation model

- **Option 1A: Closed-loop fixed concurrency (`C` async workers) as primary M1 model (selected):**
  - Spawns `C` async workers pulling from a queue of `N` deterministic requests; each worker starts its next request as soon as the previous one finishes, keeping `C` requests in flight.
  - Directly sweeps concurrency (`num_requests_running == C`), stabilizes cleanly at every `C` on any unknown GPU, and lets M2's Option C SLO knee finder binary-search `C` cleanly.
  - **Known caveat (coordinated omission):** Because workers wait for completions before issuing new requests, closed-loop tests measure steady-state capacity at concurrency `C` rather than unbounded queue growth under an external fixed arrival rate.
- **Option 1B: Open-loop arrival rate (`lambda` req/s, Poisson arrivals) as primary (rejected for M1):**
  - Models real external traffic without coordinated omission, but if `lambda` exceeds an unknown GPU's capacity even slightly, the queue grows unboundedly and TTFT becomes a function of test duration rather than GPU behavior.
  - Remains a clean optional M2/M3 verification mode once closed-loop locates peak sustainable RPS (`R_max`).
- **Option 1C: Build both closed-loop and open-loop in `#6` (rejected):**
  - Doubles harness scope before M1 has a single live end-to-end sweep running.

### 2. Warmup policy

- **One-time pre-sweep warmup (selected):** Run `warmup_requests` (default `2`) with `[warmup-0001 ...]` prefixes once before the sweep begins, writing records to `requests.jsonl` with `is_warmup=True` so reporters exclude them by default while preserving the full audit log.
- **Warmup before every concurrency step (rejected):** Slower and redundant once vLLM CUDA graphs and model caches are warm.

### 3. Timeouts and failures

- **Record error + partial timings, continue sweep (selected):** Apply a per-request timeout (default `120.0 s`). On HTTP non-200, timeout, or broken stream, log a `RequestRecord` with `error` and any partial `ttft_ms`/`itl_ms`/`completion_tokens`, and continue the remaining requests so saturation error rates remain visible.
- **Abort sweep on first error (rejected):** Destroys saturation data needed by an SLO finder.
- **Retry failed requests (rejected):** Masks overload and distorts concurrency.

### 4. SSE timing rules

- **Client-side SSE `ttft_ms` + raw per-token `itl_ms` (selected):**
  - `ttft_ms`: request start to arrival of the first non-empty text chunk (`choices[0].text != ""`).
  - `itl_ms`: gaps between consecutive non-empty text chunks, strictly skipping empty-`choices` trailing usage chunks (observed `~0.12 ms` after the last token in `#1`) and `[DONE]`.
  - `completion_tokens`: `usage.completion_tokens` when returned by the server, falling back to counted non-empty text chunks when omitted.
- **TPOT only (`(total_ms - ttft_ms) / (tokens - 1)`) (rejected as sole metric):** Averages away mid-stream decode stalls caused by prefills or preemptions; TPOT can always be derived from raw `itl_ms`.
- **Server `/metrics` latency histograms only (rejected):** Not portable across `llama.cpp` or hosted endpoints and omits client/network latency.

## Decision and rationale

Implement `inferbench.harness` around a closed-loop fixed-concurrency sweep runner (`C` async workers), one-time pre-sweep warmup (`is_warmup=True`), non-aborting error/timeout recording, and client-side SSE `ttft_ms` + per-token `itl_ms` parsing that skips trailing empty-`choices` usage chunks. Provide optional async step lifecycle hooks (`on_step_start`, `on_step_end`) so `#7`'s background `TelemetryLoop` integrates cleanly without coupling the harness to telemetry internals.

## Consequences

- M1 sweeps directly trace steady-state TTFT/ITL/throughput curves as concurrency `C` varies on any GPU.
- M2's Option C SLO knee finder can reuse `run_sweep()` or individual concurrency steps directly, and an open-loop Poisson `--rate` verifier can be added later without changing the SSE parser or `RunStore`.
