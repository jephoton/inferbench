"""SSE streaming completion client and token-level TTFT/ITL parser (ADR 0003)."""

from __future__ import annotations

import json
import time
from collections.abc import Callable

import httpx

from inferbench.adapters.base import BackendAdapter
from inferbench.storage.run_store import RequestRecord
from inferbench.types import InferenceRequestSpec

ClockFn = Callable[[], float]


async def stream_completion(
    *,
    client: httpx.AsyncClient,
    adapter: BackendAdapter,
    spec: InferenceRequestSpec,
    request_id: str,
    concurrency: int,
    is_warmup: bool,
    timeout_s: float = 120.0,
    clock: ClockFn = time.perf_counter,
) -> RequestRecord:
    """Execute one streaming inference request and measure client-observed TTFT and ITL.

    Never raises on HTTP errors, timeouts, or malformed SSE payloads; instead
    returns a RequestRecord with `error` populated and any partial timings intact.
    """
    prepared = adapter.build_request(spec)
    started_at_s = clock()
    ttft_ms: float | None = None
    itl_ms: list[float] = []
    prev_token_s: float | None = None
    chunk_tokens = 0
    prompt_tokens: int | None = None
    usage_completion_tokens: int | None = None
    finish_reason: str | None = None
    error: str | None = None

    try:
        async with client.stream(
            prepared.method,
            prepared.url,
            json=prepared.payload,
            timeout=timeout_s,
        ) as response:
            if response.status_code != 200:
                error = f"HTTP {response.status_code}"
            else:
                async for raw_line in response.aiter_lines():
                    line = raw_line.strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data = line[len("data:") :].strip()
                    if data == "[DONE]":
                        break

                    try:
                        obj = json.loads(data)
                    except json.JSONDecodeError as exc:
                        error = f"InvalidSSEJson: {exc.msg}"
                        break

                    usage = obj.get("usage")
                    if isinstance(usage, dict):
                        if usage.get("prompt_tokens") is not None:
                            prompt_tokens = int(usage["prompt_tokens"])
                        if usage.get("completion_tokens") is not None:
                            usage_completion_tokens = int(usage["completion_tokens"])

                    choices = obj.get("choices") or []
                    if not choices:
                        # Trailing usage-only chunk (e.g. vLLM include_usage=true): skip ITL.
                        continue

                    first_choice = choices[0]
                    if first_choice.get("finish_reason") is not None:
                        finish_reason = str(first_choice["finish_reason"])

                    text = first_choice.get("text")
                    if isinstance(text, str) and text:
                        now_s = clock()
                        chunk_tokens += 1
                        if ttft_ms is None:
                            ttft_ms = (now_s - started_at_s) * 1000.0
                        elif prev_token_s is not None:
                            itl_ms.append((now_s - prev_token_s) * 1000.0)
                        prev_token_s = now_s
    except httpx.HTTPError as exc:
        error = f"{type(exc).__name__}: {exc}"

    total_ms = (clock() - started_at_s) * 1000.0
    completion_tokens = (
        usage_completion_tokens if usage_completion_tokens is not None else chunk_tokens
    )
    return RequestRecord(
        request_id=request_id,
        concurrency=concurrency,
        is_warmup=is_warmup,
        started_at_s=started_at_s,
        ttft_ms=ttft_ms,
        itl_ms=itl_ms,
        total_ms=total_ms,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        finish_reason=finish_reason,
        error=error,
    )
