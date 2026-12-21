"""Deterministic prompt workload generation with unique leading prefixes (ADR 0002)."""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass

from inferbench.types import InferenceRequestSpec

_MIN_PROMPT_WORDS = 4

# Fixed vocabulary of domain words so prompt tokenization stays realistic and
# deterministic across Python versions and operating systems.
_VOCABULARY: tuple[str, ...] = (
    "attention",
    "batch",
    "bandwidth",
    "block",
    "buffer",
    "cache",
    "capacity",
    "chunk",
    "client",
    "cluster",
    "compute",
    "concurrency",
    "context",
    "cuda",
    "decode",
    "device",
    "engine",
    "eviction",
    "float",
    "graph",
    "head",
    "kernel",
    "latency",
    "layer",
    "length",
    "load",
    "matrix",
    "memory",
    "metric",
    "model",
    "node",
    "paged",
    "percentile",
    "pool",
    "preemption",
    "prefill",
    "prefix",
    "prompt",
    "quantized",
    "queue",
    "request",
    "scheduler",
    "sequence",
    "server",
    "slot",
    "stream",
    "tail",
    "tensor",
    "throughput",
    "token",
    "vram",
    "warmup",
    "weight",
    "window",
    "worker",
)


@dataclass(frozen=True, slots=True)
class WorkloadConfig:
    """Configuration for a reproducible prompt workload."""

    model: str
    seed: int
    num_requests: int
    prompt_words: int
    max_tokens: int
    temperature: float = 0.0
    ignore_eos: bool = True

    def __post_init__(self) -> None:
        if not self.model:
            raise ValueError("model must be non-empty")
        if self.num_requests < 1:
            raise ValueError("num_requests must be >= 1")
        if self.prompt_words < _MIN_PROMPT_WORDS:
            raise ValueError(f"prompt_words must be >= {_MIN_PROMPT_WORDS}")
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")
        if self.temperature < 0.0:
            raise ValueError("temperature must be >= 0.0")

    def to_dict(self) -> dict[str, object]:
        return {
            "model": self.model,
            "seed": self.seed,
            "num_requests": self.num_requests,
            "prompt_words": self.prompt_words,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "ignore_eos": self.ignore_eos,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> WorkloadConfig:
        return cls(
            model=str(data["model"]),
            seed=int(data["seed"]),  # type: ignore[arg-type]
            num_requests=int(data["num_requests"]),  # type: ignore[arg-type]
            prompt_words=int(data["prompt_words"]),  # type: ignore[arg-type]
            max_tokens=int(data["max_tokens"]),  # type: ignore[arg-type]
            temperature=float(data.get("temperature", 0.0)),  # type: ignore[arg-type]
            ignore_eos=bool(data.get("ignore_eos", True)),
        )


def _request_rng(seed: int, prefix_tag: str, index: int) -> random.Random:
    digest = hashlib.sha256(f"{seed}:{prefix_tag}:{index}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def generate_workload(
    config: WorkloadConfig,
    *,
    prefix_tag: str = "req",
) -> list[InferenceRequestSpec]:
    """Generate deterministic inference specs with unique leading prefixes.

    Every prompt begins with ``[{prefix_tag}-{i:04d} seed-{seed}]`` so prefix
    caching cannot hit across requests in baseline sweeps.
    """
    specs: list[InferenceRequestSpec] = []
    # Leading tag occupies 2 whitespace-delimited tokens: "[req-0001" and "seed-42]".
    body_word_count = config.prompt_words - 2

    for i in range(1, config.num_requests + 1):
        rng = _request_rng(config.seed, prefix_tag, i)
        prefix = f"[{prefix_tag}-{i:04d} seed-{config.seed}]"
        body_words = [rng.choice(_VOCABULARY) for _ in range(body_word_count)]
        prompt = f"{prefix} {' '.join(body_words)}"
        specs.append(
            InferenceRequestSpec(
                model=config.model,
                prompt=prompt,
                max_tokens=config.max_tokens,
                temperature=config.temperature,
                ignore_eos=config.ignore_eos,
                seed=config.seed,
            )
        )

    return specs
