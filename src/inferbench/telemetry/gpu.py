"""Optional local GPU telemetry samplers (ADR 0002 Option 3A)."""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from typing import Protocol, runtime_checkable

from inferbench.types import GpuSample

CommandRunner = Callable[..., subprocess.CompletedProcess[str]]

_NVIDIA_SMI_CMD = [
    "nvidia-smi",
    "--query-gpu=memory.used,memory.total,utilization.gpu",
    "--format=csv,noheader,nounits",
]


@runtime_checkable
class GpuSampler(Protocol):
    """Optional host-level GPU telemetry source."""

    def sample(self) -> GpuSample | None:
        """Return one GPU sample, or None if GPU telemetry is unavailable."""


class NullGpuSampler:
    """No-op GPU sampler for remote endpoints or non-GPU test environments."""

    def sample(self) -> GpuSample | None:
        return None


class NvidiaSmiGpuSampler:
    """Samples local NVIDIA GPU VRAM and utilization via nvidia-smi."""

    def __init__(
        self,
        *,
        gpu_index: int = 0,
        timeout_s: float = 2.0,
        runner: CommandRunner = subprocess.run,
    ) -> None:
        self._gpu_index = gpu_index
        self._timeout_s = timeout_s
        self._runner = runner

    def sample(self) -> GpuSample | None:
        cmd = [*_NVIDIA_SMI_CMD, f"--id={self._gpu_index}"]
        try:
            proc = self._runner(
                cmd,
                capture_output=True,
                text=True,
                timeout=self._timeout_s,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None

        if proc.returncode != 0:
            return None

        first_line = next((ln.strip() for ln in proc.stdout.splitlines() if ln.strip()), "")
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) != 3:
            return None

        try:
            return GpuSample(
                vram_used_mib=int(float(parts[0])),
                vram_total_mib=int(float(parts[1])),
                gpu_util_pct=float(parts[2]),
            )
        except ValueError:
            return None
