"""Host and server telemetry samplers."""

from inferbench.telemetry.gpu import GpuSampler, NullGpuSampler, NvidiaSmiGpuSampler

__all__ = ["GpuSampler", "NullGpuSampler", "NvidiaSmiGpuSampler"]
