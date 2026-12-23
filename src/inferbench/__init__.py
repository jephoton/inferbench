"""InferBench: reproducible LLM inference serving and concurrency load-testing testbed."""

from inferbench.adapters.base import BackendAdapter
from inferbench.adapters.llama_cpp import LlamaCppAdapter
from inferbench.adapters.vllm import VllmAdapter
from inferbench.harness.runner import SweepConfig, SweepResult, run_sweep
from inferbench.harness.sse import stream_completion
from inferbench.metrics import ConcurrencySummary, collect_warnings, percentile, summarize_run
from inferbench.reporting import (
    ConcurrencyDiff,
    RunDiff,
    RunReport,
    build_report,
    diff_runs,
    format_diff_markdown,
    format_report_markdown,
    write_summary_json,
)
from inferbench.storage.run_store import (
    SCHEMA_VERSION,
    HardwareInfo,
    RequestRecord,
    RunManifest,
    RunStore,
    TelemetryRecord,
    collect_git_commit,
    collect_hardware_info,
)
from inferbench.telemetry.gpu import GpuSampler, NullGpuSampler, NvidiaSmiGpuSampler
from inferbench.telemetry.loop import TelemetryLoop
from inferbench.types import (
    GpuSample,
    InferenceRequestSpec,
    PreparedRequest,
    ServerMetadata,
    ServerMetricsSnapshot,
)
from inferbench.workload import WorkloadConfig, generate_workload

__all__ = [
    "BackendAdapter",
    "ConcurrencyDiff",
    "ConcurrencySummary",
    "GpuSample",
    "GpuSampler",
    "HardwareInfo",
    "InferenceRequestSpec",
    "LlamaCppAdapter",
    "NullGpuSampler",
    "NvidiaSmiGpuSampler",
    "PreparedRequest",
    "RequestRecord",
    "RunDiff",
    "RunManifest",
    "RunReport",
    "RunStore",
    "SCHEMA_VERSION",
    "ServerMetadata",
    "ServerMetricsSnapshot",
    "SweepConfig",
    "SweepResult",
    "TelemetryLoop",
    "TelemetryRecord",
    "VllmAdapter",
    "WorkloadConfig",
    "build_report",
    "collect_git_commit",
    "collect_hardware_info",
    "collect_warnings",
    "diff_runs",
    "format_diff_markdown",
    "format_report_markdown",
    "generate_workload",
    "percentile",
    "run_sweep",
    "stream_completion",
    "summarize_run",
    "write_summary_json",
]
