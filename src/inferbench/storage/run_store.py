"""Versioned, append-only raw benchmark run store (system of record)."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from inferbench.types import GpuSample, ServerMetadata, ServerMetricsSnapshot
from inferbench.workload import WorkloadConfig

SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class HardwareInfo:
    """Machine-neutral host hardware metadata (no user-specific paths)."""

    os: str
    python_version: str
    cpu_count: int | None
    gpu_name: str | None = None
    gpu_vram_total_mib: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "os": self.os,
            "python_version": self.python_version,
            "cpu_count": self.cpu_count,
            "gpu_name": self.gpu_name,
            "gpu_vram_total_mib": self.gpu_vram_total_mib,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HardwareInfo:
        return cls(
            os=str(data["os"]),
            python_version=str(data["python_version"]),
            cpu_count=int(data["cpu_count"]) if data.get("cpu_count") is not None else None,
            gpu_name=str(data["gpu_name"]) if data.get("gpu_name") is not None else None,
            gpu_vram_total_mib=(
                int(data["gpu_vram_total_mib"])
                if data.get("gpu_vram_total_mib") is not None
                else None
            ),
        )


@dataclass(frozen=True, slots=True)
class RunManifest:
    """Self-contained metadata pinning one reproducible benchmark run."""

    schema_version: int
    run_id: str
    created_at_utc: str
    git_commit: str | None
    hardware: HardwareInfo
    server: ServerMetadata
    workload: WorkloadConfig
    concurrency_levels: tuple[int, ...]
    warmup_requests: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "created_at_utc": self.created_at_utc,
            "git_commit": self.git_commit,
            "hardware": self.hardware.to_dict(),
            "server": {
                "backend": self.server.backend,
                "base_url": self.server.base_url,
                "model_id": self.server.model_id,
                "max_model_len": self.server.max_model_len,
                "owned_by": self.server.owned_by,
            },
            "workload": self.workload.to_dict(),
            "concurrency_levels": list(self.concurrency_levels),
            "warmup_requests": self.warmup_requests,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunManifest:
        srv = data["server"]
        return cls(
            schema_version=int(data["schema_version"]),
            run_id=str(data["run_id"]),
            created_at_utc=str(data["created_at_utc"]),
            git_commit=str(data["git_commit"]) if data.get("git_commit") is not None else None,
            hardware=HardwareInfo.from_dict(data["hardware"]),
            server=ServerMetadata(
                backend=str(srv["backend"]),
                base_url=str(srv["base_url"]),
                model_id=str(srv["model_id"]),
                max_model_len=(
                    int(srv["max_model_len"]) if srv.get("max_model_len") is not None else None
                ),
                owned_by=str(srv["owned_by"]) if srv.get("owned_by") is not None else None,
            ),
            workload=WorkloadConfig.from_dict(data["workload"]),
            concurrency_levels=tuple(int(c) for c in data["concurrency_levels"]),
            warmup_requests=int(data["warmup_requests"]),
        )


@dataclass(frozen=True, slots=True)
class RequestRecord:
    """Raw per-request timing and outcome record written to requests.jsonl."""

    request_id: str
    concurrency: int
    is_warmup: bool
    started_at_s: float
    ttft_ms: float | None
    itl_ms: list[float]
    total_ms: float
    prompt_tokens: int | None
    completion_tokens: int
    finish_reason: str | None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "concurrency": self.concurrency,
            "is_warmup": self.is_warmup,
            "started_at_s": self.started_at_s,
            "ttft_ms": self.ttft_ms,
            "itl_ms": list(self.itl_ms),
            "total_ms": self.total_ms,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "finish_reason": self.finish_reason,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RequestRecord:
        return cls(
            request_id=str(data["request_id"]),
            concurrency=int(data["concurrency"]),
            is_warmup=bool(data["is_warmup"]),
            started_at_s=float(data["started_at_s"]),
            ttft_ms=float(data["ttft_ms"]) if data.get("ttft_ms") is not None else None,
            itl_ms=[float(x) for x in data.get("itl_ms", [])],
            total_ms=float(data["total_ms"]),
            prompt_tokens=(
                int(data["prompt_tokens"]) if data.get("prompt_tokens") is not None else None
            ),
            completion_tokens=int(data["completion_tokens"]),
            finish_reason=(
                str(data["finish_reason"]) if data.get("finish_reason") is not None else None
            ),
            error=str(data["error"]) if data.get("error") is not None else None,
        )


@dataclass(frozen=True, slots=True)
class TelemetryRecord:
    """Point-in-time host GPU and backend server metrics written to telemetry.jsonl."""

    timestamp_s: float
    concurrency: int
    gpu: GpuSample | None
    server_metrics: ServerMetricsSnapshot | None

    def to_dict(self) -> dict[str, Any]:
        gpu_dict = (
            {
                "vram_used_mib": self.gpu.vram_used_mib,
                "vram_total_mib": self.gpu.vram_total_mib,
                "gpu_util_pct": self.gpu.gpu_util_pct,
            }
            if self.gpu is not None
            else None
        )
        srv_dict = (
            {
                "kv_cache_usage_perc": self.server_metrics.kv_cache_usage_perc,
                "num_requests_running": self.server_metrics.num_requests_running,
                "num_requests_waiting": self.server_metrics.num_requests_waiting,
                "num_requests_waiting_capacity": self.server_metrics.num_requests_waiting_capacity,
                "num_requests_waiting_deferred": self.server_metrics.num_requests_waiting_deferred,
                "num_preemptions_total": self.server_metrics.num_preemptions_total,
                "prefix_cache_queries_total": self.server_metrics.prefix_cache_queries_total,
                "prefix_cache_hits_total": self.server_metrics.prefix_cache_hits_total,
            }
            if self.server_metrics is not None
            else None
        )
        return {
            "timestamp_s": self.timestamp_s,
            "concurrency": self.concurrency,
            "gpu": gpu_dict,
            "server_metrics": srv_dict,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TelemetryRecord:
        raw_gpu = data.get("gpu")
        gpu = (
            GpuSample(
                vram_used_mib=int(raw_gpu["vram_used_mib"]),
                vram_total_mib=int(raw_gpu["vram_total_mib"]),
                gpu_util_pct=float(raw_gpu["gpu_util_pct"]),
            )
            if raw_gpu is not None
            else None
        )
        raw_srv = data.get("server_metrics")
        srv = (
            ServerMetricsSnapshot(
                kv_cache_usage_perc=raw_srv.get("kv_cache_usage_perc"),
                num_requests_running=raw_srv.get("num_requests_running"),
                num_requests_waiting=raw_srv.get("num_requests_waiting"),
                num_requests_waiting_capacity=raw_srv.get("num_requests_waiting_capacity"),
                num_requests_waiting_deferred=raw_srv.get("num_requests_waiting_deferred"),
                num_preemptions_total=raw_srv.get("num_preemptions_total"),
                prefix_cache_queries_total=raw_srv.get("prefix_cache_queries_total"),
                prefix_cache_hits_total=raw_srv.get("prefix_cache_hits_total"),
            )
            if raw_srv is not None
            else None
        )
        return cls(
            timestamp_s=float(data["timestamp_s"]),
            concurrency=int(data["concurrency"]),
            gpu=gpu,
            server_metrics=srv,
        )


def collect_git_commit(cwd: Path | None = None) -> str | None:
    """Return short HEAD git commit hash, or None if unavailable."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    commit = proc.stdout.strip()
    return commit or None


def collect_hardware_info() -> HardwareInfo:
    """Collect machine-neutral host CPU/OS and optional NVIDIA GPU info."""
    gpu_name: str | None = None
    gpu_vram_total_mib: int | None = None
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
                "--id=0",
            ],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if proc.returncode == 0:
            first = next((ln.strip() for ln in proc.stdout.splitlines() if ln.strip()), "")
            parts = [p.strip() for p in first.split(",")]
            if len(parts) == 2:
                gpu_name = parts[0]
                gpu_vram_total_mib = int(float(parts[1]))
    except (OSError, subprocess.SubprocessError, ValueError):
        pass

    return HardwareInfo(
        os=platform.system(),
        python_version=platform.python_version(),
        cpu_count=os.cpu_count(),
        gpu_name=gpu_name,
        gpu_vram_total_mib=gpu_vram_total_mib,
    )


class RunStore:
    """Manages one benchmark run directory (manifest.json + append-only JSONL)."""

    def __init__(self, run_dir: Path, run_id: str) -> None:
        self._run_dir = run_dir
        self._run_id = run_id

    @property
    def run_dir(self) -> Path:
        return self._run_dir

    @property
    def run_id(self) -> str:
        return self._run_id

    @property
    def manifest_path(self) -> Path:
        return self._run_dir / "manifest.json"

    @property
    def requests_path(self) -> Path:
        return self._run_dir / "requests.jsonl"

    @property
    def telemetry_path(self) -> Path:
        return self._run_dir / "telemetry.jsonl"

    @classmethod
    def create(cls, base_dir: Path, *, run_id: str | None = None) -> RunStore:
        """Create a brand-new, non-overwriting run directory under base_dir."""
        base_dir.mkdir(parents=True, exist_ok=True)
        if run_id is None:
            stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
            run_id = f"{stamp}-{uuid.uuid4().hex[:8]}"
        run_dir = base_dir / run_id
        run_dir.mkdir(parents=False, exist_ok=False)
        return cls(run_dir=run_dir, run_id=run_id)

    @classmethod
    def open(cls, run_dir: Path) -> RunStore:
        """Open an existing run directory for reading."""
        if not run_dir.is_dir():
            raise FileNotFoundError(f"Run directory does not exist: {run_dir}")
        return cls(run_dir=run_dir, run_id=run_dir.name)

    def write_manifest(self, manifest: RunManifest) -> None:
        tmp_path = self._run_dir / ".manifest.json.tmp"
        payload = json.dumps(manifest.to_dict(), indent=2) + "\n"
        tmp_path.write_text(payload, encoding="utf-8")
        os.replace(tmp_path, self.manifest_path)

    def read_manifest(self) -> RunManifest:
        raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        return RunManifest.from_dict(raw)

    def append_request(self, record: RequestRecord) -> None:
        self._append_jsonl(self.requests_path, record.to_dict())

    def read_requests(self) -> list[RequestRecord]:
        if not self.requests_path.exists():
            return []
        return [
            RequestRecord.from_dict(json.loads(line))
            for line in self.requests_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def append_telemetry(self, record: TelemetryRecord) -> None:
        self._append_jsonl(self.telemetry_path, record.to_dict())

    def read_telemetry(self) -> list[TelemetryRecord]:
        if not self.telemetry_path.exists():
            return []
        return [
            TelemetryRecord.from_dict(json.loads(line))
            for line in self.telemetry_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    @staticmethod
    def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
        line = json.dumps(payload, separators=(",", ":")) + "\n"
        with path.open("a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()
