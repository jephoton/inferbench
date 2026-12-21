import subprocess

from inferbench.telemetry.gpu import GpuSampler, NullGpuSampler, NvidiaSmiGpuSampler


def test_nvidia_smi_sampler_conforms_and_parses_spike_csv_output() -> None:
    def fake_runner(cmd: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
        assert cmd[0] == "nvidia-smi"
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=0,
            stdout="13682, 16376, 99\n",
            stderr="",
        )

    sampler = NvidiaSmiGpuSampler(runner=fake_runner)
    assert isinstance(sampler, GpuSampler)

    sample = sampler.sample()
    assert sample is not None
    assert sample.vram_used_mib == 13682
    assert sample.vram_total_mib == 16376
    assert sample.gpu_util_pct == 99.0


def test_nvidia_smi_sampler_returns_none_when_binary_missing() -> None:
    def missing_runner(cmd: list[str], **kwargs):
        raise FileNotFoundError("nvidia-smi not found")

    sampler = NvidiaSmiGpuSampler(runner=missing_runner)
    assert sampler.sample() is None


def test_nvidia_smi_sampler_returns_none_on_nonzero_exit_timeout_or_malformed() -> None:
    def nonzero_runner(cmd: list[str], **kwargs):
        return subprocess.CompletedProcess(args=cmd, returncode=1, stdout="", stderr="err")

    def timeout_runner(cmd: list[str], **kwargs):
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=2.0)

    def malformed_runner(cmd: list[str], **kwargs):
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="N/A, N/A\n", stderr="")

    assert NvidiaSmiGpuSampler(runner=nonzero_runner).sample() is None
    assert NvidiaSmiGpuSampler(runner=timeout_runner).sample() is None
    assert NvidiaSmiGpuSampler(runner=malformed_runner).sample() is None


def test_null_gpu_sampler_conforms_and_returns_none() -> None:
    sampler = NullGpuSampler()
    assert isinstance(sampler, GpuSampler)
    assert sampler.sample() is None
