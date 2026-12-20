# Syntax Hacks: LLM Inference Engineering Testbed

Issue-based workflow: on

## Project summary

Reproducible LLM inference serving and load-testing testbed built for Syntax Hacks (submission deadline: Jan 18, 2027 SGT; all code written after Dec 14, 2026) and designed to extend onto Nebius AI Cloud GPUs for a subsequent hackathon.

## Key constraints

- Keep the serving backend swappable behind a narrow adapter interface (vLLM locally in WSL2 first; later `llama.cpp`, SGLang, or remote Nebius endpoints).
- Measure client-observed TTFT, ITL (percentiles), throughput (tokens/s and requests/s), and memory (GPU VRAM and server KV-cache utilization when available) as concurrency changes.
- Every benchmark run must be reproducible: pin prompts/seeds, server flags, model revision, and hardware/environment metadata in the run output.
- Public repository: never commit credentials, tokens, user-specific absolute paths, or downloaded model weights.

## Documentation layout

- `docs/architecture.md`: provisional system boundary, main flow, and component contracts.
- `docs/current-state.md`: scoping level, active issue link, verified commands, and open risks.
- `docs/decisions/`: Architecture Decision Records (ADRs).
