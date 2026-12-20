# Current state

- **Scoping level:** `guided`
- **Active issue:** None yet (initial milestones and issues drafted for review)
- **Active decision records:** None yet (see [docs/decisions/](decisions/README.md))

## Environment baseline (verified)

- **Primary dev host:** HP ZBook Fury 16 G10 (Intel Core i9-13950HX, 128 GB RAM; 62 GiB allocated to WSL2)
- **GPU:** NVIDIA RTX 5000 Ada Generation Laptop GPU, 16,376 MiB VRAM, compute capability 8.9, driver 596.71 (CUDA 13.2)
- **WSL2:** Ubuntu 26.04.1 LTS (WSL 2), GPU passthrough verified (`nvidia-smi` reports the RTX 5000 Ada inside WSL2)
- **Tooling status:** Git and Python 3.15 installed on Windows; Python 3.14 installed in WSL2. `uv`, `vllm`, `llama-server`, and Docker are not installed yet.

## Verified commands

None yet (project code has not been scaffolded).

## Current state and next step

- Local git repository initialized (`main`, `jetflux.project=solo`).
- Issue-based workflow enabled via `AGENTS.md` and `CLAUDE.md`.
- Provisional architecture documented in `docs/architecture.md`.
- **Next step:** Approve proposed milestones (M0–M3), initial issues, and model/backend ADR direction, then start the first spike issue in M0.

## Known risks and open questions

- WSL2 Ubuntu ships with Python 3.14; vLLM wheels require Python 3.12 (plan to manage with `uv` inside WSL2).
- `gh` token currently lacks the `project` scope (`gist`, `read:org`, `repo`, `workflow` only); needed if using a GitHub Projects board.
- Starter model choice (`Qwen/Qwen2.5-3B-Instruct` BF16 vs `Qwen/Qwen2.5-7B-Instruct` FP8/AWQ) is deferred to M0 spike/ADR.
- Workload realism vs determinism (fixed output length via `ignore_eos` vs natural EOS stopping) needs an explicit decision before M1 baseline sweeps.
