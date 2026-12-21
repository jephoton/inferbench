# Architecture Decision Records

Record consequential or hard-to-reverse choices here as `NNNN-short-title.md` with:
- Context and problem
- Decision criteria (stated before weighing options)
- Options considered and trade-offs
- Decision and rationale
- Status (`Proposed`, `Accepted`, `Superseded by NNNN`)

Never edit an accepted record. If a decision changes, add a new record that supersedes it and mark the old record `Superseded by NNNN`.

## Index

| ADR | Title | Status | Issue |
|---|---|---|---|
| [0001](0001-starter-model.md) | Starter model and precision for local concurrency benchmarks | Accepted | [#2](https://github.com/jephoton/inferbench/issues/2) |
| [0002](0002-backend-adapter.md) | Swappable BackendAdapter contract and telemetry boundary | Accepted | [#2](https://github.com/jephoton/inferbench/issues/2) |
| [0003](0003-load-harness-model.md) | Closed-loop load-generation model, warmup, and SSE timing rules | Accepted | [#6](https://github.com/jephoton/inferbench/issues/6) |
