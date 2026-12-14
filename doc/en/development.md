# Development

[Overview](index.md) · [Русский](../ru/development.md)

## Repository and workspace

Use Linux, Python 3.13–3.14, [uv](https://docs.astral.sh/uv/) and
[just](https://just.systems/). From the repository:

```sh
just --list
just postclone
```

`postclone` discovers the uv workspace root, creates/reuses its `.venv` with the
system Python and system-site packages, and synchronizes all workspace packages
and dependency groups, plus STTlab's `tone`, `gigaam`, `smart-turn`, `cpu` extras.
The system interpreter must itself be a supported Python version. This convention
also supports sibling projects needing system Python bindings; STTlab alone does
not require GStreamer or PipeWire.

With the complete Lumivox workspace, the parent `pyproject.toml` lists `sttlab`
alongside `core`, `devicelab` and `linklab`. The root's `override-dependencies =
["lumivox-core"]` and `lumivox-core = { workspace = true }` replace the Git Core
dependency with local editable sources. Its `uv.lock` and `.venv` are authoritative.
Run STTlab commands from `sttlab/` so checks target this project.

With only the STTlab repository cloned, it is its own uv project. Its declared
`lumivox-core @ git+https://github.com/LumivoxAI/core.git@master` is resolved over
the network and recorded in its own `uv.lock`. No sibling checkout or manual
path edit is needed. A lock records a resolved commit; refreshing a mutable
branch deliberately uses `uv lock --upgrade-package lumivox-core`.

The recipe uses `--all-extras --no-extra gpu` to include sibling extras. Do not use `--all-extras` alone: `cpu` and `gpu` conflict because both install the
`onnxruntime` module. CUDA work belongs in a separate environment with the GPU
extra and matching native libraries; `just postclone`/`just test` select CPU.

## Commands

| Command | Purpose |
| --- | --- |
| `just sync` | Synchronize default dependencies (no model extras requested) |
| `just lock` / `just lock_check` | Update / verify the active project's or workspace's lock |
| `just fmt` / `just fmt_check` | Format / verify formatting with Ruff |
| `just lint` / `just lint_fix` | Ruff lint / apply lint fixes |
| `just typecheck` | Strict mypy for library and tests |
| `just test` | CPU recognition extras; default tests exclude `model` |
| `just precommit` | Format check, lint, types, tests and lock check |
| `just build` | Build artifacts with `uv build --no-sources --clear` |

For a focused behavior change, run the affected test files, for example:

```sh
uv run --extra tone --extra gigaam --extra smart-turn --extra cpu pytest tests/test_recognition.py tests/test_sources.py
```

Opt-in real-artifact checks:

```sh
uv run --extra tone --extra gigaam --extra smart-turn --extra cpu pytest -m model
```

Model tests require the pinned recordings/weights and skip when unavailable.
Inspect their prerequisite paths before using the result as model verification.
Default tests cover lifecycle, providers, sources, rules and composition using
controlled doubles; they do not prove GPU placement or recognition quality.

## Layout and boundaries

- `src/lumivox_sttlab/`: typed library, model adapters, sources, rules and recipes.
- `tests/`: deterministic tests and opt-in `model` tests.
- `doc/en/`, `doc/ru/`: equivalent user/developer documentation.
- `doc/llm/lumivox-sttlab/`: progressive-disclosure agent skill.
- `.agent/`: architecture, decisions, tasks and research probes.
- `data/`: ignored development recordings, weights and isolated probe environments.

Read [architecture](../../.agent/architecture.md),
[open decisions](../../.agent/open-questions.md) and
[task index](../../.agent/tasks/README.md) before implementation. Only the index
assigns work; `.agent/archive/` holds historical evidence and ideas. Completed research
probes may require historical dependencies and temporary upstream clones; they
are not production examples or prerequisites for normal imports.

Keep model runtimes reusable and mutable run state isolated and bounded. Preserve
sample-time semantics and ordered outputs; do not add transport policy, global
worker queues or automatic model downloads. Calls remain blocking and serialized;
sequential/interleaved runs are not evidence of concurrent native inference safety.
No example threshold becomes an evaluated preset by being documented.

After each task, update affected README, English/Russian documentation and skill
references together with implementation. Update the knowledge base when durable
constraints or task status change. Document observable behavior, not a work log.
