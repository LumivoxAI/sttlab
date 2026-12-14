# Development

[Overview](index.md) · [Русский](../ru/development.md)

## Repository and workspace

Use Linux, Python 3.13–3.14, [uv](https://docs.astral.sh/uv/) and
[just](https://just.systems/). From the repository:

```sh
just --list
just postclone
```

`postclone` creates a workspace environment with system Python and system-site packages. In the shared Lumivox GPU workspace set `export STTLAB_ORT=gpu` before recipes: the root override excludes the CPU distribution required by Silero. Replace `--extra cpu` with `--extra gpu` below. The shared lock and local Core apply. For clean CPU checks use an isolated checkout outside the workspace.

With only the STTlab repository cloned, it is its own uv project. Its declared
`lumivox-core @ git+https://github.com/LumivoxAI/core.git@master` is resolved over
the network and recorded in its own `uv.lock`. No sibling checkout or manual
path edit is needed. A lock records a resolved commit; refreshing a mutable
branch deliberately uses `uv lock --upgrade-package lumivox-core`.

`just test` and `just postclone` select CPU by default. Never combine both ONNX Runtime distributions.

## Commands

| Command | Purpose |
| --- | --- |
| `just sync` | Synchronize default dependencies (no model extras requested) |
| `just lock` / `just lock_check` | Update / verify the active project's or workspace's lock |
| `just fmt` / `just fmt_check` | Format / verify formatting with Ruff |
| `just lint` / `just lint_fix` | Ruff lint / apply lint fixes |
| `just typecheck` | Strict mypy for library and tests |
| `just test` | All model extras, one runtime; default tests exclude `model` |
| `just precommit` | Format check, lint, types, tests and lock check |
| `just build` | Build artifacts with `uv build --no-sources --clear` |

For a focused behavior change, run the affected test files, for example:

```sh
uv run --extra gigaam --extra gigaam-v4 --extra smart-turn --extra livekit-turn --extra cpu pytest tests/test_recognition.py tests/test_sources.py
```

Opt-in real-artifact checks: for Smart Turn set `STTLAB_SMART_MODEL` to the v3.2 CPU file and `STTLAB_SMART_PCM` to a nonempty raw spoken mono 16 kHz S16LE clip.

```sh
uv run --extra gigaam --extra gigaam-v4 --extra smart-turn --extra livekit-turn --extra cpu pytest -m model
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

Update the standalone integration skill, its Russian entry point, README and
relevant English/Russian pages alongside API, behavior or setup changes. Verify
examples as a consumer. After verification, retain decisions in the KB and
measurements in `.agent/research/`, then delete completed briefs and queue entries.
