# Development

[Overview](index.md) · [Русский](../ru/development.md)

## Repository and workspace

Use Linux, Python 3.13–3.14, [uv](https://docs.astral.sh/uv/) and [just](https://just.systems/). From the repository:

```sh
just --list
just postclone
```

`postclone` creates a workspace environment with system Python and system-site packages. In the shared Lumivox GPU workspace set `export STTLAB_ORT=gpu` before recipes; replace `--extra cpu` with `--extra gpu` below. For clean CPU checks use an isolated checkout outside the workspace.

With only STTlab cloned, its declared Lumivox Core Git dependency is resolved over the network and recorded in its own `uv.lock`. A lock records a resolved commit; refreshing a mutable branch deliberately uses `uv lock --upgrade-package lumivox-core`.

## Commands

| Command | Purpose |
| --- | --- |
| `just sync` | Synchronize default dependencies |
| `just lock` / `just lock_check` | Update / verify active project or workspace lock |
| `just fmt` / `just fmt_check` | Format / verify formatting with Ruff |
| `just lint` / `just lint_fix` | Ruff lint / apply fixes |
| `just typecheck` | Strict mypy for library and tests |
| `just test` | Tests with model extras and one runtime; excludes `model` by default |
| `just precommit` | Format check, lint, types, tests and lock check |
| `just build` | Build artifacts with `uv build --no-sources --clear` |

For focused recognition changes:

```sh
uv run --extra gigaam-v4 --extra smart-turn --extra livekit-turn --extra cpu pytest tests/test_recognition.py tests/test_sources.py
```

For real Smart Turn parity, set `STTLAB_SMART_MODEL`, `STTLAB_SMART_PCM` and `STTLAB_SMART_REFERENCE` (the [isolated reference interpreter](../llm/lumivox-sttlab/references/development.md)). Run `just v4-test ROOT DEVICE` for both v4 heads, all modes and streaming contexts against the pinned recording. `ROOT` contains `onnx/`; `DEVICE` is `cpu` or `cuda`. `just v4-bench ROOT DEVICE WAV` compares loading modes on six seconds of speech. Default tests establish neither GPU placement nor recognition quality.

## Layout and boundaries

- `src/lumivox_sttlab/`: typed recognition library, model adapters and sources.
- `tests/`: deterministic tests and opt-in `model` tests.
- `doc/en/`, `doc/ru/`: equivalent user/developer documentation.
- `doc/llm/lumivox-sttlab/`: progressive-disclosure agent skill.
- `.agent/`: architecture, decisions, tasks and research probes.
- `data/`: ignored development recordings, weights and isolated probe environments.

Read [architecture](../../.agent/architecture.md), [open decisions](../../.agent/open-questions.md) and [task index](../../.agent/tasks/README.md) before implementation. Completed research probes may require historical dependencies; they are not production examples or normal import prerequisites.

Keep model runtimes reusable and mutable run state isolated and bounded. Preserve sample-time semantics and ordered outputs; do not add transport policy, global worker queues or automatic model downloads. Calls remain blocking; sequential/interleaved runs do not establish concurrent native inference safety.

Update the standalone integration skill, its Russian entry point, README and relevant English/Russian pages alongside API, behavior or setup changes. Verify examples as a consumer. After verification, retain decisions in the KB and measurements in `.agent/research/`, then delete completed briefs and queue entries.
