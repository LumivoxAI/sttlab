# Develop STTlab

STTlab is a Python package under `src/lumivox_sttlab/`; tests are under `tests/`. Core contracts live in `recognition.py`, turn signals/rules in `turn.py`, synchronous recipes in `composition.py`, finite WAV input in `sources.py`, and optional model adapters in `tone.py`, `gigaam.py`, and `smart_turn.py`. Keep public reference docs aligned when those contracts change. Do not describe feasibility checks as quality evaluation or a preset.

## Workspace and checks

The root `justfile` workflows are:

- `just --list` — list tasks.
- `just postclone` — create/sync the root workspace environment with system site packages and tone, gigaam, smart-turn, CPU extras. `--all-extras --no-extra gpu` includes sibling extras without installing both ONNX runtimes.
- `just sync`, `just lock`, `just lock_check` — synchronize, resolve lock, verify lock.
- `just fmt_check`, `just lint`, `just typecheck` — formatting check, Ruff lint, mypy.
- `just test` — pytest with tone/gigaam/CPU extras; `model` tests are excluded by default.
- `just precommit` — fmt_check, lint, typecheck, test and lock_check.
- `just build` — build without local uv source overrides.

For focused checks, run the relevant test file, e.g. `uv run --extra tone --extra gigaam --extra cpu pytest tests/test_recognition.py`; model-marked tests require local documented artifacts/recordings in gitignored `data/` and an appropriate runtime. Constructors do not fetch models. Keep weights and recordings out of Git. Do not infer model quality from unit or feasibility checks.

## Durable project knowledge and user docs

Use `.agent/tasks/README.md` as the sole work queue. `.agent/archive/` contains historical evidence and proposals, not pending work.

For contract/design changes, update the relevant `.agent/architecture.md` or `.agent/open-questions.md`, and the linked `.agent/tasks/` document / `.agent/tasks/README.md` when status, dependencies or scope change; preserve resolved-versus-proposed distinctions. For user-visible behavior changes, maintain the matching `doc/en/` and equivalent `doc/ru/` pages and the relevant `doc/llm/` skill references. Keep links relative and verify their targets when parent documentation is assembled. Do not turn temporary experiment findings into accepted presets or stable guarantees without evidence.
