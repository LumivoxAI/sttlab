# Develop STTlab

STTlab is a Python package under `src/lumivox_sttlab/`; tests are under `tests/`. Core recognition contracts live in `recognition.py`, finite WAV input in `sources.py`, and model adapters in `gigaam_v4.py`, `smart_turn.py` and `livekit_turn.py`. Keep public reference docs aligned when those contracts change. Application policy, capture, scheduling, endpoint decisions and dispatch belong to consumers, not this library. Do not describe feasibility checks as quality evaluation or a preset.

## Workspace and checks

The root `justfile` workflows are:

- `just --list` — list tasks.
- `just postclone` — create/sync the development environment with system site packages and all model extras and one runtime. Default CPU; export `STTLAB_ORT=gpu` for the shared CUDA workspace with its CPU wheel override. Replace `--extra cpu` with `--extra gpu` there.
- `just sync`, `just lock`, `just lock_check` — synchronize, resolve lock, verify lock.
- `just fmt_check`, `just lint`, `just typecheck` — formatting check, Ruff lint, mypy.
- `just test` — pytest with all model extras and the selected runtime; `model` tests are excluded by default.
- `just precommit` — fmt_check, lint, typecheck, test and lock_check.
- `just build` — build without local uv source overrides.
- `just v4-test ROOT DEVICE` — both heads and all loading modes against the pinned reference; `ROOT` contains `onnx/`, `DEVICE` is `cpu` or `cuda`. `just v4-bench ROOT DEVICE WAV` compares fresh processes on six seconds of speech. For CUDA set `STTLAB_ORT=gpu` and supply CUDA libraries.
- `just smart-turn MODEL WAV`, `just livekit-turn SNAPSHOT 'FINAL TEXT'` — offline examples. First cache dependencies with `uv sync --locked --extra smart-turn --extra livekit-turn --extra cpu` and `uv run --with livekit-agents==1.9.5 --with livekit==1.2.1 python -V`. Use non-sensitive text only. For Smart parity set `STTLAB_SMART_MODEL`, `STTLAB_SMART_PCM` (spoken raw mono 16 kHz S16LE file) and `STTLAB_SMART_REFERENCE` (separate Python with NumPy 2.3.3, Transformers 4.57.1 and CPU ORT 1.25.1), then `uv run --extra smart-turn --extra cpu pytest -m model tests/test_smart_turn.py`.
For focused checks, run the relevant test file, e.g. `uv run --extra gigaam-v4 --extra cpu pytest tests/test_recognition.py`; model-marked tests require local documented artifacts/recordings in gitignored `data/` and an appropriate runtime. Constructors do not fetch models. Keep weights and recordings out of Git. Do not infer model quality from unit or feasibility checks.

## Durable project knowledge and user docs

Use `.agent/tasks/README.md` as the sole work queue. `.agent/archive/` contains historical evidence and proposals, not pending work.

After verification, move durable constraints and decisions into the KB, measurements and reproduction into `.agent/research/`, and delete completed briefs and queue entries. Keep only unfinished work in the queue.

When principles, APIs, behavior, dependencies, setup or limitations change, update this skill package in the same change, including the Russian entry point. A consumer must be able to integrate using only the installed skill and its references. Check both entry points, relative links and affected examples. Keep README and English/Russian user docs aligned. Do not turn pilot findings into production defaults.
Model constructors accept an optional keyword-only `lumivox_core.logger.Logger | None` for structured initialization diagnostics. Do not add process-wide logging setup or log user input, paths, or exception data.
