# Repository development workflows.

ort := env_var_or_default("STTLAB_ORT", "cpu")
other := if ort == "gpu" { "cpu" } else { "gpu" }

default:
    @just --list

# Create or synchronize the complete local development environment.
postclone:
    cd "$(uv workspace dir)" && uv venv --allow-existing --python /usr/bin/python3 --system-site-packages
    uv sync --python /usr/bin/python3 --all-packages --all-groups --all-extras --no-extra {{other}}

# Synchronize the default project and development dependencies.
sync:
    uv sync

# Resolve and update the committed dependency lockfile.
lock:
    uv lock

# Verify that the lockfile matches pyproject.toml.
lock_check:
    uv lock --check

fmt:
    uv run ruff format .

fmt_check:
    uv run ruff format --check .

lint:
    uv run ruff check .

lint_fix:
    uv run ruff check --fix .

typecheck:
    uv run mypy

test:
    uv run --all-extras --no-extra {{other}} pytest

# Offline Pipecat v3.2 CPU score for one mono 16 kHz PCM16 WAV.
smart-turn model wav:
    @uv run --offline --locked --no-dev --extra smart-turn --extra {{quote(ort)}} python doc/llm/lumivox-sttlab/scripts/smart_turn_wav.py {{quote(model)}} {{quote(wav)}}

# Offline Agents smoke for a cumulative Russian segment final.
livekit-turn snapshot text:
    @uv run --offline --locked --no-dev --extra livekit-turn --extra {{quote(ort)}} --with livekit-agents==1.9.5 --with livekit==1.2.1 python doc/llm/lumivox-sttlab/scripts/livekit_turn_smoke.py {{quote(snapshot)}} {{quote(text)}}

# Build artifacts without local uv source overrides.
build:
    uv build --no-sources --clear

# Run the fast, required checks before creating a commit.
precommit: fmt_check lint typecheck test lock_check
