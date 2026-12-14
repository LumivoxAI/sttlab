---
name: lumivox-sttlab
description: Integrate or troubleshoot Lumivox STTlab in Python for bounded synchronous speech recognition, turn observations and rules, experimental composed pipelines, or finite PCM WAV input; also use when modifying STTlab itself. Not for microphone capture, transport/server integration, conversation policy, or validated production presets.
---

# Lumivox STTlab

Read only the references needed for the task:

- [Setup](references/setup.md) — Git dependency, optional model/runtime extras, standalone versus workspace installs, model artifacts and provider failures.
- [Recognition](references/recognition.md) — batch versus streaming protocols, PCM/run contract, capabilities, transcript revisions, T-one and GigaAM v3/v4 behavior and migration.
- [Turn signals and rules](references/turn.md) — typed observations, silence tracking, deterministic trigger rules, and smart-turn scoring.
- [Composition](references/composition.md) — the two experimental pipeline recipes, event identities, lifecycle and failure handling.
- [Sources and integration](references/sources.md) — WAV adapter, application-fed audio, bounds and integration limits.
- [Development](references/development.md) — repository layout, local model assets and project checks.

STTlab is synchronous, blocking, experimental software. Batch recognizers consume a complete caller-owned segment via `recognize(pcm)`; streaming recognizers expose bounded independent runs. Do not invent chunking or run bounds for batch inference. It accepts ordered mono
16-kHz PCM S16LE bytes and keeps per-run mutable state separate from reusable
loaded model objects. Feed and lifecycle calls for a run must be serialized by
the caller; keep them off an async event loop. This does not promise concurrent
inference safety across runs. Model feasibility checks are not quality
validation, and no production presets or callback/optimistic-publication
contract are provided. Applications own scheduling, transport, policy and any
reaction to returned events.

Use the supported package exports from `lumivox_sttlab`; model classes live in
`lumivox_sttlab.tone`, `.gigaam`, and `.smart_turn`, while turn and composition
APIs live in their respective modules. Do not infer interchangeability from a
shared interface: consult capabilities before selecting a backend.
