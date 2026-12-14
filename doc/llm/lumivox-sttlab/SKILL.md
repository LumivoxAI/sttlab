---
name: lumivox-sttlab
description: Integrate or troubleshoot Lumivox STTlab in Python, including GigaAM v4 batch and streaming ASR, multilingual ONNX CTC, PCM WAV, turn signals and experimental recipes, or modify STTlab itself. Not for microphone capture, transport, servers or conversation policy.
---

# Lumivox STTlab

For GigaAM v4, read [setup](references/setup.md) and [recognition](references/recognition.md). Use `gigaam-v4` with dynamic FP32 graphs. Choose fixed `mode="streaming"`, `"batch"`, or default `"both"` according to the required operation; mode determines which graph subset must be provisioned and cannot be switched later. For all models install exactly one ONNX Runtime (`cpu` or `gpu`); both turn scorers run on CPU even with the GPU build. The runnable example covers local weights, batch and streaming with one `lumivox_sttlab.gigaam_v4.GigaamV4` instance. For a Russian assistant demo, start with `head="e2e"` and `future_context_ms=320`; this is a pilot choice, not a production default or a latency guarantee. For multilingual ONNX CTC batch recognition, use `gigaam` and exactly one of `cpu` or `gpu`.

- [Setup](references/setup.md): dependencies, explicit model provisioning, device and provider errors for each backend.
- [Recognition](references/recognition.md): imports, PCM, snapshots, lifecycle, errors and GigaAM v4 and multilingual CTC.
- [Sources](references/sources.md): WAV input and application-fed audio.
- [Turn signals](references/turn.md): observations and rules. For a local completion score, read [setup](references/setup.md) first. Choose [Smart Turn v3.2 CPU](scripts/smart_turn_wav.py) for current-turn audio or [Multilingual](scripts/livekit_turn_smoke.py) for Russian segment finals inside LiveKit Agents only. Reuse the session Silero VAD; only LiveKit commits turns.
- [Composition](references/composition.md): experimental recipes and event identities.
- [Development](references/development.md): only when changing STTlab itself.

Pass contiguous mono 16 kHz PCM S16LE bytes. For a complete segment call `recognize(pcm)` once on a batch-capable instance. For live audio create one bounded run per utterance on a streaming-capable instance. In streaming-only mode, `recognize()` raises `RuntimeError`; in batch-only mode, requesting `.streaming(...)` raises `RuntimeError`. Finish once at explicit EOF; abort an interrupted run. Do not automatically run both modes. Keep blocking calls off the event loop and serialize access across all views of a loaded model. The application owns capture, scheduling, endpoint decisions and dispatch. Verify a known spoken clip on the requested device, not just imports or empty input.
