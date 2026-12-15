---
name: lumivox-sttlab
description: Integrate or troubleshoot Lumivox STTlab in Python for GigaAM v4 batch and streaming ASR, PCM/WAV handling, or Smart Turn and LiveKit turn scoring, or modify STTlab itself. Not for microphone capture, transport, servers, or conversation policy.
---

# Lumivox STTlab

Use this skill to integrate the component library, not to build an application-level voice-agent pipeline. The application owns capture, buffering policy, scheduling, correlation, timing, endpoint decisions and dispatch. STTlab does not coordinate these components.

- [Setup](references/setup.md): install dependencies, provision GigaAM v4 assets and choose CPU or CUDA; includes scorer setup and licensing.
- [Recognition](references/recognition.md): GigaAM v4 batch/streaming APIs, shared contracts, PCM input, runs and output semantics.
- [Sources](references/sources.md): WAV input and application-fed audio.
- [Development](references/development.md): repository workflows when changing STTlab itself.
- [Smart Turn WAV example](scripts/smart_turn_wav.py): standalone current-turn score.
- [LiveKit turn example](scripts/livekit_turn_smoke.py): LiveKit Agents scoring only; observe the model license before provisioning.
- [GigaAM v4 exporter](scripts/export_v4.py): provision dynamic FP32 graphs as described in setup.

For GigaAM v4 use dynamic FP32 graphs and choose one fixed `mode="streaming"`, `"batch"`, or default `"both"` according to the operations required. Mode selects the graph subset loaded and cannot be changed later. Use `head="raw"` for unformatted recognition or `head="e2e"` for formatted text; neither guarantees verbatim dictation. For all models install exactly one ONNX Runtime (`cpu` or `gpu`). Turn scorers use CPU even with the GPU build; a CUDA provider does not mean every graph node runs on GPU. The runnable recognition example demonstrates batch and streaming alternatives through one instance; it is not a required two-pass pipeline.

Pass contiguous mono 16 kHz PCM S16LE bytes without a WAV header. For a complete segment call `recognize(pcm)` once on a batch-capable instance. For live audio create one bounded run per utterance using a streaming-capable instance, feed ordered packets, and call `finish()` once at explicit EOF; abort an interrupted run. `feed(pcm)` consumes samples including silence. Streaming updates are whole text snapshots: with `APPEND_ONLY`, replace displayed text rather than append it. Do not execute actions on intermediate text. Blocking inference must stay off the event loop; serialize access across all views of a loaded model. Check `capabilities.require(intermediate=IntermediateOutput.APPEND_ONLY)` when the consumer needs append-only updates. Do not automatically run both modes or infer endpoint decisions from model output.

The three model constructors accept an optional keyword-only `logger: lumivox_core.logger.Logger | None = None`. Logging is opt-in and limited to safe model initialization diagnostics; consumers need not configure logging. STTlab does not configure global logging, assign application correlation, or report application/turn timing. Never send user audio, recognized text, paths or caller data to logs.
