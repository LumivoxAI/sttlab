# Usage

[Overview](index.md) · [Русский](../ru/usage.md)

STTlab is an embeddable synchronous component library, not a server, microphone application, or command-line demo. Its recognition contract consumes ordered mono 16 kHz PCM S16LE (`bytes`) in bounded runs. Calls block; run them off an asyncio transport/event loop and serialize calls to each run. A loaded model can be reused for independent runs, but this API does not claim that every provider/session is safe for concurrent calls.

## Finite WAV recognition

```python
from lumivox_sttlab import run_wav
from lumivox_sttlab.gigaam_v4 import GigaamV4

recognizer = GigaamV4("models/gigaam/v4_rnnt", device="cpu", head="e2e").streaming(future_context_ms=320)
updates = run_wav(recognizer, "recordings/utterance.wav", chunk_samples=1600)
for update in updates:
    print(update.text, update.final, update.sample_end)
```

The caller supplies the model and recording paths. WAV input must be uncompressed mono 16 kHz, 16-bit PCM. The whole finite file is one run and each chunk is labelled `speech=True`; EOF calls `finish()`. The implementation reads all declared PCM frames into memory before creating the run, then `feed_pcm` chunks that in-memory buffer; memory use is therefore O(file size), including for streaming-capable recognizers. `chunk_samples` defaults to 1600 (100 ms at 16 kHz). `max_samples` optionally rejects a longer file from the WAV frame count before reading PCM or creating a run; it never truncates or splits the file. An empty, valid WAV is supported and still yields the recognizer's final empty-run result. Malformed/unsupported WAVs, truncated data and invalid limits raise errors; if consumption fails, an active run is aborted before the exception propagates.

## Streaming PCM

After a gap or dropped chunk, abort and start a fresh run. The recognizer cannot detect a missing sample from bytes alone. Split chunks at every speech-label change; waiting between calls never advances silence.

```python
from lumivox_sttlab.gigaam_v4 import GigaamV4

recognizer = GigaamV4("models/gigaam/v4_rnnt", device="cpu", head="e2e").streaming(future_context_ms=320)
run = recognizer.new_run(max_samples=16_000 * 20)
try:
    # pcm is supplied by the embedding application, already mono PCM S16LE at 16 kHz
    for pcm, speech in audio_chunks:
        for update in run.feed(pcm, speech=speech):
            consume(update)
    for update in run.finish():
        consume(update)
except BaseException:
    if run.outcome is None:
        run.abort()
    raise
```

`audio_chunks` and `consume` above are application-owned, intentionally not a STTlab CLI or built-in capture facility. Feeds must contain complete 16-bit samples; `speech` must be a bool and labels the entire feed uniformly. The label does not suppress audio: recognizers consume all samples. Empty feeds yield no input progression. The run's bound is in 16 kHz samples, across all feeds. `feed_pcm(run, pcm, chunk_samples=1600)` divides one buffer into same-sized chunks (with a final short chunk), all `speech=True`; it does not finish the run.

## Recognition lifecycle and capabilities

`run.outcome` is `None` while open, then `RunOutcome.FINISHED`, `ABORTED`, `FAILED`, or `OVERFLOW`. `finish()` flushes final audio; `abort()` discards an interrupted run and does not publish a final transcript. Calls after termination raise `RuntimeError`. In the concrete recognizers, malformed PCM or a non-bool speech label raises `ValueError` without advancing or terminating the run; overflow raises `OverflowError` and terminates with `OVERFLOW`. Inference errors propagate unchanged and terminate with `FAILED`.

`recognizer.capabilities` is a `RecognitionCapabilities(intermediate, requires_complete_segment, final_flush)` declaration. Call `capabilities.require(intermediate=..., final_flush=True)` before connecting a component that requires a particular kind of early output or final flush. `IntermediateOutput.NONE` and `REVISABLE_PARTIALS` are distinct; `NONE` requests no intermediate kind. Final flush means the recognizer emits a final result at run EOF; it does not mean another separate recognizer cannot later replace/select a result.

A frozen `Transcript` has `text`, run-local positive `revision`, `sample_end` (absolute position from run start), and `final`. Treat intermediate revisions as snapshots; consumers should not assume append-only text unless their chosen backend's declared output semantics justify that. The synchronous API reports transcripts/events, not confidence values, VAD, device capture, or a full turn-taking policy.

## Backend choices

- `Gigaam(model, path, *, quantization=None, providers=DEFAULT_PROVIDERS)` (`lumivox_sttlab.gigaam`) loads a local onnx-asr model directory for either multilingual CTC variant. It is batch-only: call `recognize(pcm)` to validate and infer one complete segment, receiving one final transcript (empty input is valid). No run, chunking or bound is needed; enforce application limits before calling. Install `gigaam` and one ONNX Runtime extra.
- `GigaamV4(path, *, device, head, mode="both")` (`lumivox_sttlab.gigaam_v4`) loads local v4 ONNX graphs + the selected tokenizer with explicit `device`, `head="raw"` or `"e2e"`, and keyword-only `mode="streaming"|"batch"|"both"`. The default preserves both operations. Streaming mode loads only its graph subset, rejects `recognize()` with `RuntimeError`, and declares `APPEND_ONLY`, `requires_complete_segment=False`, `final_flush=True`. Batch mode loads only encoder/advance plus tokenizer, supports full-context `recognize(pcm)`, and rejects requests for `.streaming(...)` with `RuntimeError`. The mode is fixed per model; no lazy loading or fallback occurs, `.mode` is read-only. See [asset subsets](examples.md#provision-only-the-selected-gigaam-v4-path). V4 emits cumulative `APPEND_ONLY` snapshots from nonempty selected-head deltas (including unfinished words); flush appends its delta verbatim and always returns one final snapshot. No token trimming, whitespace cleanup or head mixing. Install optional `gigaam-v4` plus `cpu` or `gpu`, not upstream GigaAM. No automatic download; future context is not measured latency.
- `SmartTurn(path, *, threads=1)` (`lumivox_sttlab.smart_turn`) is a blocking CPU-only raw score producer. `score(pcm) -> float` scores the latest eight seconds of current-turn mono 16 kHz PCM S16LE, left-zero-padding short input and keeping the latest eight seconds of long input. It requires `bytes`; non-bytes or malformed/empty input raises `TypeError`/`ValueError`, missing files raise `FileNotFoundError`, and an incorrect SHA-256 raises `ValueError`. Install `smart-turn,cpu`; calls block and should be serialized. Keep current-turn audio, including real silence, re-score after continuation and discard stale results. No download, VAD, timer or endpoint policy is included.

Only multilingual CTC adapters try CPU by default if CUDA is unavailable or fails to initialize. V4 uses the explicit ONNX Runtime device without fallback. For CTC, check `.provider` or require CUDA with `providers=["CUDAExecutionProvider"]`. These implementations require externally supplied artifacts and compatible runtime dependencies; they do not establish validated turnkey presets or general accuracy/latency guarantees.

## Turn observations and deterministic rules

See [API reference](api.md#turn-observations-and-rules) for all fields/signatures. The `turn` module is experimental composition building-block API, not a stable trigger DSL. `SilenceTracker(source=..., max_samples=...)` accepts the same mono PCM feeds and speech labels as recognition and emits one `SilenceObservation` per non-empty feed. Positions are absolute sample offsets. Speech resets the current silence; a non-speech observation carries the current silence start, even across chunks. `finish()`/`abort()` emit lifecycle observations, not recognition outcomes. The tracker enforces its own bound and terminal lifecycle.

Rules are pure: `evaluate(observation, state=RuleState())` returns `RuleEvaluation(state, actions)`. Keep the returned state for that rule and run; do not share it between independent runs. Events are matched by source and type; repeated event IDs are ignored, decreasing IDs raise `ValueError`. Edge firing emits on a false-to-true condition transition; level firing emits each matching event (silence level rules can repeat at specified sample intervals). Selections are opaque action identifiers with source/event/sample attribution. They do not execute actions.

## Experimental composition recipes

The text rule sees only transcripts returned by `feed()`. Even a non-final phrase first emitted by `finish()` is not scored. If no rule fired before EOF, the streaming final wins and batch never starts.

These two explicitly wired synchronous recipes are experimental, not presets. Constructors validate source distinctions, rule type/source and recognition capabilities. Both preserve event attribution, propagate errors, and expose terminal `outcome`/`failure`; they do not provide optimistic/callback/concurrent guarantees.

`SilenceEndpointPipeline(recognizer, *, recognizer_source, silence_source, rule)` streams recognition and separately tracks caller-labelled silence. Each feed returns ordered `RecognitionEvent`, `ObservationEvent`, and external `ActionEvent` items. Silence rule actions are external selections for the embedding application to dispatch. Finish emits an input lifecycle observation and selected final recognizer output. The recognizer and silence sources must differ; recognizer must stream and flush.

`TextEndpointBatchPipeline(streaming, batch, scorer, *, streaming_source, batch_source, input_source, rule)` scores each intermediate streaming transcript via a caller-provided blocking scorer implementing `source` and `score(transcript, *, transcript_source, event_id, sample_end)`. A matching `ScoreRule` can select an external action and request the internal `activate_batch_after_finish` action once. Only on explicit finish does it run the batch recognizer on retained complete audio. The batch final is selected and carries `supersedes` pointing to the latest streaming transcript; if no batch was requested, the streaming final is selected. Scores must identify the exact transcript source/revision/end or the run fails. External actions are caller-dispatched; the internal activation action is recipe control, not a caller command. The recipe retains bounded input until finish and releases it on termination.

A stage exception propagates unchanged; `.failure` retains `StageFailure(stage, shared_runtime, exception)` when a composed stage fails. `RuntimeFailure` is a marker callers may raise to identify shared-runtime failures; the library does not automatically retry, recover or manage a provider. Bounds terminate runs rather than silently truncating audio.