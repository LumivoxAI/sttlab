# Usage

[Overview](index.md) · [Русский](../ru/usage.md)

STTlab is an embeddable synchronous component library, not a server or microphone application. Recognition consumes ordered mono 16 kHz PCM S16LE (`bytes`). Calls block; run them off an asyncio event loop and serialize calls to a run. A model can be reused for independent runs, but native concurrent-call safety is not guaranteed.

## Finite WAV recognition

```python
from lumivox_sttlab import run_wav
from lumivox_sttlab.gigaam_v4 import GigaamV4

recognizer = GigaamV4("models/gigaam/v4_rnnt", device="cpu", head="e2e", mode="streaming").streaming(future_context_ms=320)
updates = run_wav(recognizer, "recordings/utterance.wav", chunk_samples=1600)
for update in updates:
    print(update.text, update.final, update.sample_end)
```

WAV input must be uncompressed mono 16 kHz, 16-bit PCM. The whole finite file is one run. `run_wav` reads all declared PCM frames into memory before creating the run, then feeds chunks; memory use is O(file size). `chunk_samples` defaults to 1600. Optional `max_samples` rejects an oversized WAV before reading PCM; it does not truncate or split it. Empty valid WAV is supported. Convert other formats externally; this helper does not resample.

## Streaming PCM

After a gap or dropped chunk, abort and start a fresh run. The recognizer cannot detect missing samples from bytes alone.

```python
from lumivox_sttlab.gigaam_v4 import GigaamV4

recognizer = GigaamV4("models/gigaam/v4_rnnt", device="cpu", head="e2e", mode="streaming").streaming(future_context_ms=320)
run = recognizer.new_run(max_samples=16_000 * 20)
try:
    for pcm in audio_chunks:  # application supplies ordered PCM bytes
        for update in run.feed(pcm):
            consume(update)
    for update in run.finish():
        consume(update)
except BaseException:
    if run.outcome is None:
        run.abort()
    raise
```

`audio_chunks` and `consume` are application-owned. Feeds must contain complete 16-bit samples. Empty feeds make no progress. The bound is in 16 kHz samples across all feeds. `feed_pcm(run, pcm, chunk_samples=1600)` divides a complete buffer into chunks and does not finish the run.

## Lifecycle and capabilities

`run.outcome` is `None` while open, then `RunOutcome.FINISHED`, `ABORTED`, `FAILED`, or `OVERFLOW`. `finish()` flushes final audio; `abort()` discards an interrupted run. Calls after termination raise `RuntimeError`. Invalid PCM raises `ValueError` without advancing the run; overflow raises `OverflowError` and terminates it. Inference errors propagate unchanged and terminate with `FAILED`.

`recognizer.capabilities` is a `RecognitionCapabilities(intermediate, requires_complete_segment)` declaration. Call `capabilities.require(intermediate=...)` to check a requirement; `IntermediateOutput.NONE` means no intermediate output is required. `finish()` is the run's required EOF operation and produces its final result where supported.

A frozen `Transcript` has `text`, run-local positive `revision`, `sample_end` (absolute sample position from run start), and `final`. Treat intermediate revisions as snapshots; do not assume append-only text unless the backend declares `APPEND_ONLY`. The API reports transcripts, not confidence values, VAD, capture or turn policy.

## Backends

- `GigaamV4(path, *, device, head, mode="both", logger=None)` (`lumivox_sttlab.gigaam_v4`) loads local v4 ONNX graphs and the selected tokenizer. `head` is `"raw"` or `"e2e"`; mode may be `"streaming"`, `"batch"` or `"both"`. Streaming mode enables `.streaming(...)`; batch mode enables complete-segment `.recognize(pcm)`. The default loads both paths. Disabled operations raise `RuntimeError`; there is no lazy load or fallback. The `logger` is an optional keyword-only `lumivox_core.logger.Logger` for sparse, safe model-initialization diagnostics; STTlab does not configure global logging.
- `SmartTurn(path, *, threads=1, logger=None)` (`lumivox_sttlab.smart_turn`) is a blocking CPU-only raw-score producer. `score(pcm) -> float` scores the latest eight seconds of mono 16 kHz PCM S16LE, left-padding short input. Install `smart-turn,cpu`; the model is separately provisioned. The optional logger follows the same injection contract.
- `Multilingual(snapshot_dir, *, logger: lumivox_core.logger.Logger | None=None)` (`lumivox_sttlab.livekit_turn`) is a synchronous CPU text scorer for LiveKit Agents only; the logger is optional and keyword-only. The application supplies the Agents SDK, licensed local snapshot and conversation history; STTlab does not commit turns or implement endpoint policy.

Model constructors accept optional keyword-only `logger: lumivox_core.logger.Logger | None = None`; no process-wide logging setup is required. See [installation](installation.md) for model assets and extras, and [API](api.md) for exact signatures.
