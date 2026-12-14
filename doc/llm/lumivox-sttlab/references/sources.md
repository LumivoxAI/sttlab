# Sources and application integration

STTlab is source-neutral: callers supply ordered mono 16-kHz PCM S16LE bytes and explicit lifecycle calls. It does not open microphones, decode arbitrary audio formats, depend on transport/server objects, or schedule work. Keep inference off async event loops; the caller owns workers, backpressure, admission and application policy. Serialize feed/finish/abort calls per run. A shared loaded model does not imply concurrent inference safety.

## Raw PCM helper

`feed_pcm(run, pcm: bytes, *, chunk_samples: int = 1600) -> tuple[Transcript, ...]` (exported from `lumivox_sttlab`) accepts already-decoded raw PCM, not a file container. It requires `bytes` with even length and positive non-bool integer chunk size in samples; feeds each chunk with `speech=True`, does not finish the run, and returns all updates concatenated in order. Empty PCM makes zero feed calls and returns `()`. Run `finish()` explicitly, even after an empty buffer.

## Finite WAV convenience

`from lumivox_sttlab import run_wav`. Call `run_wav(recognizer, path, *, chunk_samples=1600, max_samples=None)` with a string or path-like filename. Only uncompressed mono PCM16 WAV at 16 kHz is accepted. Unsupported or truncated WAV raises `ValueError`. Both size arguments use samples and must be positive non-bool integers when supplied. The entire file is read into memory. A file over `max_samples` raises `OverflowError` before reading the audio or starting inference. No automatic utterance splitting.

- Batch: `final, = run_wav(model, path, max_samples=limit)` calls `recognize` once, including for an empty WAV. `chunk_samples` is validated but not used to split audio.
- Streaming: `updates = run_wav(stream, path, max_samples=limit)` creates one run, feeds chunks with `speech=True`, then finishes. The tuple includes all intermediate results and ends with the final. An empty WAV still finishes normally.

## Feeding application audio

```python
import os
from lumivox_sttlab.gigaam_v4 import GigaamV4

recognizer = GigaamV4(os.environ["STTLAB_V4_DIR"], device=os.environ["STTLAB_V4_DEVICE"],
                      head=os.environ["STTLAB_V4_HEAD"]).streaming(future_context_ms=320)
run = recognizer.new_run(max_samples=16_000 * 30)
try:
    for pcm, speech in ordered_chunks:
        updates = run.feed(pcm, speech=speech)
        consume(updates)
    consume(run.finish())
except BaseException:
    if run.outcome is None:
        run.abort()
    raise
```

Each feed must contain an even number of bytes and represent contiguous complete samples. `speech` must be bool and labels supplied samples uniformly. Silence labels affect silence tracking, not recognition audio. Sample bounds—not pauses between method calls—advance duration and policies. Loss, reordering or omitted samples break continuity; do not silently continue the same stateful run after a gap. Finish is the explicit end-of-input boundary and allows final flush; abort means unusable/interrupted input. Handle `RunOutcome` and errors distinctly.

Use a new run for each utterance/segment while reusing the loaded model object. Set a sample bound appropriate to expected input and retained stages. `TextEndpointBatchPipeline` retains audio up to its configured run bound for its post-EOF pass; understand its memory cost. No automatic callback/optimistic publication, server lifecycle integration, conversation decisions or output dispatch is supplied.
