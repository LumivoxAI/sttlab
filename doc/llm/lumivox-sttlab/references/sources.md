# Sources and application integration

STTlab is source-neutral: callers supply ordered mono 16-kHz PCM S16LE bytes and explicit lifecycle calls. It does not open microphones, decode arbitrary audio formats, depend on transport/server objects, or schedule work. Keep inference off async event loops; the caller owns workers, backpressure, admission and application policy. Serialize feed/finish/abort calls per run. A shared loaded model does not imply concurrent inference safety.

## Raw PCM helper

`feed_pcm(run, pcm: bytes, *, chunk_samples: int = 1600) -> tuple[Transcript, ...]` (exported from `lumivox_sttlab`) accepts already-decoded raw PCM, not a file container. It requires `bytes` with even length and positive non-bool integer chunk size in samples; feeds each chunk with `speech=True`, does not finish the run, and returns all updates concatenated in order. Empty PCM makes zero feed calls and returns `()`. Run `finish()` explicitly, even after an empty buffer.

## Finite WAV convenience

`run_wav(recognizer, path: str | os.PathLike[str], *, chunk_samples: int = 1600, max_samples: int | None = None) -> tuple[Transcript, ...]` is exported from `lumivox_sttlab`. It accepts only uncompressed mono 16-bit PCM WAV at exactly 16 kHz. A valid file becomes one run, every chunk is marked `speech=True`, and it is finished at EOF; returned value combines feed updates then finish updates. It reads the entire declared PCM into memory before chunking, even for Tone. Limit untrusted inputs with `max_samples`. It does not split internal utterances. `chunk_samples` must be positive. Supplied `max_samples` must be a positive non-bool integer; longer files raise `OverflowError` before run creation rather than truncating or splitting. Unsupported/truncated WAV data raises `ValueError`.

An empty but valid WAV also creates a bounded run (using a one-sample bound when no maximum is supplied), feeds nothing, and calls finish; its output is whatever the recognizer's final flush returns. Do not equate empty input with abort.

## Feeding application audio

```python
from lumivox_sttlab import RunOutcome
from lumivox_sttlab.tone import Tone

recognizer = Tone("models/tone.onnx")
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
