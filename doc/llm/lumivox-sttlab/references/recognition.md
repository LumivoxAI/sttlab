# Recognition

## GigaAM v4: two independent recognition paths

Use the environment and graph subsets from [setup](setup.md). Select `head="e2e"` for formatted text (case, punctuation, possibly digits) or `head="raw"` for unformatted recognition. Neither guarantees verbatim dictation. Pick one head per loaded model; never combine their output. `device="cpu"` or `device="cuda"` is explicit.

`GigaamV4(path, *, device, head, mode="both")` fixes graph loading for the lifetime of the instance. Use `mode="streaming"` for `.streaming(...)` alone or `mode="batch"` for full-context `.recognize(pcm)` alone. Default `"both"` loads separate encoders, without scheduling a second pass. A disabled operation raises `RuntimeError` immediately; invalid mode raises `ValueError` before asset access. Check read-only `.mode`, not method presence. Streaming-only capabilities are `APPEND_ONLY`, `requires_complete_segment=False`, `final_flush=True`; otherwise the model describes batch recognition. Use the streaming view to start runs. Its sessions are reused across 160, 320 and 640 ms contexts; future context is not chunk size, endpoint delay or time to first text.

### Consumer smoke check

Use a short known spoken recording (up to 30 seconds in this example). If needed, convert it explicitly with `ffmpeg -i recording.wav -ac 1 -ar 16000 -f s16le speech.pcm`. Save the following as `check_asr.py` and run `uv run python check_asr.py speech.pcm` with the setup variables exported. This compares two alternatives, not a required two-pass pipeline.

```python
import os
import sys
from pathlib import Path

from lumivox_sttlab import RunOutcome
from lumivox_sttlab.gigaam_v4 import GigaamV4

pcm = Path(sys.argv[1]).read_bytes()
limit = 30 * 16_000
assert 0 < len(pcm) <= 2 * limit and len(pcm) % 2 == 0
model = GigaamV4(os.environ["STTLAB_V4_DIR"], device=os.environ["STTLAB_V4_DEVICE"],
                 head=os.environ["STTLAB_V4_HEAD"])
batch = model.recognize(pcm)
print("batch:", batch.text)

stream = model.streaming(future_context_ms=320)
run = stream.new_run(max_samples=limit)
previous = ""
try:
    for offset in range(0, len(pcm), 640):  # example: 20 ms, including short tail
        for update in run.feed(pcm[offset:offset + 640]):
            assert not update.final and update.text.startswith(previous)
            previous = update.text
            print(update.revision, update.sample_end, update.text)
    final, = run.finish()
finally:
    if run.outcome is None:
        run.abort()
print("stream:", final.text)
assert run.outcome is RunOutcome.FINISHED and final.text.startswith(previous)
for result in (batch, final):
    assert result.final and result.sample_end == len(pcm) // 2 and result.text.strip()
```

Compare both texts with what was said, especially names, negation, amounts and units. They need not match each other. The nonblank assertion is for known speech only. Silence, empty input or very short input can legitimately yield blank text. A stream may emit nothing until `finish()`.

For a minimal deployment set the matching `mode` in the constructor, omit the disabled path and check only the enabled result. With streaming-only, even `model.recognize(b"")` must raise `RuntimeError`; with batch-only, `model.streaming(future_context_ms=320)` must raise before audio arrives.

### Live integration

Load once, retain `stream`, create a fresh `run` per utterance. Replace the file loop with ordered application packets; no need to accumulate the utterance or replay it at EOF. Use one serialized worker per loaded model, including its batch and streaming views. Keep blocking calls off the async event loop. Interleaving independent runs does not establish concurrent inference safety.

V4 `IntermediateOutput.APPEND_ONLY` means each update is the **whole current text**. Replace displayed text with `update.text`; never append snapshots, trim whitespace or infer word boundaries. A snapshot can end mid-word. Only `finish()` returns the single final, even if unchanged. Do not execute actions on a fragment. On capture loss or cancellation abort the active run instead of finishing it. A new contiguous segment needs a new run.

## Shared contracts

Import `BatchRecognizer`, `StreamingRecognizer`, `RecognitionRun`, `Transcript`, `RunOutcome`, `IntermediateOutput`, `RecognitionCapabilities`, `feed_pcm` and `run_wav` from `lumivox_sttlab`. Model classes are in their own modules.

- Input: ordered mono 16 kHz PCM S16LE `bytes`, two bytes per sample, no WAV header. For files see [sources](sources.md). Chunk size is independent of model windows.
- `BatchRecognizer.recognize(pcm: bytes) -> Transcript`: one complete caller-owned segment, one final (revision 1, `sample_end=len(pcm)//2`), including empty input. Enforce application limits before calling. No run, feed, abort or finish.
- `StreamingRecognizer.new_run(*, max_samples: int) -> RecognitionRun`: positive non-bool sample bound, isolated state. `run.outcome` starts as `None`.
- `run.feed(pcm: bytes, *, speech: bool = True) -> tuple[Transcript, ...]`: consume every sample including silence. The bool labels the whole packet, not a filter or EOF. Empty input yields `()`. Invalid PCM or speech raises `ValueError` without terminating the run. Exceeding the bound raises `OverflowError` and terminates with `OVERFLOW`.
- `run.finish() -> tuple[Transcript, ...]`: explicit EOF, flush once, consume **all** returned updates ending in the final (`FINISHED`). `run.abort() -> None` discards unfinished state without a final (`ABORTED`). Inference failure propagates and terminates with `FAILED`. After any terminal outcome, feed, finish and abort raise `RuntimeError`.
- `Transcript(text, revision, sample_end, final)` is immutable. Revisions are local to the run. `sample_end` is accepted sample position, not a word timestamp or wall-clock time. `final` concerns this recognizer only.
- `.capabilities` exposes `intermediate`, `requires_complete_segment` and `final_flush`. `capabilities.require(*, intermediate=IntermediateOutput.NONE, final_flush=True)` raises `ValueError` for invalid or unmet requirements. `NONE` does not require early text; other values must match exactly. Only `REVISABLE_PARTIALS` permits rewriting earlier text.

## GigaAM multilingual ONNX CTC

Import `Gigaam` from `lumivox_sttlab.gigaam`. `Gigaam(model, path, *, quantization=None, providers=DEFAULT_PROVIDERS)` takes an onnx-asr directory and provides only `recognize(pcm)`, not streaming runs. Supported model IDs: `gigaam-multilingual-ctc` and `gigaam-multilingual-large-ctc`. See [setup](setup.md) for the `gigaam` dependency, exactly-one CPU/GPU runtime selection, providers, and model artifact guidance.
