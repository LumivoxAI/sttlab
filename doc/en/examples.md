# Examples

[Overview](index.md) · [Русский](../ru/examples.md)

These are library integrations, not built-in demos. Model paths, input PCM, output handling and any action execution belong to the embedding application. Constructors use local model paths and do not download weights.

## Recognize a finite WAV

After [installing GigaAM v4 and provisioning its dynamic ONNX graphs](installation.md), place a compatible WAV at `recording.wav`.

```python
from lumivox_sttlab import run_wav
from lumivox_sttlab.gigaam_v4 import GigaamV4

model = GigaamV4("data/model/gigaam/v4_rnnt", device="cpu", head="e2e", mode="streaming")
recognizer = model.streaming(future_context_ms=320)
for transcript in run_wav(recognizer, "recording.wav", max_samples=16_000 * 60):
    print("Final:" if transcript.final else "Update:", transcript.text)
```

A WAV longer than an explicit bound raises rather than truncating. `run_wav` reads the finite PCM file into memory.

## Complete-segment batch recognition

When the application already owns a complete PCM segment, call the batch API directly; there is no need to feed artificial chunks or set a framework run bound.

```python
from lumivox_sttlab.gigaam_v4 import GigaamV4

batch = GigaamV4(V4_DIR, device="cpu", head="e2e", mode="batch")
transcript = batch.recognize(pcm)  # mono 16 kHz PCM S16LE bytes
print(transcript.text, transcript.final, transcript.sample_end)
```

`recognize` validates PCM before inference and returns one final transcript, also for empty input. Apply an application-specific maximum size before calling.

## Bounded streaming

```python
from lumivox_sttlab.gigaam_v4 import GigaamV4

model = GigaamV4("data/model/gigaam/v4_rnnt", device="cpu", head="e2e", mode="streaming")
recognizer = model.streaming(future_context_ms=320)
run = recognizer.new_run(max_samples=16_000 * 30)
try:
    for pcm in pcm_chunks:  # ordered PCM chunks supplied by the application
        for update in run.feed(pcm):
            publish(update.text)  # cumulative snapshot, not a fragment to join
    for update in run.finish():
        publish(update.text)
except BaseException:
    if run.outcome is None:
        run.abort()
    raise
```

Choose `head="raw"` or `head="e2e"` explicitly and `future_context_ms` of 160, 320, or 640. Each run has independent encoder/decoder state. Updates can contain incomplete words; do not strip fragments, join raw and e2e output, or infer word boundaries. Full-context output is a separate control, not a promised replacement or quality improvement. Provision verified local graphs and the matching tokenizer as described in [installation](installation.md).

## Provision only the selected GigaAM v4 path

When the application needs only one operation, select the matching mode so the other graph set is not opened or required. Keep the selected head's tokenizer in either case.

```python
stream_model = GigaamV4(V4_DIR, device="cuda", head="e2e", mode="streaming")
stream = stream_model.streaming(future_context_ms=320)
run = stream.new_run(max_samples=16_000 * 30)
for offset in range(0, len(complete_pcm), 640):
    for update in run.feed(complete_pcm[offset:offset + 640]):
        print(update.text)
final, = run.finish()

batch_model = GigaamV4(V4_DIR, device="cuda", head="e2e", mode="batch")
transcript = batch_model.recognize(complete_pcm)
```

Streaming-only requires `stream_frontend`, `stream_step`, the selected decoder/joint and tokenizer; batch-only requires `encoder`, `advance` and tokenizer. For `head="raw"`, use the raw decoder/joint and tokenizer. `both` (default) requires both graph sets. Disabled operations raise `RuntimeError`; there is no lazy load or fallback.

## Turn scoring

### Smart Turn acoustic score

Install `smart-turn,cpu`, provision the v3.2 CPU INT8 model named in [installation](installation.md), and score application-provided PCM:

```python
from lumivox_sttlab.smart_turn import SmartTurn

scorer = SmartTurn(SMART_TURN_MODEL, threads=1)
score = scorer.score(current_turn_pcm)  # mono 16 kHz PCM S16LE bytes
```

The score is raw, not a thresholded decision. The application owns the current-turn buffer, scoring cadence, stale-result handling and endpoint policy.

### LiveKit Agents multilingual text scoring

Only inside LiveKit Agents after [license acceptance and snapshot provisioning](../llm/lumivox-sttlab/references/setup.md#livekit-agents-only). Install `livekit-turn` and one runtime. The application supplies Agents, Silero and conversation history. Use final—not partial—text:

```python
import asyncio
from lumivox_sttlab.livekit_turn import Multilingual

def score_final(snapshot_dir, final):
    detector = Multilingual(snapshot_dir)
    threshold = detector.threshold("ru")
    if threshold is None:
        raise ValueError("unsupported language")
    score = detector.score([("user", final)])
    return score, threshold

score, threshold = await asyncio.to_thread(score_final, SNAPSHOT_DIR, FINAL_TEXT)
should_end = score >= threshold  # application policy; only LiveKit commits turns
```

Reuse the instance and serialize subsequent calls. STTlab itself provides no CLI or demo command; examples require application-provided audio, model artifacts and output handling.
