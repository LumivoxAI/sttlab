# Examples

[Overview](index.md) · [Русский](../ru/examples.md)

These snippets are library integrations, not built-in demos. `MODEL_PATH`, `WAV_PATH`, input chunk source, output handling and any action execution belong to the embedding application. Model files must be obtained and checked by the application; constructors do not fetch them.

## Recognize a finite WAV

After [installing GigaAM v4 and provisioning its dynamic ONNX graphs](installation.md), put a compatible WAV at `recording.wav`.

```python
from lumivox_sttlab import run_wav
from lumivox_sttlab.gigaam_v4 import GigaamV4

model = GigaamV4("data/model/gigaam/v4_rnnt", device="cpu", head="e2e")
recognizer = model.streaming(future_context_ms=320)
for transcript in run_wav(recognizer, "recording.wav", max_samples=16_000 * 60):
    print("Final:" if transcript.final else "Update:", transcript.text)
```

A WAV longer than an explicit bound raises rather than silently truncating:

```python
transcripts = run_wav(recognizer, WAV_PATH, max_samples=16_000 * 60)
```

## Complete-segment batch recognition

When the application already owns a complete PCM segment, call the batch API directly;
there is no reason to feed artificial chunks or set a framework run bound.

```python
from lumivox_sttlab.gigaam_v4 import GigaamV4

batch = GigaamV4(V4_DIR, device="cpu", head="e2e")
transcript = batch.recognize(pcm)  # mono 16 kHz PCM S16LE bytes
print(transcript.text, transcript.final, transcript.sample_end)
```

`recognize` validates PCM before inference and returns one final transcript, also for
empty input. Apply an application-specific maximum size before calling it.

## GigaAM v4 bounded streaming and full context

```python
from lumivox_sttlab.gigaam_v4 import GigaamV4

model = GigaamV4("data/model/gigaam/v4_rnnt", device="cpu", head="e2e")
streaming = model.streaming(future_context_ms=320)
run = streaming.new_run(max_samples=16_000 * 30)
try:
    for pcm in pcm_chunks:  # irregular, application-provided PCM chunks
        for update in run.feed(pcm):
            publish(update.text)  # cumulative snapshot, not a fragment to join
    for update in run.finish():
        publish(update.text)  # one final snapshot, even if text is unchanged
except BaseException:
    if run.outcome is None:
        run.abort()
    raise

full_context = model.recognize(complete_pcm)
```

Choose `head="raw"` or `head="e2e"` explicitly. Set `future_context_ms` to 160, 320,
or 640. Each run has independent encoder/decoder state. Updates retain exact vendor
delta whitespace and can contain incomplete words; do not strip fragments, join raw
and e2e output, or infer word boundaries. Full-context output is a separate control,
not a promised replacement or quality improvement. Provision the verified local
ONNX graphs and matching tokenizer as described in [installation](installation.md).

## Provision only the selected GigaAM v4 path

When the application needs only one operation, select the matching mode so the other graph set is not opened or required. Keep just the assets listed below in the model directory; retain the selected head's tokenizer in either case.

```python
from lumivox_sttlab.gigaam_v4 import GigaamV4

stream_model = GigaamV4(V4_DIR, device="cuda", head="e2e", mode="streaming")
print(stream_model.mode, stream_model.capabilities)
stream = stream_model.streaming(future_context_ms=320)
run = stream.new_run(max_samples=16_000 * 30)
for offset in range(0, len(complete_pcm), 640):
    for update in run.feed(complete_pcm[offset:offset + 640]):
        print(update.text)
final, = run.finish()
print(final.text)
```

In a separate batch-only deployment:

```python
from lumivox_sttlab.gigaam_v4 import GigaamV4

batch_model = GigaamV4(V4_DIR, device="cuda", head="e2e", mode="batch")
transcript = batch_model.recognize(complete_pcm)
```

Streaming-only requires `stream_frontend`, `stream_step`, `e2e_decoder`, `e2e_joint`, and `v4_rnnt_dynamic_e2e_tokenizer.model`; batch-only requires `encoder`, `advance`, and that tokenizer. Use `raw_decoder`/`raw_joint` and the raw tokenizer instead for `head="raw"`. `both` (the default) requires both sets. Calls to disabled operations raise `RuntimeError`; there is no lazy load or fallback. Do not construct `batch_model` in a streaming-only deployment or vice versa.

## Consume application-provided PCM

```python
from lumivox_sttlab.gigaam import Gigaam

# MODEL_DIR must be an externally provisioned onnx-asr GigaAM multilingual CTC model directory.
recognizer = Gigaam("gigaam-multilingual-ctc", MODEL_DIR, quantization="int8")
transcript = recognizer.recognize(complete_pcm)  # mono 16 kHz PCM S16LE bytes
publish(transcript)
```

The host supplies a complete mono 16 kHz PCM S16LE segment and handles `publish`. The multilingual CTC models do not use streaming runs.

## Turn detection

### Smart Turn acoustic score

Install `smart-turn,cpu`, provision the v3.2 CPU INT8 model named in
[installation](installation.md), then score an audio file using the repository recipe:

```sh
just smart-turn MODEL WAV
```

The command takes MODEL and WAV as its two arguments. It calls
`SmartTurn(MODEL, threads=1).score(pcm)` on the WAV's mono 16 kHz PCM S16LE.
Application code should retain the current turn including silence, score its latest
eight seconds, re-score after resumed speech, and ignore stale results. This is a
blocking raw score, not a thresholded decision.

### LiveKit Agents multilingual text turn detection

Only inside LiveKit Agents after [license acceptance and snapshot provisioning](../llm/lumivox-sttlab/references/setup.md#livekit-agents-only). Install `livekit-turn` and one runtime. The application supplies Agents, Silero and history. Inside the job use the available final, not partial text:

```python
import asyncio
from lumivox_sttlab.livekit_turn import Multilingual

async def probe(snapshot_dir, final):
    detector = await asyncio.to_thread(Multilingual, snapshot_dir)
    threshold = detector.threshold("ru")
    if threshold is None:
        raise ValueError("unsupported language")
    score = await asyncio.to_thread(detector.score, [("user", final)])
    return score, score >= threshold
```

Reuse the instance and serialize subsequent calls. Offline test job: `just livekit-turn "$STTLAB_LIVEKIT_DIR" "$FINAL"`. Only LiveKit commits turns.

## Apply an edge silence rule

```python
from lumivox_sttlab.turn import FiringMode, RuleState, SilenceRule, SilenceTracker

tracker = SilenceTracker(source="vad", max_samples=16_000 * 20)
rule = SilenceRule(
    source="vad",
    threshold_samples=16_000,  # one second
    action="consider_turn_complete",
    firing=FiringMode.EDGE,
)
state = RuleState()
try:
    for pcm, speech in labelled_audio:  # application supplies bytes and labels
        for observation in tracker.feed(pcm, speech=speech):
            result = rule.evaluate(observation, state)
            state = result.state
            for selection in result.actions:
                # Selection is data, not a dispatched action.
                handle_action(selection.action, selection.source, selection.sample_position)
    for observation in tracker.finish():
        result = rule.evaluate(observation, state)
        state = result.state
finally:
    if tracker.outcome is None:
        tracker.abort()
```

Use a separate state per rule/run. Silence labels are supplied by the caller; STTlab does not include VAD. An action selection appears only when the threshold is crossed, and its sample position is the exact threshold sample even when a chunk spans it.

## Compose streaming recognition and silence observations

```python
from lumivox_sttlab.composition import SilenceEndpointPipeline, ActionEvent
from lumivox_sttlab.gigaam_v4 import GigaamV4
from lumivox_sttlab.turn import SilenceRule

recognizer = GigaamV4(V4_DIR, device="cpu", head="e2e").streaming(future_context_ms=320)
pipeline = SilenceEndpointPipeline(
    recognizer,
    recognizer_source="gigaam-v4",
    silence_source="host-vad",
    rule=SilenceRule(source="host-vad", threshold_samples=16_000, action="endpoint"),
)
run = pipeline.new_run(max_samples=16_000 * 45)
try:
    for pcm, speech in labelled_audio:
        for event in run.feed(pcm, speech=speech):
            if isinstance(event, ActionEvent) and event.visibility.value == "external":
                dispatch(event.selection)  # caller-owned behavior
            else:
                consume_event(event)
    for event in run.finish():
        consume_event(event)
except BaseException:
    if run.outcome is None:
        run.abort()
    raise
```

The same audio goes to recognition and silence tracking; the caller's bool labels only drive silence logic. Events retain distinct source identities. All methods block; dispatch should be appropriate to the host's scheduling model.

## Conditional final batch replacement

This recipe needs a streaming recognizer, a complete-segment recognizer, and an application-owned scorer implementing `source` and `score(transcript, *, transcript_source, event_id, sample_end)`. The scorer below is illustrative integration structure; replace it with a real, calibrated application scorer—not a fixed/mock score in production.

```python
from lumivox_sttlab.composition import ActionEvent, ActionVisibility, RecognitionEvent, TextEndpointBatchPipeline
from lumivox_sttlab.gigaam_v4 import GigaamV4
from lumivox_sttlab.turn import ScoreComparison, ScoreProvenance, ScoreRule, TextScore

class ApplicationTextScorer:
    source = "text-policy"

    def score(self, transcript, *, transcript_source, event_id, sample_end) -> TextScore:
        value = application_model_score(transcript.text)  # caller's actual scorer
        return TextScore(
            source=self.source,
            event_id=event_id,
            sample_end=sample_end,
            value=value,
            provenance=ScoreProvenance(model="text-policy"),
            transcript_source=transcript_source,
            transcript_revision=transcript.revision,
            transcript_sample_end=transcript.sample_end,
        )

batch = GigaamV4(V4_DIR, device="cpu", head="e2e")
streaming = batch.streaming(future_context_ms=320)
scorer = ApplicationTextScorer()
pipeline = TextEndpointBatchPipeline(
    streaming,
    batch,
    scorer,
    streaming_source="gigaam-v4",
    batch_source="gigaam-v4-full",
    input_source="input",
    rule=ScoreRule(
        source=scorer.source,
        score_type=TextScore,
        threshold=0.8,  # illustrative only; not a validated endpoint threshold
        comparison=ScoreComparison.AT_LEAST,
        action="confirm_text",
    ),
)
run = pipeline.new_run(max_samples=16_000 * 45)
try:
    for pcm, speech in labelled_audio:
        for event in run.feed(pcm, speech=speech):
            if isinstance(event, ActionEvent) and event.visibility is ActionVisibility.EXTERNAL:
                dispatch(event.selection)
    for event in run.finish():
        if isinstance(event, RecognitionEvent) and event.selected_final:
            print(event.source, event.transcript.text, event.supersedes)
finally:
    if run.outcome is None:
        run.abort()
```

During `run.feed(pcm, speech=...)`, consume transcript/score events and dispatch only `ActionEvent` items whose visibility is external. A match requests the batch stage internally; it does not run it during feed. On `run.finish()`, the batch recognizer receives all retained audio and its selected final carries `supersedes` referencing the latest streaming transcript. With no matching request, the streaming final is selected and batch is skipped. The exact score-to-transcript provenance must match or the run fails. Retained audio is bounded by `max_samples` and discarded on finish/abort/failure.

There is no packaged CLI or demo command implied by these examples. They require application-provided audio, model artifacts and, where applicable, scorer/VAD/action handlers.