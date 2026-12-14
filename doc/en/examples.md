# Examples

[Overview](index.md) · [Русский](../ru/examples.md)

These snippets are library integrations, not built-in demos. `MODEL_PATH`, `WAV_PATH`, input chunk source, output handling and any action execution belong to the embedding application. Model files must be obtained and checked by the application; constructors do not fetch them.

## Recognize a finite WAV

After [installing T-one and downloading its weights](installation.md), put a compatible WAV at `recording.wav` and run this example from the directory containing `data/`.

```python
from lumivox_sttlab import run_wav
from lumivox_sttlab.tone import Tone

MODEL_PATH = "data/tone/model.onnx"
WAV_PATH = "recording.wav"
recognizer = Tone(MODEL_PATH, providers=["CPUExecutionProvider"])
for transcript in run_wav(recognizer, WAV_PATH):  # WAV_PATH: mono 16 kHz PCM S16LE WAV
    if transcript.final:
        print("Final:", transcript.text)
    else:
        print("Completed phrases:", transcript.text)
```

A WAV longer than an explicit bound raises rather than silently truncating:

```python
transcripts = run_wav(recognizer, WAV_PATH, max_samples=16_000 * 60)
```

## Complete-segment batch recognition

When the application already owns a complete PCM segment, call the batch API directly;
there is no reason to feed artificial chunks or set a framework run bound.

```python
from lumivox_sttlab.gigaam import Gigaam

batch = Gigaam("gigaam-v3-e2e-rnnt", GIGAAM_V3_DIR, quantization="int8")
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
checkpoint and matching tokenizer as described in [installation](installation.md).

## Consume application-provided PCM

```python
from lumivox_sttlab import IntermediateOutput
from lumivox_sttlab.gigaam import Gigaam

# MODEL_DIR must be an externally provisioned onnx-asr GigaAM model directory.
recognizer = Gigaam("gigaam-v3-ctc", MODEL_DIR, quantization="int8")
recognizer.capabilities.require(intermediate=IntermediateOutput.NONE, final_flush=True)
run = recognizer.new_run(max_samples=16_000 * 30)
try:
    # pcm_chunks is supplied by the host (capture, transport, or file decoder).
    for pcm, speech in pcm_chunks:
        updates = run.feed(pcm, speech=speech)
        # Batch GigaAM returns no updates until finish.
        for update in updates:
            publish(update)
    for update in run.finish():
        publish(update)
except BaseException:
    if run.outcome is None:
        run.abort()
    raise
```

The host must provide mono 16 kHz signed 16-bit little-endian bytes and one bool label per complete feed. `speech=False` does not discard the audio. The code intentionally leaves capture and `publish` application-specific.

## Score a turn window

```python
from lumivox_sttlab.smart_turn import SmartTurn

scorer = SmartTurn(
    SMART_TURN_ONNX,  # external smart-turn-v3.1 compatible ONNX file
    source="endpoint-model",
    configuration="dialogue-v1",
)
# retained_pcm is application-owned bytes from run start sample zero to sample_end.
score = scorer.score(
    retained_pcm,
    sample_start=0,
    sample_end=sample_end,
    event_id=1,
)
print(score.value, score.sample_start, score.sample_end, score.provenance)
```

Only the latest eight seconds are scored. A shorter window is left-zero-padded. The raw score is not a calibrated probability or decision; caller chooses when to call the model, owns retained audio and chooses interpretation/threshold. Install `smart-turn` and a compatible ONNX Runtime extra. Calls block.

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
from lumivox_sttlab.tone import Tone
from lumivox_sttlab.turn import SilenceRule

recognizer = Tone(TONE_ONNX)  # externally provisioned compatible model
pipeline = SilenceEndpointPipeline(
    recognizer,
    recognizer_source="tone",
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
from lumivox_sttlab.gigaam import Gigaam
from lumivox_sttlab.tone import Tone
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

streaming = Tone(TONE_ONNX)  # external T-one artifact
batch = Gigaam("gigaam-v3-e2e-rnnt", GIGAAM_MODEL_DIR, quantization="int8")
scorer = ApplicationTextScorer()
pipeline = TextEndpointBatchPipeline(
    streaming,
    batch,
    scorer,
    streaming_source="tone",
    batch_source="gigaam",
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