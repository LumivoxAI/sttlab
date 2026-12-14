# Experimental composition recipes

These are two explicit synchronous recipes, not a general graph engine or validated presets. Imports are from `lumivox_sttlab.composition`. Calls block the caller; serialize per run and keep them off async event loops. Both return ordered events and never invoke callbacks or execute selected application actions.

## Exact recipe constructors

Import `StreamingRecognizer` and `BatchRecognizer` from `lumivox_sttlab`, and `SilenceRule`, `ScoreRule` and `TextScore` from `lumivox_sttlab.turn`. For v4, use the streaming view for streaming inputs and the loaded model itself for batch. Do not feed a batch recognizer; the recipe calls `recognize` on retained PCM when selected.

```text
SilenceEndpointPipeline(
    recognizer: StreamingRecognizer, *, recognizer_source: str,
    silence_source: str, rule: SilenceRule,
)

TextEndpointBatchPipeline(
    streaming: StreamingRecognizer, batch: BatchRecognizer, scorer: TextScoreProducer, *,
    streaming_source: str, batch_source: str, input_source: str, rule: ScoreRule,
)
```

All names must be nonempty and distinct: silence recipe's recognizer and silence sources differ; text recipe's streaming, batch, input and `scorer.source` differ. Silence recipe requires a final-flushing streaming recognizer (`requires_complete_segment=False`), and a `SilenceRule` whose source equals `silence_source`. Text recipe requires a final-flushing streaming recognizer with intermediate text and `requires_complete_segment=False`; a final-flushing batch recognizer with no intermediate output and `requires_complete_segment=True`; a `ScoreRule` of `score_type=TextScore` whose source matches scorer source.

`TextScoreProducer` is a blocking protocol:

```python
@property
def source(self) -> str: ...

def score(
    self, transcript: Transcript, *, transcript_source: str,
    event_id: int, sample_end: int,
) -> TextScore: ...
```

The returned score must match the configured scorer source, supplied event ID and current sample end, plus exact transcript source/revision/sample end. Mismatch fails the run. `ScoreRule` actions are caller-facing external selections; any qualifying action requests the batch pass after EOF.

## Create and drive runs

Both pipeline objects offer `new_run(*, max_samples: int)`. The returned run has `feed(pcm: bytes, *, speech: bool = True) -> tuple[PipelineEvent, ...]`, `finish() -> tuple[PipelineEvent, ...]`, `abort() -> tuple[PipelineEvent, ...]`, `outcome`, `failure`, `max_samples`, and `sample_end`; text recipe additionally exposes `retained_samples`. Bound must be positive. Feed requires complete mono S16LE 16-kHz bytes, bool speech label and contiguous samples. Overflow raises `OverflowError`, terminates as OVERFLOW and releases/aborts stage state. Invalid bytes/label raises `ValueError`; calls after terminal state raise `RuntimeError`.

Example with exact recipe signature (local model/scorer files and a concrete `TextScoreProducer` implementation are application inputs):

```python
import os
from lumivox_sttlab.composition import SilenceEndpointPipeline
from lumivox_sttlab.gigaam_v4 import GigaamV4
from lumivox_sttlab.turn import SilenceRule

stream = GigaamV4(os.environ["STTLAB_V4_DIR"], device=os.environ["STTLAB_V4_DEVICE"],
                  head=os.environ["STTLAB_V4_HEAD"]).streaming(future_context_ms=320)
pipeline = SilenceEndpointPipeline(
    stream, recognizer_source="gigaam-v4",
    silence_source="labels",
    rule=SilenceRule(source="labels", threshold_samples=3_200,
                     action="endpoint"),
)
run = pipeline.new_run(max_samples=16_000 * 20)
for pcm, speech in ordered_chunks:
    for event in run.feed(pcm, speech=speech):
        consume(event)  # route EXTERNAL action events in the application
for event in run.finish():
    consume(event)
```

## Event fields and routing

`PipelineEvent = RecognitionEvent | ObservationEvent | ActionEvent`:

- `RecognitionEvent(source, transcript, selected_final=False, supersedes=None)`; `.sample_start` is always 0, `.sample_end` is `transcript.sample_end`, `.reference` is `TranscriptRef(source, revision, sample_end)`. `selected_final` identifies recipe-selected final transcript. `supersedes` points to the replaced streaming revision, which is not itself selected when batch runs.
- `ObservationEvent(observation)` wraps a `TurnObservation`.
- `ActionEvent(selection, visibility, transcript=None)` contains `ActionSelection(action, source, event_id, sample_position)`, `ActionVisibility.INTERNAL` or `EXTERNAL`, and optional `TranscriptRef` attribution.

Silence recipe emits recognition updates, silence observations, and each rule action as `EXTERNAL`; it does not stop or finish on endpoint action. At finish it returns lifecycle EOF observation followed by streaming final transcript events, with the final marked `selected_final=True`.

Only transcripts from `feed()` are scored. A phrase first emitted by `finish()` cannot request batch. Each feed transcript precedes its score and actions. The first qualifying rule action emits an `INTERNAL` `ActionEvent` named `TextEndpointBatchPipeline.INTERNAL_BATCH_ACTION` (`"activate_batch_after_finish"`) once, plus its `EXTERNAL` rule action on every selected firing. Internal action is coordination, not caller dispatch. On finish the EOF observation is returned first, followed by streaming final event(s). If no batch was requested, the last streaming final is selected. If requested, retained complete audio is fed to batch after EOF; batch final is `selected_final=True` and its `supersedes` points to latest streaming transcript reference. This explicitly communicates replacement; it does not mutate prior events.

## Lifecycle and failure

`finish()` explicitly closes input and flushes stages; `abort()` is distinct. Text recipe retains the full bounded audio for the conditional post-EOF batch pass, so choose `max_samples` with memory use in mind. Overflow or stage errors terminate the run; exceptions propagate. `failure` is `StageFailure(stage, shared_runtime, exception)` when a stage failure is recorded; `shared_runtime` is true only for `RuntimeFailure`. It does not imply retries or recovery. Abort/finish and feed are synchronous; there are no callback, cross-thread cancellation, optimistic publication or invalidation guarantees.
