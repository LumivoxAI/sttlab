# Turn signals and rules

All positions are absolute sample offsets at 16 kHz, not wall-clock times. These experimental types are building blocks, not a stable trigger DSL; thresholds have no representative quality validation.

## Observation fields

All observations are frozen keyword-only dataclasses. Base `TurnObservation(*, source: str, event_id: int, sample_end: int)` requires a nonempty source, positive event ID, and nonnegative sample position. Event IDs increase within source/run; `.identity` is `(source, event_id)`. `.sample_position` is not a dataclass field/property: use `sample_end` as the observation position.

- `SilenceObservation(*, source, event_id, sample_end, sample_start, speech, silence_start)`. Requires a nonempty interval (`sample_start < sample_end`). For speech, `silence_start` must be `None`. For non-speech, it is required and cannot exceed `sample_start`; it marks beginning of uninterrupted silence and may precede this interval.
- `ScoreProvenance(*, model, configuration=None)`: nonempty model identifier and optional nonempty configuration revision.
- `AcousticScore(*, source, event_id, sample_end, sample_start, value, provenance)`: finite numeric score and bounded audio range (`sample_start <= sample_end`); provenance is `ScoreProvenance`.
- `TextScore(*, source, event_id, sample_end, value, provenance, transcript_source, transcript_revision, transcript_sample_end)`: finite score, nonempty transcript source, positive revision, and transcript end no later than score end.
- `BooleanObservation(*, source, event_id, sample_end, value)` where value is bool (not probability).
- `LifecycleObservation(*, source, event_id, sample_end, signal)` where signal is `LifecycleSignal.END_OF_INPUT` or `.ABORTED`.

Scores from different models are not automatically calibrated or comparable.

## Silence tracker

Exact API: `SilenceTracker(*, source: str, max_samples: int)`. `max_samples` is a positive non-bool integer. It exposes `source`, `max_samples`, `sample_end`, and `outcome: RunOutcome | None`.

`feed(pcm: bytes, *, speech: bool = True) -> tuple[SilenceObservation, ...]` accepts complete PCM S16LE samples (even byte length), advances only by sample count and returns one observation for each nonempty feed. Empty PCM returns `()`. `speech=True` resets silence; `False` extends or starts a contiguous silence interval. It consumes labels only, not VAD. Overflow raises `OverflowError`, terminates as `OVERFLOW`, and clears tracked silence. Invalid PCM/speech raises `ValueError`. `finish() -> tuple[LifecycleObservation, ...]` emits an EOF lifecycle observation; `abort()` emits an aborted one. Calls after terminal state raise `RuntimeError`. Use a fresh tracker per run.

## Pure rule API

`RuleState(last_event_id: int | None = None, active: bool = False, next_sample: int | None = None)` is immutable caller-owned state, retained separately per rule/run. `RuleEvaluation(state: RuleState, actions: tuple[ActionSelection, ...] = ())` returns updated state and selections. `ActionSelection(action, source, event_id, sample_position)` identifies the opaque action and evidence position. Every rule has `evaluate(observation: TurnObservation, state: RuleState = RuleState()) -> RuleEvaluation`; it has no side effects. Wrong observation type/source leaves state unchanged. Duplicate event ID leaves state unchanged/no action; decreasing IDs raise `ValueError`.

Fields/defaults for keyword-only frozen rules:

- `SilenceRule(*, source, threshold_samples, action, firing=FiringMode.EDGE, repeat_samples=None)`. Threshold positive. `LEVEL` requires positive `repeat_samples`; EDGE forbids it. EDGE fires once when threshold is crossed, with selection position equal to exact crossing sample, then resets on speech. LEVEL selects at each threshold/repeat sample (may select multiple crossings for a large interval).
- `ScoreRule(*, source, score_type, threshold, comparison, action, firing=FiringMode.EDGE)`. `score_type` must be `AcousticScore` or `TextScore`; threshold finite; comparison `ScoreComparison.AT_LEAST` or `AT_MOST`. EDGE fires on inactive→active; LEVEL on every qualifying new event.
- `BooleanRule(*, source, expected, action, firing=FiringMode.EDGE)`. `expected` bool; same EDGE/LEVEL activation semantics.
- `LifecycleRule(*, source, signal, action, firing=FiringMode.EDGE)`. `signal` is a `LifecycleSignal`; state is explicit and caller-owned.

```python
from lumivox_sttlab.turn import FiringMode, RuleState, SilenceRule, SilenceTracker

tracker = SilenceTracker(source="vad-labels", max_samples=16_000 * 20)

rule = SilenceRule(source="vad-labels", threshold_samples=3_200,
                   action="consider_endpoint", firing=FiringMode.EDGE)
state = RuleState()
for observation in tracker.feed(pcm, speech=False):
    result = rule.evaluate(observation, state)
    state = result.state
    for action in result.actions:
        print(action.action, action.sample_position)
```

## Smart-turn

`SmartTurn` from `lumivox_sttlab.smart_turn` is a blocking smart-turn v3.1 ONNX scorer, not an endpoint detector. Construct `SmartTurn(path, *, source, model="smart-turn-v3.1", configuration=None, providers=("CUDAExecutionProvider", "CPUExecutionProvider"))` with local ONNX file. It requires `smart-turn` and one ONNX Runtime extra. `score(pcm: bytes, *, sample_start: int, sample_end: int, event_id: int) -> AcousticScore` requires PCM length to match the supplied contiguous sample range. It scores the latest 8 seconds; longer audio is left-truncated, shorter audio left-zero-padded, while output range attributes only real audio. Caller owns audio retention, invocation timing, VAD/silence gating and threshold policy. Serialize calls unless selected runtime has separately been shown safe for concurrent inference.
