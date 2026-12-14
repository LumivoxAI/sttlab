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

## Smart Turn v3.2 CPU

After [setup](setup.md), set `WAV` to a spoken mono 16 kHz PCM16 WAV of one turn. Run `uv run --offline python "$SKILL/scripts/smart_turn_wav.py" "$STTLAB_SMART_MODEL" "$WAV"`. Expect a raw completion probability, not a decision or event.

```python
import os
from lumivox_sttlab.smart_turn import SmartTurn

scorer = SmartTurn(os.environ["STTLAB_SMART_MODEL"], threads=1)
probability = scorer.score(pcm)
```

Pass ordered mono 16 kHz S16LE `bytes`. Non-bytes raise `TypeError`; empty or partial samples raise `ValueError`. Rate, channels and order cannot be inferred. Missing file: `FileNotFoundError`; wrong SHA, nonpositive/noninteger threads or unavailable CPU provider: `ValueError`; ORT initialization failure: `RuntimeError` with cause. Keep one instance, serialize blocking construction/scoring off the event loop; release references after calls complete to free the session. No close, timer, VAD, history or download.

Retain current-turn audio including real pauses. Only the latest 8 s enter Whisper preprocessing, left zero-padded if shorter. On continuation discard stale results and rescore updated audio, not just the suffix. Reset the caller buffer at the turn boundary. If needed, wrap the float in `AcousticScore` yourself, attributing only real samples.

## LiveKit Agents integration

Use one `livekit-plugins-silero==1.9.5` VAD for the session, not a second VAD loop. In an existing Agents job with Smart Turn (`smart-turn,cpu` plus Agents and Silero 1.9.5), keep the acoustic score separate: the text hook does not receive PCM. For example, with the console's `vad` and preloaded `scorer`:

```python
import asyncio
from livekit.agents import AgentSession, TurnHandlingOptions

session = AgentSession(vad=vad, turn_handling=TurnHandlingOptions(turn_detection="vad"))
probability = await asyncio.to_thread(scorer.score, pcm)
```

For text use `livekit-turn` with the local multilingual snapshot and the application’s LiveKit Agents SDK. Use only within Agents. Run the SDK test job with non-sensitive text:

```sh
uv run --offline python "$SKILL/scripts/livekit_turn_smoke.py" "$STTLAB_LIVEKIT_DIR" "$FINAL"
```

Expect `ru threshold=... score=...`. No plugin, worker, room or network inference. In an Agents job, load once, serialize calls off the event loop, and release the scorer when calls finish:

```python
import asyncio
from lumivox_sttlab.livekit_turn import Multilingual

async def predict(detector, chat_ctx, language):
    messages = [(m.role, m.text_content) for m in chat_ctx.messages() if m.text_content]
    threshold = detector.threshold(language)
    if threshold is None:
        raise ValueError("unsupported language")
    probability = await asyncio.to_thread(detector.score, messages)
    return probability, probability >= threshold
```

Construct with `detector = await asyncio.to_thread(Multilingual, snapshot_dir)` inside the job. Pass ordered user/assistant history ending in the current cumulative segment final, never a partial or future revision. The scorer keeps the last six nonempty dialogue messages before merging adjacent roles and the last 128 tokens. Language selects an asset threshold, not a model argument. Do not substitute 0.5. Empty history, missing or corrupt assets and runtime errors are failures, not scores. This is not an SDK turn detector object. The application owns SDK adaptation, buffering, scheduling, stale-result cancellation and environment policy; only LiveKit commits turns and schedules replies.
