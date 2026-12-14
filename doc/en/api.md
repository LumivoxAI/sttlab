# API reference

[Overview](index.md) · [Русский](../ru/api.md)

STTlab uses blocking Python APIs. The required audio representation is mono 16 kHz PCM S16LE (`bytes`); sample positions count samples from the start of one run, not bytes or wall-clock time. Imports below are from `lumivox_sttlab` unless a submodule is named.

## Recognition (`lumivox_sttlab.recognition`, selected exports at package root)

- `SAMPLE_RATE = 16_000`.
- `RunOutcome(str, Enum)`: `FINISHED`, `ABORTED`, `FAILED`, `OVERFLOW`. A live run reports `None`.
- `IntermediateOutput(str, Enum)`: `NONE`, `COMPLETED_PHRASES`, `REVISABLE_PARTIALS`, `APPEND_ONLY`.
- `RecognitionCapabilities(intermediate, requires_complete_segment, final_flush)` is frozen. `require(*, intermediate=IntermediateOutput.NONE, final_flush=True) -> None` raises `ValueError` if an explicitly requested intermediate kind differs or final flush is unavailable. `NONE` makes no intermediate-output requirement.
- Frozen `Transcript(text, revision, sample_end, final, phrase_start=None, phrase_end=None)`: a text snapshot; revision is local to the run, sample_end is an absolute run sample position, optional phrase offsets are seconds. `final=True` means EOF flush for this recognizer only.
- `RecognitionRun` protocol: `.outcome`; `feed(pcm: bytes, *, speech: bool=True) -> tuple[Transcript, ...]`; `finish() -> tuple[Transcript, ...]`; `abort() -> None`. Feeds are ordered, contiguous, complete 16-bit mono samples with one bool speech label for each whole feed. Labels do not remove samples from recognition.
- `BatchRecognizer` protocol: `.recognize(pcm: bytes) -> Transcript`; validates complete PCM and returns one final snapshot, including empty text for empty input. No synthetic run/chunk/bound is required; application caps belong before inference.
- `StreamingRecognizer` protocol: `.capabilities`; `new_run(*, max_samples: int) -> RecognitionRun`. Bound is positive 16 kHz samples. Runs are isolated; calls to a given run must be serialized.
- `feed_pcm(run, pcm: bytes, *, chunk_samples: int=1600) -> tuple[Transcript, ...]`: feeds the provided complete buffer in uniform-size chunks (last may be shorter), using `speech=True`; does not finish. `chunk_samples` must be a positive integer (bool is invalid).

Concrete backends are imported from their modules, not re-exported by package root:

### `lumivox_sttlab.tone`

`Tone(path: str | Path, *, providers: Sequence[str]=DEFAULT_PROVIDERS)`. `path` must be an existing compatible T-one ONNX artifact. `.capabilities` is completed phrases / streaming / final flush; `.provider` is selected ONNX provider. `new_run(*, max_samples: int) -> ToneRun`. `ToneRun` implements recognition run API. Cumulative completed-phrase transcripts can include `phrase_start`/`phrase_end`; no unfinished-phrase revisable partial guarantee.

### `lumivox_sttlab.gigaam`

`Gigaam(model: str, path: str | Path, *, quantization: str | None=None, providers: Sequence[str]=DEFAULT_PROVIDERS)`. `model` must be one of the listed v3/multilingual identifiers; `path` is an existing onnx-asr model directory. `.model` preserves model name; `.provider` is selected ONNX provider. Implements `BatchRecognizer`: `recognize(pcm)` validates PCM and returns one final transcript, including an empty transcript for empty PCM. It has no run lifecycle or automatic download.

### `lumivox_sttlab.gigaam_v4`

`GigaamV4(path: str | Path, *, device: str, head: Literal["raw", "e2e"])` loads a local pinned v4 checkpoint directory and tokenizer matching the selected head. `device` is explicit and `head` is mandatory. `recognize(pcm)` runs full-context batch inference. `streaming(*, future_context_ms: int=160)` returns a streaming recognizer sharing weights; supported contexts are 160, 320, and 640 ms. Each `new_run(*, max_samples)` owns independent frontend, encoder and decoder state. Its capability is `APPEND_ONLY`: cumulative snapshots formed from selected-head deltas; only nonempty deltas publish updates, and flush always emits one final snapshot. Deltas may end mid-word; no trimming, whitespace normalization, boundary inference or cross-head concatenation is performed. Streaming output is not equivalent to full-context output, and future context is not measured latency. Install `gigaam-v4`; no upstream `gigaam` runtime package is used.

### `lumivox_sttlab.smart_turn`

`SmartTurn(path: str | Path, *, source: str, model: str="smart-turn-v3.1", configuration: str | None=None, providers: Sequence[str]=DEFAULT_PROVIDERS)`. Requires existing ONNX file, nonempty source/model and optional nonempty configuration. `.source`, `.provenance`, `.provider` identify the producer/model/config/provider.

`score(pcm: bytes, *, sample_start: int, sample_end: int, event_id: int) -> AcousticScore`. Requires complete PCM samples, nonnegative range with `sample_end - sample_start == len(pcm)//2`, positive event ID. Scores latest eight seconds; shorter input is left zero-padded, excess left side is discarded. Returned `sample_start=max(input_start, input_end-128000)`; `sample_end` is input end. Score is a raw model output, not a calibrated probability or endpoint decision. Calls block.

The default order is CUDA, then CPU. Pass a nonempty sequence of names, not a string. Unavailable providers are skipped; initialization failures advance to the next candidate. No available candidate raises `ValueError`; if every attempt fails, `RuntimeError` chains the last error.

## Finite WAV source (`lumivox_sttlab.sources`; package root)

`run_wav(recognizer, path: str | os.PathLike[str], *, chunk_samples: int=1600, max_samples: int | None=None) -> tuple[Transcript, ...]`. Accepts only uncompressed mono 16 kHz, 16-bit PCM WAV. Reads all declared PCM frames into memory before creating the run, then feeds the in-memory buffer in chunks with speech=True and finishes; memory use is O(file size), even with a streaming recognizer. Empty WAV is supported. A positive `max_samples` rejects oversized input before creating a run; no truncation/splitting. Invalid chunk/bound values raise `ValueError`; incompatible or malformed WAV raises `ValueError`, oversized file raises `OverflowError`, truncated frame data raises `ValueError`. If feeding/finishing fails while a run is open, it is aborted and the original exception propagates.

## Turn observations and rules

Import from `lumivox_sttlab.turn`.

All observation dataclasses are frozen and keyword-only. `TurnObservation(*, source: str, event_id: int, sample_end: int)` requires a nonempty source, positive event ID and nonnegative sample position; `.identity` is `(source, event_id)`.

- `SilenceObservation(*, source, event_id, sample_end, sample_start, speech, silence_start)`: nonempty `[sample_start, sample_end)` interval; bool speech. Speech requires `silence_start=None`; non-speech requires a nonnegative silence start no later than sample_start.
- `ScoreProvenance(*, model: str, configuration: str | None=None)`: nonempty model and, if provided, nonempty configuration.
- `AcousticScore(*, source, event_id, sample_end, sample_start, value, provenance)`: nonnegative ordered range, finite numeric score (bool rejected), `ScoreProvenance` required.
- `TextScore(*, source, event_id, sample_end, value, provenance, transcript_source, transcript_revision, transcript_sample_end)`: finite numeric score, valid provenance/source/revision and transcript end no later than score end.
- `BooleanObservation(*, source, event_id, sample_end, value)`: bool value.
- `LifecycleSignal(str, Enum)`: `END_OF_INPUT`, `ABORTED`.
- `LifecycleObservation(*, source, event_id, sample_end, signal)`: signal must be `LifecycleSignal`.

`SilenceTracker(*, source: str, max_samples: int)` maintains a bounded run-local interval. `.outcome`; `feed(pcm: bytes, *, speech: bool=True) -> tuple[SilenceObservation,...]`; `finish() -> tuple[LifecycleObservation,...]`; `abort() -> tuple[LifecycleObservation,...]`. Each nonempty feed yields one observation; empty feed yields none and advances no positions. Any speech resets silence start; contiguous non-speech feeds preserve it. Bound overflow terminates then raises `OverflowError`; calls on terminal tracker raise `RuntimeError`.

Rules are frozen keyword-only configs. `FiringMode`: `EDGE`, `LEVEL`; `ScoreComparison`: `AT_LEAST`, `AT_MOST`. `RuleState(last_event_id: int|None=None, active: bool=False, next_sample: int|None=None)` is caller-maintained state. `ActionSelection(action, source, event_id, sample_position)` is a selection, never an executed side effect. `RuleEvaluation(state, actions=())` holds new state and tuple of selections.

- `SilenceRule(*, source, threshold_samples, action, firing=FiringMode.EDGE, repeat_samples=None)`. Threshold positive. Level mode requires positive repeat interval; edge mode forbids one. Matches source-matched `SilenceObservation`; speech resets active state. Edge fires once when threshold is crossed, attributed exactly to `silence_start + threshold_samples`, even if a large feed crosses it. Level fires at threshold and every repeat interval through observation end.
- `ScoreRule(*, source, score_type, threshold, comparison, action, firing=FiringMode.EDGE)`. `score_type` is exactly `AcousticScore` or `TextScore`, threshold finite, comparison enum. Fires on matching source/type and comparison condition.
- `BooleanRule(*, source, expected, action, firing=FiringMode.EDGE)`. Fires when a matching boolean observation equals expected.
- `LifecycleRule(*, source, signal, action, firing=FiringMode.EDGE)`. Fires for matching lifecycle signal/source.

Each `rule.evaluate(observation: TurnObservation, state: RuleState=RuleState()) -> RuleEvaluation` is pure. Unmatched observations preserve state; repeated identical event id is ignored; decreasing event id raises `ValueError`. Edge mode fires on inactive-to-active transition, level mode on every matching event. Feed each rule its own run-local state. Rules do not dispatch action strings.

## Composition (`lumivox_sttlab.composition`)

Experimental explicit recipes; events are frozen dataclasses unless noted. `RuntimeFailure(Exception)` is an optional marker for runtime-level exceptions. `StageFailure(stage: str, shared_runtime: bool, exception: Exception)` preserves failure metadata. `TranscriptRef(source, revision, sample_end)` identifies an exact transcript. `RecognitionEvent(source, transcript, selected_final=False, supersedes=None)` exposes `.reference`; selected final and replacement are recipe semantics. `ObservationEvent(observation)` wraps a turn observation. `ActionVisibility`: `INTERNAL`, `EXTERNAL`. `ActionEvent(selection, visibility, transcript=None)` wraps an action, optionally tied to a transcript. `PipelineEvent` is their union. `TextScoreProducer` protocol requires `.source` and `score(transcript, *, transcript_source, event_id, sample_end) -> TextScore`.

### Silence endpoint recipe

`SilenceEndpointPipeline(recognizer, *, recognizer_source: str, silence_source: str, rule: SilenceRule)`; `.new_run(*, max_samples: int) -> SilenceEndpointRun`.

Run `.feed(pcm: bytes, *, speech: bool=True) -> tuple[PipelineEvent,...]`, `.finish() -> tuple[PipelineEvent,...]`, `.abort() -> tuple[PipelineEvent,...]`; `.outcome`, `.failure`, `.sample_end`, `.max_samples`. Distinct recognizer/silence source names required; rule source must match silence source; recognizer must stream and flush. Feed event order: recognition events, then silence observation and its external action(s). Finish emits EOF lifecycle observation followed by final recognizer events; selected final is marked. Abort emits aborted lifecycle observation. Actions are not executed.

### Text endpoint + conditional batch recipe

`TextEndpointBatchPipeline(streaming, batch, scorer, *, streaming_source: str, batch_source: str, input_source: str, rule: ScoreRule)`; `.new_run(*, max_samples: int) -> TextEndpointBatchRun`. Streaming must support intermediate transcripts and flush; batch must be complete-segment, no-intermediate and flush capable. Streaming, batch, input and scorer sources must all be distinct; rule must be `TextScore` for scorer source.

Run additionally exposes `.retained_samples`; same feed/finish/abort/outcome/failure interface. Only transcripts from `feed()` are scored, each followed by its `TextScore` observation; a rule match emits one internal `activate_batch_after_finish` action on first request and external rule action(s), each attributed to transcript ref. Finish emits EOF lifecycle observation and streaming final. If batch requested, the recipe feeds all retained audio to batch at EOF, selects its final and sets `supersedes` to latest streaming transcript ref; otherwise selects streaming final. Exact source/revision/end score attribution is validated; invalid producer output fails the run. Abort emits aborted lifecycle observation and releases retained input. Composed stage failures propagate their original exception; `.failure` describes stage and whether it was marked `RuntimeFailure`. Overflow aborts active stages, releases retained input and raises; no truncation or hidden retry.