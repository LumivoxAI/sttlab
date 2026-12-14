# Recognition

## Shared contract and exact types

Import `Recognizer`, `RecognitionRun`, `Transcript`, `RunOutcome`, `IntermediateOutput`, `RecognitionCapabilities`, and `feed_pcm` from `lumivox_sttlab`.

```text
@dataclass(frozen=True)
class RecognitionCapabilities:
    intermediate: IntermediateOutput
    requires_complete_segment: bool
    final_flush: bool

capabilities.require(
    *, intermediate: IntermediateOutput = IntermediateOutput.NONE,
    final_flush: bool = True,
) -> None

@dataclass(frozen=True)
class Transcript:
    text: str
    revision: int
    sample_end: int
    final: bool
    phrase_start: float | None = None
    phrase_end: float | None = None
```

`require()` rejects invalid `intermediate`; `NONE` requests no early-text capability, while a non-`NONE` value must match exactly. It raises `ValueError` if the recognizer cannot meet the requested intermediate type or final flush. `final=True` means this recognizer flushed at EOF, not that another later recognizer cannot produce a different result. Revisions are local to a run. Intermediate snapshots may revise earlier text only when the declared capability is revisable partials. `phrase_start`/`phrase_end` are optional timing metadata.

A recognizer is a reusable loaded model; `new_run(*, max_samples: int) -> RecognitionRun` allocates isolated state for one bounded segment. A run exposes `outcome: RunOutcome | None`, `feed(pcm: bytes, *, speech: bool = True) -> tuple[Transcript, ...]`, `finish() -> tuple[Transcript, ...]`, and `abort() -> None`. Calls block and must be ordered/serialized per run. Keep them off an async event loop. Different runs may reuse a runtime, but native concurrent inference safety is not promised: serialize model calls unless independently established for the chosen runtime.

Each feed receives complete mono signed 16-bit little-endian bytes at 16 kHz. Sample positions start at zero and advance contiguously by supplied samples. A discontinuity requires abandoning the run and creating another; never conceal missing audio. `speech` must be a bool, is uniform for that feed, and is metadata only: recognizers process every sample regardless. `max_samples` must be a positive `int` (bool is invalid). Exceeding it raises `OverflowError` and terminates with `RunOutcome.OVERFLOW`. Invalid/non-complete PCM or non-bool speech raises `ValueError` without making the run terminal. Calling feed/finish/abort after terminal state raises `RuntimeError` (`run already finished or aborted`). `finish()` explicitly marks EOF and flushes final audio; `abort()` is distinct and discards the run. `outcome is None` means active; terminal values are `FINISHED`, `ABORTED`, `FAILED`, and `OVERFLOW`.

`feed_pcm(run, pcm: bytes, *, chunk_samples: int = 1600) -> tuple[Transcript, ...]` divides a complete raw PCM buffer into uniform chunks up to `chunk_samples`, labels them speech=True, feeds without finishing and returns concatenated updates. Chunk size is in samples, must be a positive non-bool integer. PCM must be bytes with an even byte length. Empty PCM makes no feed calls and returns `()`. This helper does not decode WAV; call `finish()` separately.

## T-one: `Tone`

Import `Tone` from `lumivox_sttlab.tone`. Construct `Tone(path, *, providers=("CUDAExecutionProvider", "CPUExecutionProvider"))` with a local ONNX model file. The constructor validates its model contract and selects the first requested available provider that initializes successfully; `instance.provider` reports it. `new_run(max_samples=...)` creates fresh resampler, acoustic and phrase-splitter state.

T-one consumes incrementally and emits completed Russian phrases, not unfinished within-phrase partials (`IntermediateOutput.COMPLETED_PHRASES`, `requires_complete_segment=False`, `final_flush=True`). It resamples input internally from 16 kHz to 8 kHz, and flushes remaining audio at finish. It does not require KenLM/pyctcdecode. Each new run is necessary for independent audio; never reuse a run after finish or abort.

## Batch versus streaming

Batch backends implement `BatchRecognizer.recognize(pcm: bytes) -> Transcript`, validate PCM before inference, and return a final transcript for empty or nonempty input. Do not manufacture a bounded run, feed chunks, or impose a generic run limit on a segment the caller already owns. Applications enforce their own cap before inference. Streaming backends implement `StreamingRecognizer.new_run(*, max_samples=...)`; retain the bounded run lifecycle, abort, overflow and feed/finish semantics below. `feed_pcm` applies only to streaming runs.

## GigaAM v3: `Gigaam`

`Gigaam(model, path, *, quantization=None, providers=...)` is a batch recognizer for v3 and multilingual onnx-asr models. Migrate callers from `GigaamRun` to `recognize(pcm)`; preserve CTC availability and the existing model IDs. `run_wav` bounds the WAV before reading/recognition, then returns one transcript for batch backends; streaming WAV sources continue to feed and finish runs.

## GigaAM v4: `GigaamV4`

Load `GigaamV4(path, *, device, head="raw"|"e2e")` from `lumivox_sttlab.gigaam_v4`; path is the original pinned local model directory containing the verified checkpoint and selected head tokenizer. `recognize(pcm)` is full-context batch control. `streaming(*, future_context_ms=160|320|640)` shares immutable loaded weights while each `new_run` owns frontend/encoder/decoder state. Its `APPEND_ONLY` capability means cumulative snapshots: concatenate only nonempty selected-head deltas internally, publish each changed snapshot, preserve whitespace and partial words verbatim, append flush delta verbatim, and always emit exactly one final snapshot even if unchanged. Do not join heads or infer word boundaries. Future context is not latency. v4 uses the local native Torch implementation; do not install/import upstream `gigaam`.

Import `Gigaam` from `lumivox_sttlab.gigaam`. Construct `Gigaam(model, path, *, quantization=None, providers=("CUDAExecutionProvider", "CPUExecutionProvider"))`; `path` is an existing onnx-asr-compatible model directory. Supported identifiers: `gigaam-v3-ctc`, `gigaam-v3-rnnt`, `gigaam-v3-e2e-ctc`, `gigaam-v3-e2e-rnnt`, `gigaam-multilingual-ctc`, `gigaam-multilingual-large-ctc`. No network access or automatic model download occurs. `provider` reports the selected ONNX provider.

GigaAM is batch-only: `IntermediateOutput.NONE`, `requires_complete_segment=True`, `final_flush=True`. Feeds retain bounded PCM; `finish()` runs inference on the complete segment and returns final transcript output. It does not provide incremental text. `speech` labels do not filter input.
