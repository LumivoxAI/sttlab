# API reference

[Overview](index.md) · [Русский](../ru/api.md)

STTlab APIs are synchronous and blocking. Audio is mono 16 kHz PCM S16LE (`bytes`); sample positions count samples from the start of one run, not bytes or wall-clock time.

## Recognition (`lumivox_sttlab.recognition`)

- `SAMPLE_RATE = 16_000`.
- `RunOutcome(str, Enum)`: `FINISHED`, `ABORTED`, `FAILED`, `OVERFLOW`; a live run reports `None`.
- `IntermediateOutput(str, Enum)`: `NONE`, `APPEND_ONLY`.
- Frozen `RecognitionCapabilities(intermediate, requires_complete_segment)`. `require(*, intermediate=IntermediateOutput.NONE) -> None` raises `ValueError` if an explicitly requested intermediate-output capability is unavailable. `NONE` requests no intermediate output.
- Frozen `Transcript(text, revision, sample_end, final)`: text snapshot; revision is run-local and sample_end is an absolute run sample position.
- `RecognitionRun` protocol: `.outcome`; `feed(pcm: bytes) -> tuple[Transcript, ...]`; `finish() -> tuple[Transcript, ...]`; `abort() -> None`. Feeds are ordered, contiguous complete 16-bit samples. `finish()` is required to flush and close input.
- `BatchRecognizer` protocol: `.recognize(pcm: bytes) -> Transcript`; consumes a complete PCM segment and returns one final transcript, including for empty input. Application size limits belong before inference.
- `StreamingRecognizer` protocol: `.capabilities`; `.new_run(*, max_samples: int) -> RecognitionRun`. Bound is a positive number of 16 kHz samples. Runs are isolated; calls to a run must be serialized.
- `feed_pcm(run, pcm: bytes, *, chunk_samples: int=1600) -> tuple[Transcript,...]` feeds a complete buffer in uniform chunks (last may be shorter); does not finish. Chunk size must be a positive integer.

Core recognition constructors accept optional keyword-only `logger: lumivox_core.logger.Logger | None = None`. The library does not configure global logging. It emits only safe model-initialization diagnostics; application policy, correlation and timing remain with the application.

### `lumivox_sttlab.gigaam_v4`

`GigaamV4(path: str | Path, *, device: str, head: Literal["raw", "e2e"], mode: Literal["streaming", "batch", "both"]="both", logger: lumivox_core.logger.Logger | None=None)` loads local dynamic ONNX graphs and tokenizer matching the selected head. Device and head are explicit. `mode="streaming"` loads only the streaming graph subset; `.streaming(future_context_ms=...)` works and `.recognize(...)` raises `RuntimeError`. `mode="batch"` loads encoder/advance and tokenizer only; `.recognize(pcm)` works and `.streaming(...)` raises `RuntimeError`. Default `both` loads both paths. Disabled operations have no lazy loading or fallback. `.mode` and `.capabilities` describe the configured instance.

### `lumivox_sttlab.smart_turn`

`SmartTurn(path: str | Path, *, threads: int=1, logger: lumivox_core.logger.Logger | None=None)`. Loads the local Smart Turn v3.2 CPU INT8 artifact with SHA-256 verification. `score(pcm: bytes) -> float` returns a raw score; PCM is mono 16 kHz S16LE and the latest eight seconds are scored using upstream preprocessing, with zero padding for short inputs. Calls block. It has no turn state or endpoint policy.

### `lumivox_sttlab.livekit_turn`

`Multilingual(snapshot_dir, *, logger: lumivox_core.logger.Logger | None=None)` is a synchronous CPU scorer for LiveKit Agents only. The optional logger follows the same safe, keyword-only injection contract. `score(messages: Sequence[tuple[str, str]]) -> float` accepts ordered (role, text) pairs; `threshold(language: str) -> float | None` reads the local threshold. The application supplies SDK adaptation and policy; use final text and serialize calls off the event loop.

## WAV source (`lumivox_sttlab.sources`)

`run_wav(recognizer, path: str | os.PathLike[str], *, chunk_samples: int=1600, max_samples: int | None=None) -> tuple[Transcript,...]`. Accepts uncompressed mono 16 kHz 16-bit PCM WAV. Reads all declared frames into memory before creating a run, then feeds chunks and finishes; memory use is O(file size). A positive max_samples rejects oversized input before reading PCM. No truncation or resampling occurs. Empty WAV is supported. Invalid WAV or bounds raise `ValueError`, oversized files raise `OverflowError`.

## PCM helpers (`lumivox_sttlab`)

`feed_pcm` is described above. It does not decode, resample, capture or segment general media.

