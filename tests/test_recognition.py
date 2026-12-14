"""Contract and pinned-artifact checks for the first recognition backends."""

import wave
from types import SimpleNamespace
from typing import cast
from pathlib import Path

import pytest
import onnxruntime as ort

from lumivox_sttlab.gigaam import Gigaam
from lumivox_sttlab.gigaam_v4 import GigaamV4
from lumivox_sttlab._providers import DEFAULT_PROVIDERS, load_with_providers
from lumivox_sttlab.recognition import (
    RunOutcome,
    Transcript,
    BatchRecognizer,
    IntermediateOutput,
    StreamingRecognizer,
    RecognitionCapabilities,
    _RunBase,
    feed_pcm,
)

DATA = Path(__file__).resolve().parents[1] / "data"


def test_recognizer_capabilities_reject_incompatible_requirements() -> None:
    stream: StreamingRecognizer = object.__new__(GigaamV4).streaming(future_context_ms=320)
    batch: BatchRecognizer = object.__new__(Gigaam)
    assert not stream.capabilities.requires_complete_segment
    assert batch.capabilities.intermediate is IntermediateOutput.NONE
    assert batch.capabilities.requires_complete_segment
    for backend in (stream, batch):
        backend.capabilities.require()
        assert backend.capabilities.final_flush
    stream.capabilities.require(intermediate=IntermediateOutput.APPEND_ONLY)
    with pytest.raises(ValueError, match="append_only"):
        batch.capabilities.require(intermediate=IntermediateOutput.APPEND_ONLY)
    with pytest.raises(ValueError, match="revisable_partials"):
        stream.capabilities.require(intermediate=IntermediateOutput.REVISABLE_PARTIALS)
    with pytest.raises(ValueError, match="flush"):
        RecognitionCapabilities(IntermediateOutput.NONE, True, False).require()


def test_revisable_partial_recognizer_contract_on_uneven_chunks_and_eof() -> None:
    class PartialRun(_RunBase):
        def feed(self, pcm: bytes, *, speech: bool = True) -> tuple[Transcript, ...]:
            self._accept(pcm, speech)
            return (self._output("draft" if self.sample_end < 3 else "corrected", final=False),)

        def finish(self) -> tuple[Transcript, ...]:
            self._finish()
            result = (self._output("corrected final", final=True),)
            self._complete()
            return result

    class PartialRecognizer:
        capabilities = RecognitionCapabilities(IntermediateOutput.REVISABLE_PARTIALS, False, True)

        def new_run(self, *, max_samples: int) -> PartialRun:
            return PartialRun(max_samples)

    backend: StreamingRecognizer = PartialRecognizer()
    backend.capabilities.require(intermediate=IntermediateOutput.REVISABLE_PARTIALS)
    with pytest.raises(ValueError, match="append_only"):
        backend.capabilities.require(intermediate=IntermediateOutput.APPEND_ONLY)
    a, b = (backend.new_run(max_samples=3) for _ in range(2))
    first = a.feed(b"\0\0")
    assert b.feed(b"\0\0\0\0\0\0")[0].sample_end == 3
    second = a.feed(b"\0\0\0\0")
    tail = a.finish()
    assert [(e.text, e.revision, e.sample_end, e.final) for e in first + second + tail] == [
        ("draft", 1, 1, False),
        ("corrected", 2, 3, False),
        ("corrected final", 3, 3, True),
    ]
    assert b.finish()[0].revision == 2
    assert a.outcome is b.outcome is RunOutcome.FINISHED
    aborted = backend.new_run(max_samples=1)
    aborted.abort()
    assert aborted.outcome is RunOutcome.ABORTED
    with pytest.raises(RuntimeError):
        aborted.finish()


def test_provider_preference_and_initialization_fallback() -> None:
    attempts: list[str] = []

    def load(name: str) -> str:
        attempts.append(name)
        if name == "CUDAExecutionProvider":
            raise RuntimeError("CUDA libraries missing")
        return name

    cpu = "CPUExecutionProvider"
    cuda = "CUDAExecutionProvider"
    assert load_with_providers(DEFAULT_PROVIDERS, [cpu], load) == (cpu, cpu)
    assert attempts == [cpu]
    attempts.clear()
    assert load_with_providers([cuda, cpu], [cpu, cuda], load) == (cpu, cpu)
    assert attempts == [cuda, cpu]
    attempts.clear()
    assert load_with_providers([cpu, cuda], [cpu, cuda], load) == (cpu, cpu)
    assert attempts == [cpu]
    with pytest.raises(RuntimeError, match="could not initialize") as error:
        load_with_providers([cuda], [cuda, cpu], load)
    assert isinstance(error.value.__cause__, RuntimeError)
    with pytest.raises(ValueError, match="no requested ONNX provider"):
        load_with_providers([cuda], [cpu], load)
    with pytest.raises(ValueError, match="non-empty"):
        load_with_providers([], [cpu], load)


def test_gigaam_retries_when_acoustic_session_falls_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import onnx_asr

    attempts: list[str] = []

    def load_model(*args: object, providers: list[str], **kwargs: object) -> SimpleNamespace:
        attempts.extend(providers)
        session = SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])
        return SimpleNamespace(asr=SimpleNamespace(_model=session))

    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])
    monkeypatch.setattr(onnx_asr, "load_model", load_model)
    runtime = Gigaam("gigaam-multilingual-ctc", tmp_path)
    assert attempts == ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert runtime.provider == "CPUExecutionProvider"


class _FakeAsr:
    def recognize(self, audio: object, *, sample_rate: int) -> str:
        assert sample_rate == 16_000
        return "sample"


def test_batch_recognize_returns_final_snapshot_and_validates_pcm() -> None:
    runtime = object.__new__(Gigaam)
    runtime._asr = _FakeAsr()  # type: ignore[assignment]
    result = runtime.recognize(b"\x00\x01\x00\x01")
    assert (result.text, result.revision, result.sample_end, result.final) == ("sample", 1, 2, True)
    assert runtime.recognize(b"").text == ""
    with pytest.raises(ValueError):
        runtime.recognize(b"\0")


def test_batch_failure_preserves_original_exception() -> None:
    class BrokenAsr:
        def recognize(self, audio: object, *, sample_rate: int) -> str:
            raise LookupError("inference failed")

    runtime = object.__new__(Gigaam)
    runtime._asr = BrokenAsr()  # type: ignore[assignment]
    with pytest.raises(LookupError, match="inference failed"):
        runtime.recognize(b"\0\0")


def test_feed_pcm_chunks_without_vad_and_leaves_finalization_to_caller() -> None:
    class Run:
        def __init__(self) -> None:
            self.chunks: list[tuple[bytes, bool]] = []
            self.outcome: RunOutcome | None = None

        def feed(self, pcm: bytes, *, speech: bool = True) -> tuple[Transcript, ...]:
            self.chunks.append((pcm, speech))
            return (
                Transcript(str(len(self.chunks)), len(self.chunks), sum(len(c) // 2 for c, _ in self.chunks), False),
            )

        def finish(self) -> tuple[Transcript, ...]:
            return (Transcript("final", len(self.chunks) + 1, sum(len(c) // 2 for c, _ in self.chunks), True),)

        def abort(self) -> None:
            pass

    run = Run()
    assert feed_pcm(run, b"") == ()
    pcm = b"\0\0\1\0\2\0\3\0\4\0"
    updates = feed_pcm(run, pcm, chunk_samples=2)
    assert run.chunks == [(pcm[:4], True), (pcm[4:8], True), (pcm[8:], True)]
    assert [update.sample_end for update in updates] == [2, 4, 5]
    assert run.finish()[0].final
    for invalid in (b"\0", bytearray(b"\0\0")):
        with pytest.raises(ValueError):
            feed_pcm(run, invalid)  # type: ignore[arg-type]
    for size in (0, -1, True):
        with pytest.raises(ValueError):
            feed_pcm(run, pcm, chunk_samples=size)
    assert len(run.chunks) == 3


def _pcm(path: Path) -> bytes:
    with wave.open(str(path)) as source:
        assert source.getnchannels() == 1 and source.getframerate() == 16000
        return cast(bytes, source.readframes(source.getnframes()))


@pytest.mark.model
def test_gigaam_multilingual_batch() -> None:
    directory = DATA / "gigaam/multilingual"
    recording = DATA / "gigaam/jfk.wav"
    if not recording.exists() or not (directory / "multilingual_ctc.int8.onnx").exists():
        pytest.skip("pinned multilingual model or recording missing under data/gigaam")
    multi = Gigaam("gigaam-multilingual-ctc", directory, quantization="int8")
    assert "ask not what your country can do for you" in multi.recognize(_pcm(recording)).text
