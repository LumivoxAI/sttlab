"""Checks for finite file source lifecycle and validation."""

import wave
from pathlib import Path

import pytest

from lumivox_sttlab import RunOutcome, Transcript, run_wav
from lumivox_sttlab.recognition import IntermediateOutput, RecognitionCapabilities


class _Run:
    def __init__(self, max_samples: int, *, fail_feed: bool = False) -> None:
        self.max_samples = max_samples
        self.fail_feed = fail_feed
        self.sample_end = 0
        self.chunks: list[tuple[bytes, bool]] = []
        self.outcome: RunOutcome | None = None

    def feed(self, pcm: bytes, *, speech: bool = True) -> tuple[Transcript, ...]:
        if self.fail_feed:
            raise LookupError("source consumer failed")
        self.chunks.append((pcm, speech))
        self.sample_end += len(pcm) // 2
        return (Transcript(f"update-{len(self.chunks)}", len(self.chunks), self.sample_end, False),)

    def finish(self) -> tuple[Transcript, ...]:
        self.outcome = RunOutcome.FINISHED
        return (Transcript("final", len(self.chunks) + 1, self.sample_end, True),)

    def abort(self) -> None:
        self.outcome = RunOutcome.ABORTED


class _Recognizer:
    capabilities = RecognitionCapabilities(IntermediateOutput.REVISABLE_PARTIALS, False, True)

    def __init__(self, *, fail_feed: bool = False) -> None:
        self.fail_feed = fail_feed
        self.runs: list[_Run] = []

    def new_run(self, *, max_samples: int) -> _Run:
        run = _Run(max_samples, fail_feed=self.fail_feed)
        self.runs.append(run)
        return run


class _BatchRecognizer:
    capabilities = RecognitionCapabilities(IntermediateOutput.NONE, True, True)

    def __init__(self) -> None:
        self.segments: list[bytes] = []

    def recognize(self, pcm: bytes) -> Transcript:
        self.segments.append(pcm)
        return Transcript("batch", 1, len(pcm) // 2, True)


def _write_wav(
    path: Path,
    pcm: bytes,
    *,
    channels: int = 1,
    sample_rate: int = 16_000,
    sample_width: int = 2,
) -> None:
    with wave.open(str(path), "wb") as target:
        target.setnchannels(channels)
        target.setframerate(sample_rate)
        target.setsampwidth(sample_width)
        target.writeframes(pcm)


def test_run_wav_feeds_one_bounded_run_and_finishes_at_eof(tmp_path: Path) -> None:
    path = tmp_path / "input.wav"
    pcm = b"\0\0\1\0\2\0\3\0\4\0"
    _write_wav(path, pcm)
    recognizer = _Recognizer()

    events = run_wav(recognizer, path, chunk_samples=2)

    run = recognizer.runs[0]
    assert run.max_samples == 5
    assert run.chunks == [(pcm[:4], True), (pcm[4:8], True), (pcm[8:], True)]
    assert [event.sample_end for event in events] == [2, 4, 5, 5]
    assert events[-1].final
    assert run.outcome is RunOutcome.FINISHED

    differently_chunked = _Recognizer()
    other_events = run_wav(differently_chunked, path, chunk_samples=3)
    assert b"".join(chunk for chunk, _ in differently_chunked.runs[0].chunks) == pcm
    assert (other_events[-1].text, other_events[-1].sample_end, other_events[-1].final) == (
        events[-1].text,
        events[-1].sample_end,
        events[-1].final,
    )


def test_run_wav_uses_complete_segment_batch_api(tmp_path: Path) -> None:
    path = tmp_path / "input.wav"
    pcm = b"\0\0\1\0\2\0"
    _write_wav(path, pcm)
    recognizer = _BatchRecognizer()

    assert run_wav(recognizer, path) == (Transcript("batch", 1, 3, True),)
    assert recognizer.segments == [pcm]


def test_run_wav_supports_empty_file(tmp_path: Path) -> None:
    path = tmp_path / "empty.wav"
    _write_wav(path, b"")
    recognizer = _Recognizer()

    assert run_wav(recognizer, path) == (Transcript("final", 1, 0, True),)
    assert recognizer.runs[0].max_samples == 1
    assert recognizer.runs[0].chunks == []


def test_run_wav_rejects_bound_without_creating_or_truncating_run(tmp_path: Path) -> None:
    path = tmp_path / "input.wav"
    _write_wav(path, b"\0\0\1\0")
    recognizer = _Recognizer()

    with pytest.raises(OverflowError, match="bound"):
        run_wav(recognizer, path, max_samples=1)
    assert recognizer.runs == []

    run_wav(recognizer, path, max_samples=3)
    assert recognizer.runs[0].max_samples == 3
    assert recognizer.runs[0].sample_end == 2


@pytest.mark.parametrize(
    ("channels", "sample_rate", "sample_width", "message"),
    [(2, 16_000, 2, "mono"), (1, 8_000, 2, "16000-Hz"), (1, 16_000, 1, "16-bit")],
)
def test_run_wav_rejects_incompatible_format(
    tmp_path: Path, channels: int, sample_rate: int, sample_width: int, message: str
) -> None:
    path = tmp_path / "wrong.wav"
    _write_wav(
        path,
        b"\0" * channels * sample_width,
        channels=channels,
        sample_rate=sample_rate,
        sample_width=sample_width,
    )

    with pytest.raises(ValueError, match=message):
        run_wav(_Recognizer(), path)


def test_run_wav_rejects_non_wav_and_truncated_data(tmp_path: Path) -> None:
    invalid = tmp_path / "invalid.wav"
    invalid.write_bytes(b"not a wave file")
    with pytest.raises(ValueError, match="unsupported WAV"):
        run_wav(_Recognizer(), invalid)

    truncated = tmp_path / "truncated.wav"
    _write_wav(truncated, b"\0\0\1\0")
    truncated.write_bytes(truncated.read_bytes()[:-2])
    with pytest.raises(ValueError, match="truncated"):
        run_wav(_Recognizer(), truncated)


def test_run_wav_aborts_an_active_run_when_consumption_fails(tmp_path: Path) -> None:
    path = tmp_path / "input.wav"
    _write_wav(path, b"\0\0")
    recognizer = _Recognizer(fail_feed=True)

    with pytest.raises(LookupError, match="consumer failed"):
        run_wav(recognizer, path)
    assert recognizer.runs[0].outcome is RunOutcome.ABORTED


@pytest.mark.parametrize(("argument", "value"), [("chunk_samples", 0), ("chunk_samples", True), ("max_samples", 0)])
def test_run_wav_rejects_invalid_limits_before_creating_run(tmp_path: Path, argument: str, value: int) -> None:
    path = tmp_path / "input.wav"
    _write_wav(path, b"\0\0")
    recognizer = _Recognizer()

    with pytest.raises(ValueError, match=argument):
        run_wav(recognizer, path, **{argument: value})
    assert recognizer.runs == []
