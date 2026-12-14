"""Finite audio sources for synchronous recognition runs."""

import os
import wave

from .recognition import (
    SAMPLE_RATE,
    Transcript,
    BatchRecognizer,
    StreamingRecognizer,
    feed_pcm,
    _validate_chunk_samples,
)


def run_wav(
    recognizer: BatchRecognizer | StreamingRecognizer,
    path: str | os.PathLike[str],
    *,
    chunk_samples: int = 1600,
    max_samples: int | None = None,
) -> tuple[Transcript, ...]:
    """Recognize one PCM WAV file as one bounded run and finish it at EOF.

    The file must contain uncompressed mono 16-kHz 16-bit PCM. It is read as a
    single finite segment and all chunks receive ``speech=True``. ``max_samples``
    optionally limits the complete file; a file over that limit is rejected
    before a run is created rather than truncated or split.
    """
    if max_samples is not None and (
        isinstance(max_samples, bool) or not isinstance(max_samples, int) or max_samples <= 0
    ):
        raise ValueError("max_samples must be a positive integer")
    _validate_chunk_samples(chunk_samples)

    try:
        with wave.open(os.fspath(path), "rb") as source:
            _validate_wav(source)
            sample_count = source.getnframes()
            if max_samples is not None and sample_count > max_samples:
                raise OverflowError("WAV audio bound exceeded")
            pcm = source.readframes(sample_count)
    except (EOFError, wave.Error) as error:
        raise ValueError(f"unsupported WAV file: {error}") from error

    if len(pcm) != sample_count * 2:
        raise ValueError("truncated WAV audio data")

    if isinstance(recognizer, BatchRecognizer):
        transcript = recognizer.recognize(pcm)
        if not isinstance(transcript, Transcript) or not transcript.final or transcript.sample_end != sample_count:
            raise ValueError("batch recognizer returned invalid end-of-input transcript")
        return (transcript,)

    run = recognizer.new_run(max_samples=max_samples if max_samples is not None else max(1, sample_count))
    try:
        updates = feed_pcm(run, pcm, chunk_samples=chunk_samples)
        return updates + run.finish()
    except BaseException:
        if run.outcome is None:
            run.abort()
        raise


def _validate_wav(source: wave.Wave_read) -> None:
    if source.getcomptype() != "NONE":
        raise ValueError("expected uncompressed PCM WAV")
    if source.getnchannels() != 1:
        raise ValueError("expected mono WAV")
    if source.getframerate() != SAMPLE_RATE:
        raise ValueError(f"expected {SAMPLE_RATE}-Hz WAV")
    if source.getsampwidth() != 2:
        raise ValueError("expected 16-bit PCM WAV")
