"""Checks for recognition capabilities and PCM chunking."""

import pytest

from lumivox_sttlab import RunOutcome, Transcript, IntermediateOutput, feed_pcm
from lumivox_sttlab.gigaam_v4 import GigaamV4, GigaamV4Streaming


def test_recognizer_capabilities_reject_incompatible_requirements() -> None:
    stream = GigaamV4Streaming.capabilities
    batch = GigaamV4.capabilities
    assert not stream.requires_complete_segment
    assert batch.requires_complete_segment
    batch.require()
    stream.require(intermediate=IntermediateOutput.APPEND_ONLY)
    with pytest.raises(ValueError, match="append_only"):
        batch.require(intermediate=IntermediateOutput.APPEND_ONLY)


def test_feed_pcm_chunks_without_vad_and_leaves_finalization_to_caller() -> None:
    class Run:
        def __init__(self) -> None:
            self.chunks: list[bytes] = []
            self.outcome: RunOutcome | None = None

        def feed(self, pcm: bytes) -> tuple[Transcript, ...]:
            self.chunks.append(pcm)
            return (Transcript(str(len(self.chunks)), len(self.chunks), sum(map(len, self.chunks)) // 2, False),)

        def finish(self) -> tuple[Transcript, ...]:
            return (Transcript("final", len(self.chunks) + 1, sum(map(len, self.chunks)) // 2, True),)

        def abort(self) -> None:
            pass

    run = Run()
    assert feed_pcm(run, b"") == ()
    pcm = b"\0\0\1\0\2\0\3\0\4\0"
    updates = feed_pcm(run, pcm, chunk_samples=2)
    assert run.chunks == [pcm[:4], pcm[4:8], pcm[8:]]
    assert [update.sample_end for update in updates] == [2, 4, 5]
    assert run.finish()[0].final
    for invalid in (b"\0", bytearray(b"\0\0")):
        with pytest.raises(ValueError):
            feed_pcm(run, invalid)  # type: ignore[arg-type]
    for size in (0, -1, True):
        with pytest.raises(ValueError):
            feed_pcm(run, pcm, chunk_samples=size)
    assert len(run.chunks) == 3
