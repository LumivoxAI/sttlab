"""Local GigaAM v4 RNN-T: one head, shared weights, independent stream caches."""

from __future__ import annotations

from typing import Literal
from pathlib import Path
from dataclasses import dataclass

from .recognition import RunOutcome, Transcript, IntermediateOutput, RecognitionCapabilities, _RunBase, _validate_pcm


class GigaamV4:
    """Full-context recognizer. Serialize calls including those through streaming views."""

    capabilities = RecognitionCapabilities(
        intermediate=IntermediateOutput.NONE, requires_complete_segment=True, final_flush=True
    )

    def __init__(self, path: str | Path, *, device: str, head: Literal["raw", "e2e"]) -> None:
        if head not in ("raw", "e2e"):
            raise ValueError("head must be raw or e2e")
        from ._v4_runtime import Runtime

        self._runtime = Runtime(Path(path), device, head)

    def recognize(self, pcm: bytes) -> Transcript:
        """Decode one complete segment without streaming attention masks."""
        _validate_pcm(pcm)
        return Transcript(self._runtime.full(pcm), revision=1, sample_end=len(pcm) // 2, final=True)

    def streaming(self, *, future_context_ms: int) -> GigaamV4Streaming:
        """Select a trained streaming context without changing other streams."""
        return GigaamV4Streaming(self, future_context_ms)


@dataclass(frozen=True)
class GigaamV4Streaming:
    """Streaming view of an already loaded head. Updates may end mid-word."""

    _model: GigaamV4
    future_context_ms: int
    capabilities = RecognitionCapabilities(
        intermediate=IntermediateOutput.APPEND_ONLY, requires_complete_segment=False, final_flush=True
    )

    def __post_init__(self) -> None:
        if not isinstance(self.future_context_ms, int) or self.future_context_ms not in (160, 320, 640):
            raise ValueError("future_context_ms must be 160, 320 or 640")

    def new_run(self, *, max_samples: int) -> GigaamV4Run:
        return GigaamV4Run(self, max_samples)


class GigaamV4Run(_RunBase):
    """One bounded utterance. Publish only changed snapshots until the mandatory final."""

    def __init__(self, view: GigaamV4Streaming, max_samples: int) -> None:
        super().__init__(max_samples)
        self._stream = view._model._runtime.stream(view.future_context_ms)

    def _terminate(self, outcome: RunOutcome) -> None:
        super()._terminate(outcome)
        del self._stream

    def feed(self, pcm: bytes, *, speech: bool = True) -> tuple[Transcript, ...]:
        self._accept(pcm, speech)
        if not pcm:
            return ()
        try:
            previous = self._stream.text
            text = self._stream.advance(pcm, final=False)
            return () if previous == text else (self._output(text, final=False),)
        except Exception:
            self._fail()
            raise

    def finish(self) -> tuple[Transcript, ...]:
        self._finish()
        try:
            result = self._output(self._stream.advance(b"", final=True), final=True)
        except Exception:
            self._fail()
            raise
        self._complete()
        return (result,)
