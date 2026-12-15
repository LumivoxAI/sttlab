"""Local GigaAM v4 RNN-T: one head, shared weights, independent stream caches."""

from __future__ import annotations

from typing import Literal
from pathlib import Path
from dataclasses import dataclass

from lumivox_core.logger import Logger

from .recognition import RunOutcome, Transcript, IntermediateOutput, RecognitionCapabilities, _RunBase, _validate_pcm
from ._diagnostics import model_load

_Mode = Literal["streaming", "batch", "both"]


class GigaamV4:
    """Load a fixed set of graphs. Serialize calls including those through streaming views."""

    capabilities = RecognitionCapabilities(intermediate=IntermediateOutput.NONE, requires_complete_segment=True)

    def __init__(
        self,
        path: str | Path,
        *,
        device: str,
        head: Literal["raw", "e2e"],
        mode: _Mode = "both",
        logger: Logger | None = None,
    ) -> None:
        with model_load(logger, "gigaam_v4") as fields:
            if mode not in ("streaming", "batch", "both"):
                raise ValueError("mode must be streaming, batch or both")
            if head not in ("raw", "e2e"):
                raise ValueError("head must be raw or e2e")
            from ._v4_runtime import Runtime

            self._mode = mode
            self._runtime = Runtime(Path(path), device, head, mode)
            if mode == "streaming":
                self.capabilities = GigaamV4Streaming.capabilities
            if fields is not None:
                fields.update(mode=mode, head=head, provider=self._runtime.encoder_provider)

    @property
    def mode(self) -> _Mode:
        return self._mode

    def recognize(self, pcm: bytes) -> Transcript:
        """Decode one complete segment without streaming attention masks."""
        if self.mode == "streaming":
            raise RuntimeError("recognize() is disabled in streaming mode")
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
    capabilities = RecognitionCapabilities(intermediate=IntermediateOutput.APPEND_ONLY, requires_complete_segment=False)

    def __post_init__(self) -> None:
        if self._model.mode == "batch":
            raise RuntimeError("streaming() is disabled in batch mode")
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

    def feed(self, pcm: bytes) -> tuple[Transcript, ...]:
        self._accept(pcm)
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
