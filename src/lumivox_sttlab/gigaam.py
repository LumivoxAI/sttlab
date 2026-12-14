"""Multilingual GigaAM CTC batch recognition through onnx-asr."""

from pathlib import Path
from collections.abc import Sequence

import numpy as np

from ._providers import DEFAULT_PROVIDERS, load_with_providers
from .recognition import Transcript, IntermediateOutput, RecognitionCapabilities, _validate_pcm

_MODELS = frozenset({"gigaam-multilingual-ctc", "gigaam-multilingual-large-ctc"})


class Gigaam:
    """Loaded batch recognizer. No network access or automatic model downloads.

    Install the ``gigaam`` extra, provide an onnx-asr compatible model directory,
    and prefer CUDA before CPU unless a different provider order is supplied. An ONNX session may
    be shared by independent runs; entry points block the calling thread.
    """

    capabilities = RecognitionCapabilities(
        intermediate=IntermediateOutput.NONE, requires_complete_segment=True, final_flush=True
    )

    def __init__(
        self,
        model: str,
        path: str | Path,
        *,
        quantization: str | None = None,
        providers: Sequence[str] = DEFAULT_PROVIDERS,
    ) -> None:
        if model not in _MODELS:
            raise ValueError(f"unsupported GigaAM model: {model}")
        directory = Path(path)
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        import onnx_asr
        import onnxruntime as ort
        from onnx_asr.adapters import TextResultsAsrAdapter

        def load(provider: str) -> TextResultsAsrAdapter:
            asr = onnx_asr.load_model(model, directory, quantization=quantization, providers=[provider])
            session = getattr(asr.asr, "_model")
            if provider not in session.get_providers():
                raise RuntimeError(f"ONNX Runtime fell back from {provider}")
            return asr

        self.model = model
        self._asr, self.provider = load_with_providers(providers, ort.get_available_providers(), load)

    def recognize(self, pcm: bytes) -> Transcript:
        """Recognize one complete PCM segment without staging or chunking it."""
        _validate_pcm(pcm)
        if not pcm:
            text = ""
        else:
            audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
            text = self._asr.recognize(audio, sample_rate=16_000)
        return Transcript(text=text, revision=1, sample_end=len(pcm) // 2, final=True)
