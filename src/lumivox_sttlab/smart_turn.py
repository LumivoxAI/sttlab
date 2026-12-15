"""Pinned Smart Turn v3.2 CPU ONNX raw completion scoring.

This blocking component scores caller-supplied mono 16 kHz S16LE audio. It does
not retain turn state or make endpoint decisions; callers own audio retention,
resumption, scheduling, and thresholds. Serialize calls to an instance. The
runtime and feature extractor live until the instance is released.
"""

import hashlib
from pathlib import Path

import numpy as np
from lumivox_core.logger import Logger

from .recognition import SAMPLE_RATE
from ._diagnostics import model_load

_WINDOW_SAMPLES = 8 * SAMPLE_RATE
_MODEL_SHA256 = "2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f"
_N_FFT = 400
_HOP_LENGTH = 160
_MEL_FILTERS = 80


def _whisper_mel_filters() -> np.ndarray:
    """Build Whisper's area-normalized Slaney filter bank."""
    log_step = np.log(6.4) / 27.0
    max_mel = 15.0 + np.log(SAMPLE_RATE / 2000.0) / log_step
    mel = np.linspace(0.0, max_mel, _MEL_FILTERS + 2)
    hz_points = np.where(mel < 15, 200.0 * mel / 3.0, 1000.0 * np.exp(log_step * (mel - 15.0)))
    fft_hz = np.linspace(0, SAMPLE_RATE // 2, _N_FFT // 2 + 1)
    ramps = hz_points[:, None] - fft_hz[None, :]
    lower = -ramps[:-2] / (hz_points[1:-1] - hz_points[:-2])[:, None]
    upper = ramps[2:] / (hz_points[2:] - hz_points[1:-1])[:, None]
    filters = np.maximum(0.0, np.minimum(lower, upper)).T
    filters *= (2.0 / (hz_points[2:] - hz_points[:-2]))[None, :]
    return filters.T


_FILTERS = _whisper_mel_filters()
_WINDOW = np.hanning(_N_FFT + 1)[:-1]


def _features(audio: np.ndarray) -> np.ndarray:
    """Whisper log-mel features for one normalized, fixed 8-second waveform."""
    deviation = np.sqrt(audio.var() + 1e-7)
    audio -= audio.mean()
    audio /= deviation
    padded = np.pad(audio, _N_FFT // 2, mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, _N_FFT)[:-1:_HOP_LENGTH]
    # Match the reference's rounding before magnitude and dynamic-range clipping.
    spectrum = np.fft.rfft(frames * _WINDOW).astype(np.complex64)
    power = np.abs(spectrum, dtype=np.float64) ** 2
    mel = _FILTERS @ power.T
    np.maximum(mel, 1e-10, out=mel)
    log_spec = np.log10(mel).astype(np.float32)
    np.maximum(log_spec, log_spec.max() - 8.0, out=log_spec)
    log_spec += 4.0
    log_spec *= 0.25
    return log_spec[None, :, :]


class SmartTurn:
    """Reusable, blocking Smart Turn v3.2 CPU scorer.

    Requires the CPU provider of either runtime build. Only the pinned v3.2 CPU
    INT8 artifact is accepted. Calls return the unthresholded completion score.
    """

    def __init__(self, path: str | Path, *, threads: int = 1, logger: Logger | None = None) -> None:
        with model_load(logger, "smart_turn") as fields:
            self._load(path, threads)
            if fields is not None:
                fields["provider"] = self.provider

    def _load(self, path: str | Path, threads: int) -> None:
        artifact = Path(path)
        if not artifact.is_file():
            raise FileNotFoundError(artifact)
        if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
            raise ValueError("threads must be a positive integer")
        with artifact.open("rb") as model_file:
            digest = hashlib.file_digest(model_file, "sha256")
        if digest.hexdigest() != _MODEL_SHA256:
            raise ValueError("Smart Turn model SHA-256 does not match the pinned v3.2 CPU artifact")

        import onnxruntime as ort

        self.provider = "CPUExecutionProvider"
        if self.provider not in ort.get_available_providers():
            raise ValueError(f"no requested ONNX provider is available: {self.provider}")
        try:
            options = ort.SessionOptions()
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = 1
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._session = ort.InferenceSession(str(artifact), sess_options=options, providers=[self.provider])
            if self._session.get_providers()[0] != self.provider:
                raise RuntimeError(f"ONNX Runtime fell back from {self.provider}")
        except Exception as error:
            raise RuntimeError(f"could not initialize an ONNX provider ({self.provider})") from error

    def score(self, pcm: bytes) -> float:
        """Score current-turn PCM; reject non-bytes, empty input, and odd bytes."""
        if not isinstance(pcm, bytes):
            raise TypeError("pcm must be bytes containing mono S16LE audio")
        if not pcm or len(pcm) % 2:
            raise ValueError("pcm must contain non-empty complete S16LE samples")
        samples = np.frombuffer(pcm, dtype="<i2")[-_WINDOW_SAMPLES:]
        audio = np.empty(_WINDOW_SAMPLES, dtype=np.float32)
        audio[: -len(samples)] = 0
        np.multiply(samples, np.float32(1 / 32768), out=audio[-len(samples) :])
        features = _features(audio)
        output = self._session.run(None, {"input_features": features})
        return float(output[0].item())
