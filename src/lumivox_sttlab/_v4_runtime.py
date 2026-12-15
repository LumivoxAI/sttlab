"""Torch-free FP32 GigaAM v4 ONNX Runtime implementation.

Graphs and tokenizers are the official dynamic bundle from GigaAM 323ca698;
see LICENSE-GigaAM and the pinned digests below.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import onnxruntime as ort
from sentencepiece import SentencePieceProcessor

from ._v4_encoder import CachedGraph, EncoderStreamState

_PREFIX = "v4_rnnt_dynamic_"
_HASHES = {
    "advance": "d992302d83f03367202d4200cbdf2f74e65cb36d1e553f5ce330e73f26949b45",
    "encoder": "90238764cfd3c97de0ea694700e54472076cc91d9469fa5a484aa4481fce55bd",
    "raw_decoder": "685a5f1e96cd53046f23c2f50352585e812666256f0fd60718fa445701f32b88",
    "raw_joint": "81d2a57352fcdfb55a02e31b92c71814204d35a2897aabab227a7e46f8dc8eba",
    "e2e_decoder": "9d670e5d65660991c9b4bc634ebbbb1833b7ae2e591bcdf02b64087742fc9012",
    "e2e_joint": "2562c6928dddd340910e8fec75094417d7cbadea7dcea7d4df99892397a19cff",
    "stream_frontend": "ace0f495c4f57cf8c09e1c961e7b811693b26066627bd7e2dddb46548fe2a570",
    "stream_step": "9b0c7a2a565e4faf486ac296dfc35de04006cced5f5e381ffb0d7439a6daa223",
    "raw_tokenizer.model": "dcbe2598d1b374065091832970593a06065d498a43fbb1787de73e180d0556bc",
    "e2e_tokenizer.model": "f547bcb38e071694ef1ddb25d9d40c86b4ab88cd0b16ab9fd52f27dd52c48e39",
}
_WINDOW, _HOP = 320, 160


def _verified(path: Path, digest: str) -> None:
    with path.open("rb") as source:
        actual = hashlib.file_digest(source, "sha256").hexdigest()
    if actual != digest:
        raise ValueError(f"wrong SHA-256: {path.name}")


def _mel_filter() -> np.ndarray:
    mel = np.linspace(0, 2595.0 * np.log10(1.0 + 8000 / 700.0), 66)
    edges = 700.0 * (10.0 ** (mel / 2595.0) - 1.0)
    bins = np.arange(161, dtype=np.float64) * (16000 / 320)
    ramps = bins[:, None] - edges[None, :]
    lower = ramps[:, :-2] / (edges[1:-1] - edges[:-2])
    upper = -ramps[:, 2:] / (edges[2:] - edges[1:-1])
    return np.maximum(0, np.minimum(lower, upper)).T.astype(np.float32)


_MEL = _mel_filter()
_WINDOW_FN = np.hanning(321)[:-1].astype(np.float32)


def _features(wave: np.ndarray) -> np.ndarray:
    frames = np.lib.stride_tricks.sliding_window_view(wave, _WINDOW)[::_HOP]
    spectrum = np.fft.rfft(frames * _WINDOW_FN)
    power = np.abs(spectrum) ** 2
    mel = _MEL @ power.T
    np.clip(mel, 1e-9, 1e9, out=mel)
    np.log(mel, out=mel)
    return mel[None]


def _audio(pcm: bytes | bytearray, count: int = -1) -> np.ndarray:
    samples = np.frombuffer(pcm, dtype="<i2", count=count).astype(np.float32)
    samples *= 1 / 32768
    return samples


class Runtime:
    def __init__(self, path: Path, device: str, head: str, mode: str) -> None:
        if device not in ("cpu", "cuda"):
            raise ValueError("device must be cpu or cuda")
        provider = "CPUExecutionProvider" if device == "cpu" else "CUDAExecutionProvider"
        if provider not in ort.get_available_providers():
            raise RuntimeError(f"requested ONNX provider unavailable: {provider}")
        directory = path / "onnx"
        tokenizer = f"{head}_tokenizer.model"
        tokenizer_path = directory / f"{_PREFIX}{tokenizer}"
        _verified(tokenizer_path, _HASHES[tokenizer])
        batch = mode != "streaming"
        streaming = mode != "batch"
        graphs = ["encoder", "advance"] if batch else []
        if streaming:
            graphs.extend(("stream_frontend", "stream_step", f"{head}_decoder", f"{head}_joint"))
        paths = {name: directory / f"{_PREFIX}{name}.onnx" for name in graphs}
        for name, file in paths.items():
            _verified(file, _HASHES[name])
        self.tokenizer = SentencePieceProcessor(model_file=str(tokenizer_path))
        self.blank = self.tokenizer.get_piece_size()
        self.head = head

        def load(name: str, *, encoder: bool = False) -> ort.InferenceSession:
            options = ort.SessionOptions()
            options.intra_op_num_threads = 4 if encoder else 1
            options.inter_op_num_threads = 1
            options.add_session_config_entry("session.intra_op.allow_spinning", "0")
            requested = provider if encoder else "CPUExecutionProvider"
            cuda = {"cudnn_conv_algo_search": "HEURISTIC", "use_tf32": "0"}
            session = ort.InferenceSession(
                str(paths[name]),
                sess_options=options,
                providers=[requested],
                provider_options=[cuda if requested == "CUDAExecutionProvider" else {}],
            )
            if session.get_providers()[0] != requested:
                raise RuntimeError(f"{name} session did not activate {requested}")
            session.disable_fallback()
            return session

        if batch:
            self.encoder = load("encoder", encoder=True)
            self.advance = load("advance")
        if streaming:
            self.frontend = CachedGraph(load("stream_frontend", encoder=True), device, cache_start=2)
            self.step = CachedGraph(load("stream_step", encoder=True), device, cache_start=5)
            # Greedy decisions are sequential. Transfer encoded frames once, not logits per symbol.
            self.decoder = load(f"{head}_decoder")
            self.joint = load(f"{head}_joint")
        self.encoder_provider = provider  # Checked on every enabled encoder session above.

    def full(self, pcm: bytes) -> str:
        if len(pcm) < 2 * _WINDOW:
            return ""
        features = _features(_audio(pcm))
        lengths, projected = self.encoder.run(
            None,
            {
                "audio_signal": features,
                "length": np.array([features.shape[-1]], np.int64),
                "context_frames": np.array([-1], np.int64),
            },
        )
        # The full-context export is fused across both heads, in e2e/raw order.
        tokens = self.advance.run(None, {"projected": projected, "lengths": lengths})[0]
        row = tokens[:, 1 if self.head == "raw" else 0, 0]
        text: str = self.tokenizer.decode(row[row >= 0].tolist())
        return text

    def stream(self, future_context_ms: int) -> Stream:
        return Stream(self, future_context_ms)


class _Decoder:
    def __init__(self, model: Runtime) -> None:
        self.model = model
        self.tokens: list[int] = []
        self.hidden = [np.zeros((1, 1, 320), np.float32), np.zeros((1, 1, 320), np.float32)]
        self.prediction: np.ndarray | None = None

    def consume(self, encoded: np.ndarray) -> None:
        model = self.model
        for i in range(encoded.shape[-1]):
            frame = encoded[:, :, i : i + 1]
            for _ in range(10):
                if self.prediction is None:
                    label = np.array([[self.tokens[-1] if self.tokens else model.blank]], np.int64)
                    prediction, *self.hidden = model.decoder.run(
                        None, {"x": label, "hi": self.hidden[0], "ci": self.hidden[1]}
                    )
                    self.prediction = prediction.transpose(0, 2, 1)
                logits = model.joint.run(None, {"enc": frame, "dec": self.prediction})[0]
                token = int(logits.argmax())
                if token == model.blank:
                    break
                self.tokens.append(token)
                self.prediction = None


class Stream:
    def __init__(self, model: Runtime, future_context_ms: int) -> None:
        self.decoder = _Decoder(model)
        self.state = EncoderStreamState(model.frontend, model.step, future_context_ms // 40)
        self.chunk_frames = future_context_ms // 10
        self.pending = bytearray()
        self.text = ""

    def advance(self, pcm: bytes, *, final: bool) -> str:
        self.pending.extend(pcm)
        frames = (len(self.pending) // 2 - _WINDOW) // _HOP + 1
        if not final:
            frames -= frames % self.chunk_frames
        if frames > 0:
            # Keep the overlapping window and any incomplete hop for the next chunk.
            samples = _audio(self.pending, (frames - 1) * _HOP + _WINDOW)
            del self.pending[: 2 * frames * _HOP]
            count = len(self.decoder.tokens)
            self.decoder.consume(self.state.encode(_features(samples)))
            if not final and len(self.decoder.tokens) == count:
                return self.text
        elif not final:
            return self.text
        text: str = self.decoder.model.tokenizer.decode(self.decoder.tokens)
        self.text = text if final else text.rstrip("\ufffd")
        return self.text
