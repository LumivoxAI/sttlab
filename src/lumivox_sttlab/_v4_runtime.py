"""FP32 inference adapted from salute-developers/GigaAM 323ca698 (see LICENSE-GigaAM).

Only the pinned v4 RNN-T architecture is supported. Never resolve checkpoint
_target_ strings or load the second head onto the inference device.
"""

from __future__ import annotations

import hashlib
from typing import Any
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
from torch import Tensor, nn
from omegaconf import DictConfig, ListConfig
from sentencepiece import SentencePieceProcessor
from omegaconf.base import Metadata, ContainerMetadata
from omegaconf.nodes import AnyNode
from torchaudio.transforms import MelSpectrogram

from ._v4_encoder import ZapformerEncoder

_CHECKPOINT = "3b44d3f09af3619e5a36efa86debc2807158e077457d41f683b9155ca7bd5f19"
_TOKENIZERS = {
    "raw": "dcbe2598d1b374065091832970593a06065d498a43fbb1787de73e180d0556bc",
    "e2e": "f547bcb38e071694ef1ddb25d9d40c86b4ab88cd0b16ab9fd52f27dd52c48e39",
}
_WINDOW = 320
_HOP = 160


def _weights(path: Path) -> dict[str, Tensor]:
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != _CHECKPOINT:
            raise ValueError(f"wrong SHA-256: {path.name}")
        source.seek(0)
        # The official checkpoint contains OmegaConf metadata alongside tensors.
        with torch.serialization.safe_globals(
            [DictConfig, ListConfig, Metadata, ContainerMetadata, AnyNode, Any, defaultdict, dict, list, int]
        ):
            weights: dict[str, Tensor] = torch.load(source, map_location="cpu", weights_only=True)["state_dict"]
        return weights


class Runtime:
    def __init__(self, path: Path, device: str, head: str) -> None:
        self.device = torch.device(device)
        tokenizer = path / f"v4_rnnt_{head}_tokenizer.model"
        data = tokenizer.read_bytes()
        if hashlib.sha256(data).hexdigest() != _TOKENIZERS[head]:
            raise ValueError(f"wrong SHA-256: {tokenizer.name}")
        weights = _weights(path / "v4_rnnt.ckpt")
        self.tokenizer = SentencePieceProcessor(model_proto=data)
        self.blank = len(self.tokenizer)

        def load(module: nn.Module, prefix: str) -> None:
            state = {k.removeprefix(prefix): v for k, v in weights.items() if k.startswith(prefix)}
            module.load_state_dict(state, assign=True)
            module.eval().to(device=self.device, dtype=torch.float32)

        self.mel = MelSpectrogram(sample_rate=16000, n_fft=_WINDOW, hop_length=_HOP, n_mels=64, center=False)
        load(self.mel, "preprocessor.featurizer.0.")
        # All parameters come from the checkpoint; avoid a second initialized encoder.
        with torch.device("meta"):
            self.encoder = ZapformerEncoder()
        load(self.encoder, "encoder.")
        self.embed = nn.Embedding(self.blank + 1, 320, padding_idx=self.blank)
        self.lstm = nn.LSTM(320, 320)
        self.pred = nn.Linear(320, 320)
        self.enc = nn.Linear(768, 320)
        self.joint = nn.Sequential(nn.ReLU(), nn.Linear(320, self.blank + 1))
        prefix = f"heads.{head}."
        load(self.embed, prefix + "decoder.embed.")
        load(self.lstm, prefix + "decoder.lstm.")
        load(self.pred, prefix + "joint.pred.")
        load(self.enc, prefix + "joint.enc.")
        load(self.joint, prefix + "joint.joint_net.")

    def audio(self, pcm: bytes) -> Tensor:
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
        return torch.from_numpy(samples).to(self.device).div_(32768)

    def features(self, audio: Tensor) -> Tensor:
        mel: Tensor = self.mel(audio[None])
        return mel.clamp_(1e-9, 1e9).log_()

    def full(self, pcm: bytes) -> str:
        if len(pcm) < 2 * _WINDOW:
            return ""
        with torch.inference_mode():
            features = self.features(self.audio(pcm))
            decoder = _Decoder(self)
            decoder.consume(self.encoder(features))
            return decoder.decode()

    def stream(self, future_context_ms: int) -> Stream:
        return Stream(self, future_context_ms)


class _Decoder:
    """Single-utterance greedy RNN-T. Blank frames reuse the last prediction."""

    def __init__(self, model: Runtime) -> None:
        self.model = model
        self.tokens: list[int] = []
        self.hidden: tuple[Tensor, Tensor] | None = None
        self.prediction: Tensor | None = None

    def consume(self, encoded: Tensor) -> None:
        model = self.model
        frames = model.enc(encoded.transpose(1, 2))
        position = repeats = 0
        while position < frames.shape[1]:
            if self.prediction is None:
                if self.tokens:
                    emb = model.embed(torch.tensor([[self.tokens[-1]]], device=model.device))
                else:
                    emb = frames.new_zeros(1, 1, model.lstm.input_size)
                output, self.hidden = model.lstm(emb, self.hidden)
                self.prediction = model.pred(output)
            # Score up to eight frames per device synchronization. After a
            # nonblank the prediction changes, invalidating the rest of the window.
            scores = model.joint(frames[:, position : position + 8] + self.prediction)
            for token in scores.argmax(-1)[0].tolist():
                if token == model.blank:
                    position += 1
                    repeats = 0
                    continue
                self.tokens.append(token)
                self.prediction = None
                repeats += 1
                if repeats == 10:
                    position += 1
                    repeats = 0
                break

    def decode(self) -> str:
        text: str = self.model.tokenizer.decode(self.tokens)
        return text


class Stream:
    def __init__(self, model: Runtime, future_context_ms: int) -> None:
        self.model = model
        self.decoder = _Decoder(model)
        self.state = model.encoder.create_stream_state(future_context_ms // 40)
        self.wave = torch.empty(0, device=model.device)
        self.text = ""

    def advance(self, pcm: bytes, *, final: bool) -> str:
        with torch.inference_mode():
            if pcm:
                packet = self.model.audio(pcm)
                self.wave = torch.cat((self.wave, packet)) if self.wave.numel() else packet
            if self.wave.numel() >= _WINDOW:
                features = self.model.features(self.wave)
                # Preserve overlap and any incomplete hop, not the entire packet.
                self.wave = self.wave[features.shape[-1] * _HOP :].clone()
            elif final:
                features = self.wave.new_empty(1, 64, 0)
            else:
                return self.text
            encoded = self.model.encoder(features, state=self.state, final=final)
            count = len(self.decoder.tokens)
            if encoded.shape[-1]:
                self.decoder.consume(encoded)
            if final or len(self.decoder.tokens) != count:
                text = self.decoder.decode()
                # A UTF-8 byte fallback token can end mid-character until EOF.
                self.text = text if final else text.rstrip("\ufffd")
            return self.text
