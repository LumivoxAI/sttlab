"""Local ONNX scoring for LiveKit Agents only (LiveKit Model License §3)."""

from __future__ import annotations

import re
import json
import hashlib
import unicodedata
from typing import TYPE_CHECKING
from pathlib import Path
from collections import deque
from collections.abc import Sequence

import numpy as np
from lumivox_core.logger import Logger

from ._diagnostics import model_load

if TYPE_CHECKING:
    import tiktoken

_MAX_TOKENS = 128
_MAX_TURNS = 6
_MODEL_SHA256 = "bd2c30776882138a1d95a07faddc13756fe1a35bef6323505f1124fca349bc9c"
_TOKENIZER_SHA256 = "9c5ae00e602b8860cbd784ba82a8aa14e8feecec692e7076590d014d7b7fdafa"
_LANGUAGES_SHA256 = "05a16e11e4282173331dbf140624048e581a727ba45c361bed35e3014ad68187"


def _encoding(snapshot_dir: Path) -> tiktoken.Encoding:
    import tiktoken

    tokenizer = json.loads((snapshot_dir / "tokenizer.json").read_text())
    # Undo the ByteLevel alphabet: printable bytes map to themselves; the rest
    # use consecutive code points from U+0100. Vocabulary IDs are merge ranks.
    printable = {*range(33, 127), *range(161, 173), *range(174, 256)}
    reverse = {256 + i: value for i, value in enumerate(b for b in range(256) if b not in printable)}
    ranks = {token.translate(reverse).encode("latin1"): rank for token, rank in tokenizer["model"]["vocab"].items()}
    special = {item["content"]: item["id"] for item in tokenizer.get("added_tokens", ())}
    return tiktoken.Encoding(
        name="livekit-multilingual-qwen2",
        pat_str=tokenizer["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"],
        mergeable_ranks=ranks,
        special_tokens=special,
    )


def _format(messages: Sequence[tuple[str, str]]) -> str:
    merged: list[tuple[str, str]] = []
    recent = deque(
        ((role, content) for role, content in messages if role in ("user", "assistant") and content),
        maxlen=_MAX_TURNS,
    )
    for role, content in recent:
        if not isinstance(role, str) or not isinstance(content, str):
            raise TypeError("messages must contain (str, str) pairs")
        normalized = _normalize(content)
        if merged and merged[-1][0] == role:
            previous_role, previous_content = merged[-1]
            merged[-1] = (previous_role, f"{previous_content} {normalized}")
        else:
            merged.append((role, normalized))
    text = "".join(f"<|im_start|>{role}\n{content}<|im_end|>\n" for role, content in merged)
    # The model predicts whether the last message is complete; its closing token is withheld.
    return text[: text.rfind("<|im_end|>")] if merged else ""


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text.lower())
    text = "".join(char for char in text if not (unicodedata.category(char).startswith("P") and char not in ("'", "-")))
    return re.sub(r"\s+", " ", text).strip()


class Multilingual:
    """Score ordered (role, content) pairs in a LiveKit Agents job. Serialize calls."""

    def __init__(self, snapshot_dir: str | Path, *, logger: Logger | None = None) -> None:
        with model_load(logger, "multilingual") as fields:
            self._load(Path(snapshot_dir))
            if fields is not None:
                fields["provider"] = "CPUExecutionProvider"

    def _load(self, directory: Path) -> None:
        model_path = directory / "onnx" / "model_q8.onnx"
        tokenizer_path = directory / "tokenizer.json"
        languages_path = directory / "languages.json"
        expected_hashes = {
            model_path: _MODEL_SHA256,
            tokenizer_path: _TOKENIZER_SHA256,
            languages_path: _LANGUAGES_SHA256,
        }
        for path, expected in expected_hashes.items():
            if not path.is_file():
                raise FileNotFoundError(path)
            with path.open("rb") as asset:
                digest = hashlib.file_digest(asset, "sha256").hexdigest()
            if digest != expected:
                raise ValueError(f"wrong SHA-256: {path.name}")
        import onnxruntime as ort

        self._languages = json.loads(languages_path.read_text())
        self._tokenizer = _encoding(directory)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.dynamic_block_base", "4")
        self._session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"], sess_options=options)
        if self._session.get_providers()[0] != "CPUExecutionProvider":
            raise RuntimeError("Multilingual requires CPUExecutionProvider")

    def threshold(self, language: str) -> float | None:
        language = language.lower()
        entry = self._languages.get(language)
        if entry is None:
            entry = self._languages.get(language.split("-")[0])
        return None if entry is None else float(entry["threshold"])

    def score(self, messages: Sequence[tuple[str, str]]) -> float:
        text = _format(messages)
        token_ids = self._tokenizer.encode(text, allowed_special="all")[-_MAX_TOKENS:]
        if not token_ids:
            raise ValueError("messages must contain non-empty content")
        inputs = np.asarray([token_ids], dtype=np.int64)
        result = self._session.run(None, {"input_ids": inputs})[0]
        return float(result.reshape(-1)[-1])
