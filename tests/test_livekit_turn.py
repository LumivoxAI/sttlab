"""Local LiveKit multilingual scoring contract and licensed parity checks."""

from __future__ import annotations

from pathlib import Path

import pytest

from lumivox_sttlab.livekit_turn import Multilingual, _format, _normalize


def test_normalization_matches_livekit_contract() -> None:
    assert _normalize("  ПРИВЕТ,   мир!  ") == "привет мир"
    assert _normalize("don't re-enter…") == "don't re-enter"
    assert _normalize("e\u0301") == "é"


def test_context_merges_adjacent_roles_and_omits_final_marker() -> None:
    formatted = _format([("user", "First!"), ("user", "Second?"), ("assistant", "Okay.")])
    assert formatted == "<|im_start|>user\nfirst second<|im_end|>\n<|im_start|>assistant\nokay"


def test_context_discards_empty_messages() -> None:
    assert _format([("user", "")]) == ""


def test_context_keeps_only_last_six_supported_nonempty_messages_before_merging() -> None:
    messages = [("user", f"Message {index}") for index in range(7)]
    messages += [("system", "ignore"), ("assistant", "")]
    assert _format(messages) == ("<|im_start|>user\nmessage 1 message 2 message 3 message 4 message 5 message 6")


def test_invalid_snapshot_is_rejected_before_model_load(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        Multilingual(tmp_path)

    (tmp_path / "onnx").mkdir()
    (tmp_path / "onnx/model_q8.onnx").write_bytes(b"not the pinned model")
    (tmp_path / "tokenizer.json").write_text("{}")
    (tmp_path / "languages.json").write_text("{}")
    with pytest.raises(ValueError, match="SHA-256"):
        Multilingual(tmp_path)
