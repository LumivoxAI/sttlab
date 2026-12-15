"""Model diagnostics must not disclose input or change failure semantics."""

from typing import Literal, cast
from pathlib import Path
from unittest.mock import Mock, call

import pytest
from lumivox_core.logger import Logger

from lumivox_sttlab.gigaam_v4 import GigaamV4
from lumivox_sttlab.smart_turn import SmartTurn
from lumivox_sttlab.livekit_turn import Multilingual


def test_invalid_options_and_paths_never_reach_logs(tmp_path: Path) -> None:
    secret = "private-transcript-api-key"
    path = tmp_path / secret
    log = Mock(spec=Logger)
    with pytest.raises(ValueError, match="head"):
        GigaamV4(path, device=secret, head=cast(Literal["raw"], secret), logger=log)
    for scorer in (SmartTurn, Multilingual):
        with pytest.raises(FileNotFoundError, match=secret):
            scorer(path, logger=log)
    assert log.mock_calls == [
        call.error("model_load_failed", model=model, stage="initialization", category=category)
        for model, category in (("gigaam_v4", "validation"), ("smart_turn", "asset_io"), ("multilingual", "asset_io"))
    ]


def test_logger_cannot_mask_load_error(tmp_path: Path) -> None:
    log = Mock(spec=Logger)
    log.error.side_effect = RuntimeError("delivery failed")
    with pytest.raises(FileNotFoundError, match="private-path"):
        SmartTurn(tmp_path / "private-path", logger=log)
