"""Smart Turn input boundaries and real CPU parity with the frozen pilot."""

import os
import json
import subprocess
from pathlib import Path

import pytest

from lumivox_sttlab.smart_turn import SmartTurn


def test_missing_and_wrong_artifacts(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        SmartTurn(tmp_path / "missing.onnx")
    artifact = tmp_path / "smart-turn-v3.2-cpu.onnx"
    artifact.write_bytes(b"not the pinned artifact")
    with pytest.raises(ValueError, match="SHA-256"):
        SmartTurn(artifact)
    for threads in (0, -1, True):
        with pytest.raises(ValueError, match="threads"):
            SmartTurn(artifact, threads=threads)


@pytest.mark.model
def test_current_turn_matches_pilot(tmp_path: Path) -> None:
    if not all(os.getenv(key) for key in ("STTLAB_SMART_MODEL", "STTLAB_SMART_PCM", "STTLAB_SMART_REFERENCE")):
        pytest.skip("set STTLAB_SMART_MODEL, STTLAB_SMART_PCM and STTLAB_SMART_REFERENCE for real CPU parity")
    model = Path(os.environ["STTLAB_SMART_MODEL"])
    speech = Path(os.environ["STTLAB_SMART_PCM"]).read_bytes()[:64_000]
    assert speech and not len(speech) % 2
    scorer = SmartTurn(model)
    assert scorer.provider == "CPUExecutionProvider"
    for invalid in (b"", b"\x00", speech + b"\x00"):
        with pytest.raises(ValueError):
            scorer.score(invalid)
    with pytest.raises(TypeError):
        scorer.score(bytearray(speech))  # type: ignore[arg-type]

    exact = (speech * (256_000 // len(speech) + 1))[:256_000]
    tail = speech + bytes(16_000)
    windows = (speech, exact, b"\xff\x7f" * 500 + exact, tail, tail + speech, bytes(32_000), speech)
    requests = []
    for i, pcm in enumerate(windows):
        path = tmp_path / f"{i}.pcm"
        path.write_bytes(pcm)
        requests.append(json.dumps({"pcm": str(path)}))
    pilot = Path(__file__).parents[1] / ".agent/research/turn_smart.py"
    result = subprocess.run(
        [os.environ["STTLAB_SMART_REFERENCE"], str(pilot), "--model", str(model)],
        input="\n".join(requests),
        text=True,
        stdout=subprocess.PIPE,
        check=True,
    )
    reference = [json.loads(line)["score"] for line in result.stdout.splitlines()]
    scores = [scorer.score(pcm) for pcm in windows]
    assert scores == pytest.approx(reference, abs=1e-7)
    assert scores[0] == scores[-1]
    assert scores[1] == scores[2]
