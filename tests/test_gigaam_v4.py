"""GigaAM 323ca698 native FP32 trace on the pinned short T-one recording."""

import os
import wave
import hashlib
from typing import Literal, cast
from pathlib import Path
from itertools import cycle
from unittest.mock import ANY, Mock, call

import pytest

from lumivox_sttlab import RunOutcome, Transcript, IntermediateOutput
from lumivox_sttlab.gigaam_v4 import GigaamV4

_FULL = ("ну сейчас к тебе приедет бригада давай давай я жду", "Ну сейчас к тебе приедет бригада, давай, я жду.")
# Packet end -> (raw, e2e) vendor deltas. Missing entries must produce no event.
_PACKETS = {
    160: {
        9600: ("ну", "Ну"),
        12800: (" сейчас", " сейчас"),
        22400: (" к тебе", " к тебе"),
        28800: (" при", " при"),
        32000: ("ед", "ед"),
        35200: ("ет", "ет"),
        38400: (" бри", " бри"),
        41600: ("гада", "гада"),
        51200: (" давай", ", давай"),
        80000: ("", "."),
        99200: (" давай", " Да"),
        101760: ("", "вай"),
    },
    320: {
        6400: ("ну", "Ну"),
        12800: (" сейчас", " сейчас"),
        22400: (" к тебе", " к тебе"),
        32000: (" приед", " приед"),
        38400: ("ет брига", "ет брига"),
        41600: ("да", "да"),
        54400: (" давай", ", давай"),
        99200: (" давай", ", да"),
    },
    640: {
        12800: ("ну сейчас", "Ну"),
        22400: (" к те", " сейчас к те"),
        32000: ("бе приед", "бе приед"),
        41600: ("ет бригада", "ет бригада"),
        54400: (" давай", ", давай"),
    },
}
_TAIL = {160: (" я жду", ", я жду."), 320: (" я жду", "вай, я жду."), 640: (" я жду", ". Давай, я жду.")}


def test_invalid_mode_rejected_before_loading(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="mode"):
        GigaamV4(tmp_path, device="cpu", head="raw", mode=cast(Literal["both"], "auto"))


def test_invalid_head_rejected_before_loading(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="head"):
        GigaamV4(tmp_path, device="cpu", head=cast(Literal["raw"], "both"))


def test_invalid_device_and_local_bundle(tmp_path: Path) -> None:
    import onnxruntime as ort

    with pytest.raises(ValueError, match="device"):
        GigaamV4(tmp_path, device="auto", head="raw")
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        with pytest.raises(RuntimeError, match="CUDAExecutionProvider"):
            GigaamV4(tmp_path, device="cuda", head="raw")
    with pytest.raises(FileNotFoundError):
        GigaamV4(tmp_path, device="cpu", head="raw")
    directory = tmp_path / "onnx"
    directory.mkdir()
    (directory / "v4_rnnt_dynamic_raw_tokenizer.model").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256"):
        GigaamV4(tmp_path, device="cpu", head="raw")


@pytest.mark.model
@pytest.mark.parametrize("head", ["raw", "e2e"])
@pytest.mark.parametrize("mode", ["both", "streaming", "batch"])
def test_onnx_trace_and_independent_runs(
    tmp_path: Path, head: Literal["raw", "e2e"], mode: Literal["both", "streaming", "batch"]
) -> None:
    root = os.getenv("STTLAB_V4_DIR")
    if not root:
        pytest.skip("set STTLAB_V4_DIR to the local v4_rnnt directory")
    path = Path(__file__).parents[1] / "data/tone/audio_short_16k.wav"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == "47112005d11925d8c380eb4794977c0bc57701d5bcdb80c6ab6c56cfa5745903"
    with wave.open(str(path)) as wav:
        pcm = cast(bytes, wav.readframes(wav.getnframes()))
    samples = len(pcm) // 2
    idx = int(head == "e2e")
    device = os.getenv("STTLAB_V4_DEVICE", "cpu")
    directory = tmp_path / "onnx"
    directory.mkdir()
    prefix = "v4_rnnt_dynamic_"
    batch = ["encoder", "advance"]
    stream = ["stream_frontend", "stream_step", f"{head}_decoder", f"{head}_joint"]
    required = batch + stream if mode == "both" else batch if mode == "batch" else stream
    for name in [f"{head}_tokenizer.model", *(f"{graph}.onnx" for graph in required)]:
        asset = directory / (prefix + name)
        asset.symlink_to(Path(root).resolve() / "onnx" / asset.name)
    if head == "raw":
        # Excluded graphs may be corrupt, not just absent.
        for graph in set(batch + stream) - set(required):
            (directory / f"{prefix}{graph}.onnx").write_bytes(b"corrupt")
    first = directory / f"{prefix}{required[0]}.onnx"
    target = first.readlink()
    first.unlink()
    with pytest.raises(FileNotFoundError, match=first.name):
        GigaamV4(tmp_path, device=device, head=head, mode=mode)
    first.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match=f"SHA-256: {first.name}"):
        GigaamV4(tmp_path, device=device, head=head, mode=mode)
    first.unlink()
    first.symlink_to(target)
    log = Mock()
    if mode == "both" and head == "raw":
        model = GigaamV4(tmp_path, device=device, head=head)
    else:
        model = GigaamV4(tmp_path, device=device, head=head, mode=mode, logger=log)
        provider = "CUDAExecutionProvider" if device == "cuda" else "CPUExecutionProvider"
        assert log.mock_calls == [
            call.info("model_loaded", model="gigaam_v4", duration_ms=ANY, provider=provider, head=head, mode=mode)
        ]
        assert log.info.call_args.kwargs["duration_ms"] >= 0
    assert model.mode == mode
    if mode == "streaming":
        assert model.capabilities == model.streaming(future_context_ms=320).capabilities
        for audio in (b"", pcm):
            with pytest.raises(RuntimeError, match="recognize.*streaming"):
                model.recognize(audio)
    else:
        assert model.capabilities.requires_complete_segment
        assert model.recognize(pcm) == Transcript(_FULL[idx], 1, samples, True)
        with pytest.raises(ValueError):
            model.recognize(b"x")
        for size in (0, 1, 319, 320, 997):
            assert model.recognize(pcm[: size * 2]) == Transcript("", 1, size, True)
    if mode == "batch":
        with pytest.raises(RuntimeError, match="streaming.*batch"):
            model.streaming(future_context_ms=320)
    else:
        _check_streams(model, pcm, idx)
    if mode != "streaming":
        assert model.recognize(bytes(32000)).text == ""
        assert model.recognize(pcm).text == _FULL[idx]
    assert len(log.mock_calls) == (0 if mode == "both" and head == "raw" else 1)


def _check_streams(model: GigaamV4, pcm: bytes, idx: int) -> None:
    samples = len(pcm) // 2
    with pytest.raises(ValueError):
        model.streaming(future_context_ms=200)

    views = {ms: model.streaming(future_context_ms=ms) for ms in _PACKETS}
    runs = {ms: view.new_run(max_samples=samples) for ms, view in views.items()}
    observed: dict[int, list[Transcript]] = {ms: [] for ms in views}
    for start in range(0, len(pcm), 6400):
        for ms, run in runs.items():
            observed[ms].extend(run.feed(pcm[start : start + 6400]))
    for ms, view in views.items():
        view.capabilities.require(intermediate=IntermediateOutput.APPEND_ONLY)
        run = runs[ms]
        text = ""
        expected: list[Transcript] = []
        for end, pair in _PACKETS[ms].items():
            if pair[idx]:
                text += pair[idx]
                expected.append(Transcript(text, len(expected) + 1, end, False))
        assert observed[ms] == expected
        text += _TAIL[ms][idx]
        assert run.finish() == (Transcript(text, len(expected) + 1, samples, True),)
        assert run.outcome is RunOutcome.FINISHED
        with pytest.raises(RuntimeError):
            run.finish()

        irregular = view.new_run(max_samples=samples)
        interrupted = view.new_run(max_samples=samples)
        interrupted.feed(pcm[:30000])
        start = 0
        for length in cycle((2, 638, 1994, 34612, 5130)):
            if start >= len(pcm):
                break
            for update in irregular.feed(pcm[start : start + length]):
                assert text.startswith(update.text)
            start += length
        interrupted.abort()
        assert interrupted.outcome is RunOutcome.ABORTED
        with pytest.raises(RuntimeError):
            interrupted.finish()
        assert irregular.finish()[0].text == text
        for size in (0, 1, 319, 320, 997):
            short = view.new_run(max_samples=max(1, size))
            assert short.feed(pcm[: size * 2]) == ()
            assert short.finish() == (Transcript("", 1, size, True),)
        silence = view.new_run(max_samples=16000)
        assert silence.feed(bytes(32000)) == ()
        assert silence.finish() == (Transcript("", 1, 16000, True),)
        limited = view.new_run(max_samples=997)
        limited.feed(pcm[:1994])
        with pytest.raises(OverflowError):
            limited.feed(b"\0\0")
        assert limited.outcome is RunOutcome.OVERFLOW
        with pytest.raises(RuntimeError):
            limited.finish()
