# Installation and model setup

[Overview](index.md) · [Русский](../ru/installation.md)

## Consumer dependency

Supported project environment: Linux, CPython 3.13 or 3.14. Install
[uv](https://docs.astral.sh/uv/), initialize your application if needed (`uv init`),
then add the Git dependency:

```sh
uv add 'lumivox-sttlab[gigaam,gigaam-v4,smart-turn,cpu] @ git+https://github.com/LumivoxAI/sttlab.git@master'
```

Equivalent entry in the consuming application's `pyproject.toml` (merge with
existing dependencies), followed by `uv sync`:

```toml
[project]
dependencies = [
    "lumivox-sttlab[gigaam,gigaam-v4,smart-turn,cpu] @ git+https://github.com/LumivoxAI/sttlab.git@master",
]
```

This also installs Lumivox Core from its Git `master` dependency. `master` is
mutable; commit the application's lockfile or pin a commit for reproducible
production installs. No published PyPI release is assumed. To develop the library
itself, use [development setup](development.md), not a consumer Git install.

## Select extras

| Extra | Enables / dependencies |
| --- | --- |
| `gigaam` | both multilingual ONNX CTC variants through `onnx-asr>=0.12,<0.13` |
| `gigaam-v4` | Dynamic FP32 ONNX graphs and SentencePiece |
| `smart-turn` | NumPy preprocessing, no additional dependencies |
| `livekit-turn` | Local tiktoken tokenizer; application supplies Agents SDK |
| `cpu` | `onnxruntime>=1.24.1,<1.26` |
| `gpu` | `onnxruntime-gpu>=1.24.1,<1.26` |

Install only the model families you use, plus **exactly one** runtime extra for
ONNX components. Base installation has NumPy 2.x but no inference runtime.
Do not combine `cpu` and `gpu`, including through `--all-extras`: both provide
`onnxruntime` and uv declares them incompatible. Pure contracts/rules need no
model extras.

### GigaAM v4 local setup

Streaming-only needs `stream_frontend`, `stream_step` and the selected head's decoder/joint; batch-only needs `encoder` and `advance`. Both need the selected tokenizer, not export metadata. The default `both` needs both graph sets. For repository checks use a full export with both heads: `just v4-test <model-root> <device>` and `just v4-bench <model-root> <device> <wav>` (at least six seconds of mono PCM16 at 16 kHz). Set `STTLAB_ORT=gpu` for the GPU build.

Pass the `v4_rnnt` directory containing `onnx/` with dynamic FP32 graphs and tokenizers. [Provision and verify](../llm/lumivox-sttlab/references/setup.md#gigaam-v4) separately from the application. Neither `.ckpt` nor fixed-context graphs work at runtime. Set `STTLAB_V4_DIR` and `STTLAB_V4_DEVICE=cpu` or `cuda` for model tests.

## CPU and CUDA

V4 requires the selected device. Both turn scorers use the CPU provider even in the GPU build. Only CTC constructors default to `providers=("CUDAExecutionProvider", "CPUExecutionProvider")`.
They try available providers in order, falling back after an initialization
failure. Pass `providers=["CPUExecutionProvider"]` to force CPU or
`providers=["CUDAExecutionProvider"]` to require CUDA without library-level CPU
fallback. Read the loaded component's `.provider`.

For CUDA use a separate environment, replace `cpu` with `gpu`, and install native
CUDA/cuDNN libraries compatible with the selected ONNX Runtime. The Python extra
does not provision a GPU driver. Diagnose availability with:

```sh
uv run python -c 'import onnxruntime as ort; print(ort.__version__, ort.get_available_providers())'
```

A selected CUDA provider is not evidence that every operation runs on GPU: ONNX
Runtime can place support operations on CPU. Profiling is needed for placement
claims. Safe simultaneous inference is not yet a project guarantee; serialize use.

## Acquire model artifacts explicitly

Model constructors accept configurable local paths and do not download weights.
The following opt-in downloads reproduce investigated artifacts. Run only the
calls for the models you need. `huggingface-hub` is a download tool here, not a
new permanent project dependency. In a checkout, use ignored `data/`; consumers
may choose any directory. Keep upstream licenses with redistributed models.

```sh
mkdir -p data
HF_HOME="$PWD/data/hf-home" uv run --with huggingface-hub python - <<'PY'
from huggingface_hub import hf_hub_download, snapshot_download

snapshot_download(
    "istupakov/gigaam-multilingual-ctc-onnx",
    revision="458860e1983aef670dd9795fb6af603c82767d5d",
    allow_patterns=["config.json", "multilingual_ctc.int8.onnx", "multilingual_vocab.txt"],
    local_dir="data/gigaam/multilingual",
)
hf_hub_download(
    "pipecat-ai/smart-turn-v3", "smart-turn-v3.2-cpu.onnx",
    local_dir="data/smart-turn",
)
PY
```

Use these paths with the [examples](examples.md). For multilingual CTC, use the matching
`config.json`, vocabulary and ONNX files for the exact model ID and quantization.
Large FP32 artifacts may require external `.onnx.data` files. Do not mix model families or rename a quantized file to
pretend it is an unquantized artifact. See [API model selection](api.md).

Smart Turn v3.2 uses `smart-turn-v3.2-cpu.onnx`, SHA-256
`2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f`.
Download it explicitly from `pipecat-ai/smart-turn-v3`; constructors do not fetch
it. The scorer uses the upstream eight-second Whisper preprocessing, CPU only.

For Multilingual install `livekit-turn` and one runtime. Only inside LiveKit Agents: [license, local snapshot and Silero GPU conflict](../llm/lumivox-sttlab/references/setup.md#livekit-agents-only). The application supplies the SDK and Silero.

Research feasibility does not establish model quality on your recordings.

## Audio preparation and troubleshooting

`run_wav` does not resample or decode general media. Convert an input explicitly
with FFmpeg (optional external tool):

```sh
ffmpeg -i input.flac -ac 1 -ar 16000 -c:a pcm_s16le recording.wav
```

- Missing optional module: install the model extra; only ONNX models need `cpu` or `gpu`.
- Missing file or incompatible tensors: check artifact family, full snapshot and
  the explicit path; importing the library does not populate that directory.
- CUDA unavailable: inspect native libraries and available providers; force CUDA
  when CPU fallback would invalidate your deployment requirement.
- WAV rejected: check channel count, sample rate, PCM encoding and 16-bit width.
- No early text: multilingual CTC models are batch-only. Use v4 `streaming` for partial
  words or `recognize` for full-context inference. Finish streams at EOF.
- `OverflowError`: size a deliberate bound or segment outside STTlab; do not
  retry feeding the terminated run.

See [usage](usage.md) for all lifecycle/error semantics.
