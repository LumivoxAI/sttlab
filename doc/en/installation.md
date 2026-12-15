# Installation and model setup

[Overview](index.md) · [Русский](../ru/installation.md)

## Consumer dependency

Supported environment: Linux, CPython 3.13 or 3.14. Install [uv](https://docs.astral.sh/uv/), initialize your application if needed (`uv init`), then add the Git dependency:

```sh
uv add 'lumivox-sttlab[gigaam-v4,cpu] @ git+https://github.com/LumivoxAI/sttlab.git@master'
```

This also installs Lumivox Core from its Git `master` dependency. `master` is mutable; commit the application's lockfile or pin a commit for reproducible production installs. No published PyPI release is assumed. To develop the library itself, use [development setup](development.md).

## Select extras

| Extra | Enables / dependencies |
| --- | --- |
| `gigaam-v4` | Dynamic FP32 ONNX graphs and SentencePiece |
| `smart-turn` | NumPy preprocessing |
| `livekit-turn` | Local tiktoken tokenizer; application supplies Agents SDK |
| `cpu` | `onnxruntime>=1.24.1,<1.26` |
| `gpu` | `onnxruntime-gpu>=1.24.1,<1.26` |

Install only the families you use, plus **exactly one** runtime extra for ONNX components. Base installation has NumPy 2.x but no inference runtime. Do not combine `cpu` and `gpu`, including through `--all-extras`: both provide ONNX Runtime and uv declares them incompatible. Pure PCM contracts/helpers need no model extras.

### GigaAM v4 local setup

Streaming-only needs `stream_frontend`, `stream_step` and the selected head's decoder/joint; batch-only needs `encoder` and `advance`. Both need the selected tokenizer. Default `both` needs both graph sets. Provision and verify the compatible `v4_rnnt` dynamic FP32 graphs and tokenizer as described [here](../llm/lumivox-sttlab/references/setup.md#gigaam-v4). Neither `.ckpt` nor fixed-context graphs work at runtime. Constructors do not download artifacts. For repository checks use `just v4-test <model-root> <device>` and `just v4-bench <model-root> <device> <wav>`; set `STTLAB_ORT=gpu` for GPU builds.

## CPU and CUDA

V4 uses the explicitly selected device, without CPU fallback. Smart Turn and LiveKit text scoring use CPU. For CUDA use a separate environment, replace `cpu` with `gpu`, and install native CUDA/cuDNN libraries compatible with ONNX Runtime. The Python extra does not provision a GPU driver. Check runtime availability with:

```sh
uv run python -c 'import onnxruntime as ort; print(ort.__version__, ort.get_available_providers())'
```

A selected CUDA provider is not evidence that every operation runs on GPU: ONNX Runtime can place support operations on CPU. Profiling is needed for placement claims. Concurrent native inference safety is not guaranteed; serialize use.

## Acquire model artifacts explicitly

Model constructors accept configurable local paths and do not download weights. The following opt-in download obtains the investigated Smart Turn artifact; `huggingface-hub` is a download tool, not a permanent project dependency. Keep upstream licenses with redistributed models.

```sh
mkdir -p data/smart-turn
uv run --with huggingface-hub python - <<'PY'
from huggingface_hub import hf_hub_download

hf_hub_download(
    "pipecat-ai/smart-turn-v3", "smart-turn-v3.2-cpu.onnx",
    local_dir="data/smart-turn",
)
PY
```

Smart Turn v3.2 uses `smart-turn-v3.2-cpu.onnx`, SHA-256 `2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f`. For LiveKit Multilingual, install `livekit-turn` and one runtime. Only inside LiveKit Agents: follow [license acceptance and local snapshot setup](../llm/lumivox-sttlab/references/setup.md#livekit-agents-only). The application supplies the SDK and Silero.

Research feasibility does not establish model quality on your recordings.

## Audio preparation and troubleshooting

`run_wav` does not resample or decode general media. Convert explicitly with FFmpeg (optional external tool):

```sh
ffmpeg -i input.flac -ac 1 -ar 16000 -c:a pcm_s16le recording.wav
```

- Missing optional module: install the relevant model extra; ONNX models also need `cpu` or `gpu`.
- Missing file or incompatible tensors: check artifact family, snapshot and explicit path.
- CUDA unavailable: inspect native libraries and available providers; STTlab does not silently select CPU for v4.
- WAV rejected: check channels, sample rate, PCM encoding and 16-bit width.
- No early text: use GigaAM v4 streaming mode; `finish()` is required at EOF.
- `OverflowError`: set an application-appropriate bound or segment outside STTlab; do not retry feeding a terminated run.

See [usage](usage.md) for lifecycle and error semantics.
