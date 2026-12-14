# Installation and model setup

[Overview](index.md) · [Русский](../ru/installation.md)

## Consumer dependency

Supported project environment: Linux, CPython 3.13 or 3.14. Install
[uv](https://docs.astral.sh/uv/), initialize your application if needed (`uv init`),
then add the Git dependency:

```sh
uv add 'lumivox-sttlab[tone,gigaam,smart-turn,cpu] @ git+https://github.com/LumivoxAI/sttlab.git@master'
```

Equivalent entry in the consuming application's `pyproject.toml` (merge with
existing dependencies), followed by `uv sync`:

```toml
[project]
dependencies = [
    "lumivox-sttlab[tone,gigaam,smart-turn,cpu] @ git+https://github.com/LumivoxAI/sttlab.git@master",
]
```

This also installs Lumivox Core from its Git `master` dependency. `master` is
mutable; commit the application's lockfile or pin a commit for reproducible
production installs. No published PyPI release is assumed. To develop the library
itself, use [development setup](development.md), not a consumer Git install.

## Select extras

| Extra | Enables / dependencies |
| --- | --- |
| `tone` | T-one resampling through `soxr>=0.5,<1` |
| `gigaam` | v3/multilingual GigaAM through `onnx-asr>=0.12,<0.13` |
| `gigaam-v4` | native v4 streaming/full-context inference with `torch==2.10.0`, `torchaudio==2.10.0`, `sentencepiece` and `omegaconf` |
| `smart-turn` | Pinned NumPy 2.3.3 and transformers 4.57.1 preprocessing |
| `cpu` | `onnxruntime>=1.24.1,<1.26` |
| `gpu` | `onnxruntime-gpu>=1.24.1,<1.26` |

Install only the model families you use, plus **exactly one** runtime extra for
ONNX components. Base installation has NumPy 2.x but no inference runtime.
Do not combine `cpu` and `gpu`, including through `--all-extras`: both provide
`onnxruntime` and uv declares them incompatible. Pure contracts/rules need no
model extras. Smart-turn pins preserve demonstrated preprocessing/score parity;
newer dependencies are not automatically compatible.

### GigaAM v4 local setup

Install `gigaam-v4` separately; it does not install or use upstream `gigaam`.
Provision the original pinned GigaAM v4 directory locally, including `v4_rnnt.ckpt`
and the selected `v4_rnnt_raw_tokenizer.model` or `v4_rnnt_e2e_tokenizer.model`.
The adapter verifies pinned hashes before checkpoint deserialization. Do not alter,
convert, or substitute artifacts. For integration tests, set `STTLAB_V4_DIR` to
that directory and optionally `STTLAB_V4_DEVICE` (`cpu` by default; `cuda` to
exercise CUDA), then run `tests/test_gigaam_v4.py` in an environment with the extra
and model files. A skipped model test is not evidence that inference works. Native
v4 has no automatic downloads; serialize inference unless concurrency safety is
independently established.

## CPU and CUDA

Constructors default to `providers=("CUDAExecutionProvider", "CPUExecutionProvider")`.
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

hf_hub_download(
    "t-tech/T-one", "model.onnx",
    revision="106f3b0b32a9e107eb613312e4ebc61ff3d53926", local_dir="data/tone",
)
snapshot_download(
    "istupakov/gigaam-multilingual-ctc-onnx",
    revision="458860e1983aef670dd9795fb6af603c82767d5d",
    allow_patterns=["config.json", "multilingual_ctc.int8.onnx", "multilingual_vocab.txt"],
    local_dir="data/gigaam/multilingual",
)
hf_hub_download(
    "pipecat-ai/smart-turn-v3", "smart-turn-v3.1-cpu.onnx",
    revision="f766f81d3cfdf7737ac64aad813d91bbfd56bf93", local_dir="data/smart-turn",
)
PY
```

Use these paths with the [examples](examples.md). For v3 Russian GigaAM, a
studied snapshot is `istupakov/gigaam-v3-onnx` at
`322c3b29492673eb7d0b434bfa9dfb8653e34d02`; choose the matching `config.json`,
vocabulary and model files for the exact model ID and quantization. RNNT needs
encoder/decoder/joint files, and large fp32 artifacts may require external
`.onnx.data` files. Do not mix model families or rename a quantized file to
pretend it is an unquantized artifact. See [API model selection](api.md).

T-one's studied model SHA-256 is
`707e4a282d5036304a0b8603ad83945840c3075f53c49911ef88c19bcc5a7d52`;
smart-turn CPU's is
`fb68d55c2d542ce79e44b12013bfd571e90df8594ab096d757198e851b0c6594`.
Research feasibility does not establish model quality on your recordings.

## Audio preparation and troubleshooting

`run_wav` does not resample or decode general media. Convert an input explicitly
with FFmpeg (optional external tool):

```sh
ffmpeg -i input.flac -ac 1 -ar 16000 -c:a pcm_s16le recording.wav
```

- Missing optional module: install the corresponding model extra and one runtime.
- Missing file or incompatible tensors: check artifact family, full snapshot and
  the explicit path; importing the library does not populate that directory.
- CUDA unavailable: inspect native libraries and available providers; force CUDA
  when CPU fallback would invalidate your deployment requirement.
- WAV rejected: check channel count, sample rate, PCM encoding and 16-bit width.
- No early text: GigaAM is batch-only; T-one emits completed phrases, not live
  partial words. Always call `finish()` at EOF.
- `OverflowError`: size a deliberate bound or segment outside STTlab; do not
  retry feeding the terminated run.

See [usage](usage.md) for all lifecycle/error semantics.
