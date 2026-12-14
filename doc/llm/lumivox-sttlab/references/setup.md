# Set up a Python consumer

Use Linux, CPython 3.13 or 3.14 and a project environment. The base package includes NumPy and Lumivox Core from Git, not model weights. Pin Git revisions for reproducibility; `master` is mutable. For a local checkout use `uv add --editable '/path/to/sttlab[gigaam-v4,cpu]'` instead of the Git command. If the consumer workspace supplies Core locally, configure its root uv source override for `lumivox-core` rather than resolving two copies.

## GigaAM v4

Install exactly one runtime for **all** models. Set `MODELS` to an absolute directory outside source trees and `SKILL` to this installed skill directory.

```bash
uv add 'lumivox-sttlab[gigaam-v4,cpu] @ git+https://github.com/LumivoxAI/sttlab.git@master'
export STTLAB_V4_DIR="$MODELS/gigaam/v4_rnnt" STTLAB_V4_HEAD=e2e STTLAB_V4_DEVICE=cpu
uv run python -c 'import onnxruntime as ort; print(ort.__version__, ort.get_available_providers())'
```

For CUDA replace `cpu` with `gpu` in the dependency, set `STTLAB_V4_DEVICE=cuda`, and supply the driver, CUDA 12 and cuDNN 9 libraries on the loader path for ORT GPU 1.25.1. GPU builds also supply the CPU provider for both turn scorers. Do not mix wheels, even through application dependencies. A listed CUDA provider does not guarantee successful initialization or placement of every node. V4 requires the selected device; never retry implicitly on CPU.

For application-managed PyPI CUDA libraries, call `onnxruntime.preload_dlls(directory="")` before constructing models instead of setting the loader path. `device="cuda"` targets the encoder and streaming frontend; NumPy audio features and greedy decoding stay on CPU. Cache tensors remain on the encoder device between packets.

Pass the **parent** of `onnx/`. Deploy the pinned dynamic FP32 export, not a checkpoint or fixed-context graph. For `head` equal to `raw` or `e2e`, keep `onnx/v4_rnnt_dynamic_{head}_tokenizer.model` and the following `onnx/v4_rnnt_dynamic_{graph}.onnx` files:

| `mode` | Graph names |
| --- | --- |
| `streaming` | `stream_frontend`, `stream_step`, `{head}_decoder`, `{head}_joint` |
| `batch` | `encoder`, `advance` |
| `both` (default) | Union of the two rows |

Only those files are required; export JSON/YAML is not read. A full export works in any mode. STTlab verifies the selected files before session creation; it never downloads or exports. `FileNotFoundError` names a missing file; `ValueError` with `SHA-256` names a mismatched one.

If absent, provision once in an isolated environment (Bash, Linux x86-64, Python 3.13, several GiB free). Start with **no** `onnx/` in the destination. Do not install export dependencies in the application. The [exporter](../scripts/export_v4.py) checks publisher input hashes before loading.

```bash
set -euo pipefail
work=$(mktemp -d)
mkdir -p "$STTLAB_V4_DIR"
for f in v4_rnnt.ckpt v4_rnnt_raw_tokenizer.model v4_rnnt_e2e_tokenizer.model; do
  test -f "$STTLAB_V4_DIR/$f" || curl -fSL --remove-on-error "https://cdn.chatwm.opensmodel.sberdevices.ru/GigaAM/$f" -o "$STTLAB_V4_DIR/$f"
done
curl -fsSL https://codeload.github.com/salute-developers/GigaAM/tar.gz/323ca6982c2238f9a7dd728e769dce09e1bcb908 | tar xz -C "$work" --strip-components=1
uv venv --python 3.13 "$work/env"
py="$work/env/bin/python"
uv pip install --python "$py" torch==2.10.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python "$py" numpy==2.5.3 hydra-core==1.3.7 omegaconf==2.3.1 sentencepiece==0.2.2 soundfile==0.14.0 tqdm==4.70.1 onnx==1.19.1 ml-dtypes==0.7.0
PYTHONPATH="$work" "$py" "$SKILL/scripts/export_v4.py" "$STTLAB_V4_DIR"
```

Run the [batch and streaming example](recognition.md) from the application environment. On SHA mismatch check the pinned export versions and filenames; never bypass verification.

## GigaAM multilingual ONNX CTC

Combine `gigaam` with exactly one ONNX runtime extra: `cpu` (`onnxruntime`) or `gpu` (`onnxruntime-gpu`), never both. For example:

```sh
uv add 'lumivox-sttlab[gigaam,cpu] @ git+https://github.com/LumivoxAI/sttlab.git@master'
```

The `gigaam` extra installs onnx-asr. Choose one runtime explicitly: `cpu` for CPU inference, or `gpu` for CUDA-enabled ONNX Runtime. No constructor downloads weights. Provision the selected model artifacts separately, preserving filenames; use `hf_hub_download(repo, filename, revision=rev, local_dir=directory)` from `huggingface_hub` or fetch `https://huggingface.co/<repo>/resolve/<rev>/<filename>` with redirects enabled.

- Multilingual CTC: `istupakov/gigaam-multilingual-ctc-onnx` revision `458860e1983aef670dd9795fb6af603c82767d5d`, with `config.json`, `multilingual_vocab.txt`, and `multilingual_ctc.int8.onnx`; instantiate `Gigaam("gigaam-multilingual-ctc", directory, quantization="int8")`.
- Multilingual large CTC: use the `istupakov/gigaam-multilingual-large-ctc-onnx` directory with `Gigaam("gigaam-multilingual-large-ctc", directory)` for unquantized weights.

`Gigaam` defaults to CUDA then CPU. Pass `providers=["CUDAExecutionProvider"]` to prevent CPU fallback or `["CPUExecutionProvider"]` to force CPU. Check `.provider`; it does not prove node placement. An invalid list or no available candidate raises `ValueError`; if every attempted initialization fails, inspect the `RuntimeError` cause. Compare `onnxruntime.get_available_providers()` with the request and check driver, CUDA/cuDNN and artifacts.

## Local turn scores — choose one

Choose one runtime as above. Both scorers require CPUExecutionProvider. Provision online once, then use [turn examples](turn.md) offline.

### Pipecat Smart Turn v3.2 CPU INT8

No Agents or VAD dependency. NumPy preprocessing. Use the exact file, not renamed v3.1 weights.

```bash
set -eu
uv add 'lumivox-sttlab[smart-turn,cpu] @ git+https://github.com/LumivoxAI/sttlab.git@master'
mkdir -p "$MODELS/smart-turn"
export STTLAB_SMART_MODEL="$MODELS/smart-turn/smart-turn-v3.2-cpu.onnx"
test -f "$STTLAB_SMART_MODEL" || curl -fSL --remove-on-error https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/main/smart-turn-v3.2-cpu.onnx -o "$STTLAB_SMART_MODEL"
printf '%s  %s\n' 2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f "$STTLAB_SMART_MODEL" | sha256sum -c -
```

### LiveKit Agents only

Require acceptance of the [LiveKit Model License §3](https://huggingface.co/livekit/turn-detector/blob/v0.4.1-intl/LICENSE) before provisioning. Use only with LiveKit Agents, including tests. Do not redistribute or use the model or outputs to improve other models. The application supplies the SDK, not STTlab. No plugin or Hub is needed for scoring. Provision the multilingual `v0.4.1-intl` snapshot:

```bash
set -eu
uv add 'lumivox-sttlab[livekit-turn,cpu] @ git+https://github.com/LumivoxAI/sttlab.git@master' livekit-agents==1.9.5 livekit==1.2.1
rev=87e35fcb1e60a569bea70346191c4886ea92e281
export STTLAB_LIVEKIT_DIR="$MODELS/livekit/$rev"
mkdir -p "$STTLAB_LIVEKIT_DIR/onnx"
for f in onnx/model_q8.onnx languages.json tokenizer.json; do
  test -f "$STTLAB_LIVEKIT_DIR/$f" || curl -fSL --remove-on-error "https://huggingface.co/livekit/turn-detector/resolve/$rev/$f" -o "$STTLAB_LIVEKIT_DIR/$f"
done
```

Reuse an existing local snapshot directory directly, keeping any cache symlinks intact. The scorer validates the pinned assets. Do not pass `HF_HOME` or a repository ID.

**Silero conflict:** `livekit-plugins-silero==1.9.5` requests the CPU `onnxruntime>=1.18` distribution by name. Prefer CPU when possible. In a dedicated **GPU-only uv application** whose callers all support the GPU wheel's CPU provider, explicitly depend on `gpu` and add `override-dependencies = ["onnxruntime; sys_platform == 'never'"]` under root `[tool.uv]` (merge existing overrides). This intentionally bypasses Silero's metadata requirement. Re-lock into a fresh environment and verify `uv pip list` has only `onnxruntime-gpu`, then exercise Silero CPU and ASR CUDA. Never apply this override to CPU deployments.
