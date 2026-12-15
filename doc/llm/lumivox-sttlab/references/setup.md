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

## Optional diagnostics

Pass the application's Core `Logger` as `logger=log` at construction only. `model_loaded` includes `model`, `duration_ms` and `provider` (activated encoder provider for v4), plus v4 `head` and `mode`. `model_load_failed` carries `model`, `stage` and a safe `category`; the original exception still propagates. No packet events. Keep paths, exception text, audio, messages and transcripts out of bound context too.

## Local turn scores

Both scorers require CPUExecutionProvider. Provision online once, then use the examples below offline. The library provides model scores; the application owns endpoint policy and deciding when to commit a turn.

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

Set `WAV` to a current-turn mono PCM16 16 kHz WAV. Run `uv run --offline python "$SKILL/scripts/smart_turn_wav.py" "$STTLAB_SMART_MODEL" "$WAV"` and expect a raw probability. Use `from lumivox_sttlab.smart_turn import SmartTurn`, then `scorer = SmartTurn(path, threads=1, logger=None)` and `scorer.score(pcm)`. Supply nonempty, even-length PCM bytes, including real pauses. Only the last eight seconds are used, left padded when shorter. On continuation, discard stale results and rescore updated turn audio, not just the suffix. Reset the caller buffer at turn boundaries. Use a positive integer thread count. Missing or corrupt weights and unavailable CPU execution are errors, never scores.

### LiveKit Agents only

Require acceptance of the [LiveKit Model License §3](https://huggingface.co/livekit/turn-detector/blob/v0.4.1-intl/LICENSE) before provisioning. Use only with LiveKit Agents, including tests. Do not redistribute or use the model or outputs to improve other models. The application supplies the SDK, not STTlab. No plugin or Hub is needed for scoring. This scorer returns a score; application policy decides whether and when to commit a turn. Provision the multilingual `v0.4.1-intl` snapshot:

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

Run `uv run --offline python "$SKILL/scripts/livekit_turn_smoke.py" "$STTLAB_LIVEKIT_DIR" "Готово."` inside the provisioned environment. Expect `ru threshold=... score=...` from an offline Agents test job. In an Agents job use `from lumivox_sttlab.livekit_turn import Multilingual`, then `detector = Multilingual(snapshot_dir, logger=None)`. Pass ordered `(role, text)` pairs ending with the current cumulative segment final to `detector.score(messages)`, not a partial. It keeps six nonempty user/assistant messages before merging adjacent roles and uses the last 128 tokens. `detector.threshold(language)` returns the asset threshold or `None` for unsupported languages; never invent a fallback. Empty dialogue is an error. This is not an SDK turn detector. Only LiveKit commits turns and schedules replies.

For either scorer, load once, serialize blocking calls off the event loop, and release the instance after pending work finishes. The application owns any VAD, buffering, scheduling and stale-result cancellation.

**Silero conflict:** `livekit-plugins-silero==1.9.5` requests the CPU `onnxruntime>=1.18` distribution by name. Prefer CPU when possible. In a dedicated **GPU-only uv application** whose callers all support the GPU wheel's CPU provider, explicitly depend on `gpu` and add `override-dependencies = ["onnxruntime; sys_platform == 'never'"]` under root `[tool.uv]` (merge existing overrides). This intentionally bypasses Silero's metadata requirement. Re-lock into a fresh environment and verify `uv pip list` has only `onnxruntime-gpu`, then exercise Silero CPU and ASR CUDA. Never apply this override to CPU deployments.
