# Set up a consumer

STTlab requires CPython 3.13 or 3.14 on Linux. Core dependencies come from mutable Git `master` branches; do not assume a PyPI release exists. The default installation contains NumPy and Lumivox Core. Select the model extra(s) you need and exactly one ONNX Runtime extra:

| Extra | Adds | Needed for |
| --- | --- | --- |
| `tone` | soxr | T-one streaming recognizer |
| `gigaam` | onnx-asr | GigaAM batch recognizer |
| `smart-turn` | pinned Transformers/NumPy feature extraction | SmartTurn scorer |
| `cpu` | onnxruntime | CPU inference |
| `gpu` | onnxruntime-gpu | CUDA inference |

`cpu` and `gpu` are mutually exclusive. Extras do not download model artifacts: supply local ONNX/model directories or files as appropriate. GPU availability and driver compatibility are the host's responsibility.

## Standalone consumer

Declare STTlab directly in the consumer's `pyproject.toml`; merge extras to match used components. This example installs all three components with CPU inference:

```toml
[project]
dependencies = [
  "lumivox-sttlab[tone,gigaam,smart-turn,cpu] @ git+https://github.com/LumivoxAI/sttlab.git@master",
]
```

For CUDA replace `cpu` with `gpu`, never include both. The package's own `lumivox-core @ git+https://github.com/LumivoxAI/core.git@master` dependency supplies Core. Then run `uv sync`. Pin a commit in deployments that require reproducibility; `master` is mutable.

## Monorepo workspace

When STTlab is a workspace member, use the workspace's local source override for Core rather than resolving a separate Core Git checkout. In this repository the root configuration declares `override-dependencies = ["lumivox-core"]` and `sources.lumivox-core = { workspace = true }`; the workspace includes STTlab as a member. For the documented root workflow, create the shared environment and sync the selected extras:

```sh
cd "$(uv workspace dir)" && uv venv --allow-existing --python /usr/bin/python3 --system-site-packages
uv sync --python /usr/bin/python3 --all-packages --all-groups --all-extras --no-extra gpu
```

Do not omit `--no-extra gpu`: the two runtimes conflict. System packages support sibling projects; STTlab itself needs neither GStreamer nor a logger argument.

## GigaAM v4 optional extra and artifacts

Install `gigaam-v4` to get native PyTorch v4 inference (`torch==2.10.0`,
`torchaudio==2.10.0`, SentencePiece and OmegaConf). This is separate from the
`gigaam` extra for onnx-asr v3; do not install/use upstream GigaAM. The adapter
requires the original pinned local v4 model directory, verifies checkpoint and
selected tokenizer hashes before deserialization, and never downloads artifacts.
Choose `GigaamV4(path, device="cpu"|"cuda", head="raw"|"e2e")`. Model tests use
`STTLAB_V4_DIR` and `STTLAB_V4_DEVICE` (default `cpu`); run
`tests/test_gigaam_v4.py` only when the model files and extra are installed.
Skipped tests provide no evidence of model inference. See
[recognition reference](recognition.md) for batch/stream migration and output semantics.
## Local artifacts and provider errors

Use application-configured paths. For a known compatible CPU setup, fetch only the required Hugging Face files with `hf_hub_download(repo, filename, revision=rev, local_dir=directory)` from `huggingface_hub` (a separate provisioning tool):

- Tone: `t-tech/T-one` revision `106f3b0b32a9e107eb613312e4ebc61ff3d53926`, `model.onnx`. Pass the file.
- Gigaam: `istupakov/gigaam-multilingual-ctc-onnx` revision `458860e1983aef670dd9795fb6af603c82767d5d`, `config.json`, `multilingual_vocab.txt`, `multilingual_ctc.int8.onnx`. Pass `Gigaam("gigaam-multilingual-ctc", directory, quantization="int8")`.
- SmartTurn: `pipecat-ai/smart-turn-v3` revision `f766f81d3cfdf7737ac64aad813d91bbfd56bf93`, `smart-turn-v3.1-cpu.onnx`. Pass the file and a nonempty `source=`.

All default to CUDA then CPU. Pass `providers=["CUDAExecutionProvider"]` to forbid library-level CPU fallback, or `["CPUExecutionProvider"]` to force CPU. Check `.provider`; it does not prove node placement. An invalid list or no available candidate raises `ValueError`; if every attempted initialization fails, inspect the `RuntimeError` cause for the last failure. Compare `onnxruntime.get_available_providers()` with the request and check driver, CUDA/cuDNN and artifact compatibility.
