# STTlab

[Русская документация](doc/ru/index.md) · [English documentation](doc/en/index.md)

STTlab (`lumivox-sttlab`) is an embeddable Python library for speech recognition. It provides independent batch and streaming components; applications own capture, conversion, input boundaries, scheduling and any turn-taking policy.

Input is ordered mono 16-kHz PCM S16LE **bytes**. Calls are synchronous and blocking. STTlab does not implement a voice-assistant server, transport, LLM/TTS orchestration or playback. Models and thresholds are not evaluated assistant presets.

## Start here

Install with [uv](https://docs.astral.sh/uv/) on Linux with Python 3.13 or 3.14:

```sh
uv add 'lumivox-sttlab[gigaam-v4,cpu] @ git+https://github.com/LumivoxAI/sttlab.git@master'
```

Download a compatible model separately; constructors use local paths and do not download weights. With the [dynamic v4 graphs and e2e tokenizer](doc/en/installation.md) in `/models/gigaam/v4_rnnt`:

```python
from lumivox_sttlab import run_wav
from lumivox_sttlab.gigaam_v4 import GigaamV4

model = GigaamV4("/models/gigaam/v4_rnnt", device="cpu", head="e2e", mode="streaming")
recognizer = model.streaming(future_context_ms=320)
for transcript in run_wav(recognizer, "recording.wav", max_samples=16_000 * 25):
    print(transcript.text)
```

The file must be uncompressed mono 16-kHz 16-bit PCM WAV. For a complete PCM segment already held by the application, use `recognize(pcm)` directly; batch recognition returns one final `Transcript`. The caller enforces any application size cap before inference. GigaAM v4 is optional (`gigaam-v4` plus `cpu` or `gpu`), uses local ONNX graphs and a tokenizer, and requires explicit `head="raw"` or `head="e2e"`. See [installation](doc/en/installation.md) and [examples](doc/en/examples.md).

Smart Turn v3.2 and LiveKit Agents multilingual text scoring are optional independent turn-scoring integrations; STTlab does not make endpoint decisions. See [examples](doc/en/examples.md#turn-scoring).

## Documentation

| Section | English | Русский |
| --- | --- | --- |
| Overview | [Overview](doc/en/index.md) | [Обзор](doc/ru/index.md) |
| Dependencies, CPU/CUDA, model downloads | [Installation](doc/en/installation.md) | [Установка](doc/ru/installation.md) |
| Audio, runs and integration | [Usage](doc/en/usage.md) | [Использование](doc/ru/usage.md) |
| Constructors and recognition contracts | [API reference](doc/en/api.md) | [Справочник API](doc/ru/api.md) |
| Recognition and optional turn scoring examples | [Examples](doc/en/examples.md) | [Примеры](doc/ru/examples.md) |
| Workspace and contribution workflow | [Development](doc/en/development.md) | [Разработка](doc/ru/development.md) |

For coding agents: install the entire [project skill directory](doc/llm/lumivox-sttlab/), including `references/`. Start with [SKILL.md](doc/llm/lumivox-sttlab/SKILL.md) for setup, API examples and verification. Project design and pending work: [architecture](.agent/architecture.md), [open decisions](.agent/open-questions.md), [task tracker](.agent/tasks/README.md).

License: [Apache-2.0](LICENSE). Model artifacts retain their own upstream licenses.
