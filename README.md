# STTlab

[Русская документация](doc/ru/index.md) · [English documentation](doc/en/index.md)

STTlab (`lumivox-sttlab`) is an embeddable Python library for speech recognition,
turn signals and configurable trigger rules. Load models once; use complete-segment
`recognize(pcm)` for batch backends or create an independent bounded run for streaming.

- **GigaAM:** dynamic ONNX Runtime v4 for streaming, full-context recognition, or either path alone;
  two multilingual ONNX CTC variants for batch recognition.
- **Turn components:** sample-time silence tracking, attributed scores, pure rules,
  a local CPU Smart Turn v3.2 acoustic scorer and an optional LiveKit Agents
  multilingual text turn detector.
- **Composition:** two experimental synchronous recipes with ordered, attributed
  events, rather than a generic graph engine.

Input is ordered mono 16-kHz PCM S16LE **bytes**. Calls are synchronous and blocking;
applications own capture, conversion, input boundaries and worker/async integration.
STTlab does not implement a voice-assistant server, transport, LLM/TTS orchestration
or playback. Models and thresholds are not evaluated assistant presets. Public API
stabilization and simultaneous native inference guarantees remain pending.

## Start here

Install with [uv](https://docs.astral.sh/uv/) on Linux with Python 3.13 or 3.14:

```sh
uv add 'lumivox-sttlab[gigaam-v4,cpu] @ git+https://github.com/LumivoxAI/sttlab.git@master'
```

Download a compatible model separately; constructors use local paths and do not
download weights. With the [dynamic v4 graphs and e2e tokenizer](doc/en/installation.md) in `/models/gigaam/v4_rnnt`:

```python
from lumivox_sttlab import run_wav
from lumivox_sttlab.gigaam_v4 import GigaamV4

model = GigaamV4("/models/gigaam/v4_rnnt", device="cpu", head="e2e", mode="streaming")
recognizer = model.streaming(future_context_ms=320)
for transcript in run_wav(recognizer, "recording.wav", max_samples=16_000 * 25):
    print(transcript.text)
```

The file must be uncompressed mono 16-kHz 16-bit PCM WAV. The example's 25-second
limit is an application choice, not a recommended model or endpoint setting.

For a complete PCM segment already held by the application, batch recognizers use
`recognize(pcm)` directly and return one final `Transcript`; no manual run, chunking,
or size bound is needed. The caller must enforce any application cap before inference.
GigaAM v4 is optional (`gigaam-v4` plus `cpu` or `gpu`), uses local ONNX graphs and a tokenizer, and
requires explicit `head="raw"` or `head="e2e"`. Use `mode="streaming"` or `mode="batch"` to require only that path's assets; the default `mode="both"` preserves existing behavior. See [installation](doc/en/installation.md)
and [examples](doc/en/examples.md).

## Documentation

| Section | English | Русский |
| --- | --- | --- |
| Overview and reading guide | [Overview](doc/en/index.md) | [Обзор](doc/ru/index.md) |
| Dependencies, CPU/CUDA, model downloads | [Installation](doc/en/installation.md) | [Установка](doc/ru/installation.md) |
| Audio, runs, lifecycle and integration | [Usage](doc/en/usage.md) | [Использование](doc/ru/usage.md) |
| Constructors, methods, events and rules | [API reference](doc/en/api.md) | [Справочник API](doc/ru/api.md) |
| Local Smart Turn and LiveKit Agents turn detection | [Turn examples](doc/en/examples.md#turn-detection) | [Примеры turn detection](doc/ru/examples.md#turn-detection) |
| File, streaming and composition examples | [Examples](doc/en/examples.md) | [Примеры](doc/ru/examples.md) |
| Workspace, checks and contribution workflow | [Development](doc/en/development.md) | [Разработка](doc/ru/development.md) |

For coding agents: install the entire [project skill directory](doc/llm/lumivox-sttlab/),
including `references/`. Start with [SKILL.md](doc/llm/lumivox-sttlab/SKILL.md)
for setup, API examples and verification. Project design and pending work:
[architecture](.agent/architecture.md), [open decisions](.agent/open-questions.md),
[task tracker](.agent/tasks/README.md).

License: [Apache-2.0](LICENSE). Model artifacts retain their own upstream licenses.
