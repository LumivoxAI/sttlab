# STTlab

[Русская документация](doc/ru/index.md) · [English documentation](doc/en/index.md)

STTlab (`lumivox-sttlab`) is an embeddable Python library for speech recognition,
turn signals and configurable trigger rules. Load models once; use complete-segment
`recognize(pcm)` for batch backends or create an independent bounded run for streaming.

- **T-one:** streaming Russian recognition with completed phrases and EOF flush;
  not revisable within-phrase partial hypotheses.
- **GigaAM:** v3 and multilingual ONNX batch recognition, plus optional native-PyTorch
  GigaAM v4 RNN-T streaming and full-context recognition.
- **Turn components:** sample-time silence tracking, attributed scores, pure rules
  and an experimental smart-turn v3.1 acoustic scorer.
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
uv add 'lumivox-sttlab[gigaam,gigaam-v4,cpu] @ git+https://github.com/LumivoxAI/sttlab.git@master'
```

Download a compatible model separately; constructors use local paths and do not
download weights. With an int8 multilingual CTC snapshot in `/models/gigaam`:

```python
from lumivox_sttlab import run_wav
from lumivox_sttlab.gigaam import Gigaam

recognizer = Gigaam(
    "gigaam-multilingual-ctc", "/models/gigaam",
    quantization="int8", providers=["CPUExecutionProvider"],
)
for transcript in run_wav(recognizer, "recording.wav", max_samples=16_000 * 25):
    print(transcript.text)
```

The file must be uncompressed mono 16-kHz 16-bit PCM WAV. The example's 25-second
limit is an application choice, not a recommended model or endpoint setting.

For a complete PCM segment already held by the application, batch recognizers use
`recognize(pcm)` directly and return one final `Transcript`; no manual run, chunking,
or size bound is needed. The caller must enforce any application cap before inference.
GigaAM v4 is optional (`gigaam-v4` extra), uses local checkpoint/tokenizer files, and
requires explicit `head="raw"` or `head="e2e"`; see [installation](doc/en/installation.md)
and [examples](doc/en/examples.md).

## Documentation

| Section | English | Русский |
| --- | --- | --- |
| Overview and reading guide | [Overview](doc/en/index.md) | [Обзор](doc/ru/index.md) |
| Dependencies, CPU/CUDA, model downloads | [Installation](doc/en/installation.md) | [Установка](doc/ru/installation.md) |
| Audio, runs, lifecycle and integration | [Usage](doc/en/usage.md) | [Использование](doc/ru/usage.md) |
| Constructors, methods, events and rules | [API reference](doc/en/api.md) | [Справочник API](doc/ru/api.md) |
| File, streaming and composition examples | [Examples](doc/en/examples.md) | [Примеры](doc/ru/examples.md) |
| Workspace, checks and contribution workflow | [Development](doc/en/development.md) | [Разработка](doc/ru/development.md) |

For coding agents: [project skill](doc/llm/lumivox-sttlab/SKILL.md), with focused
API and setup references. Project design and pending work:
[architecture](.agent/architecture.md), [open decisions](.agent/open-questions.md),
[task tracker](.agent/tasks/README.md).

License: [Apache-2.0](LICENSE). Model artifacts retain their own upstream licenses.
