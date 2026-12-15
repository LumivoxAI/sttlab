# Установка и подготовка моделей

[Обзор](index.md) · [English](../en/installation.md)

## Зависимость приложения

Поддерживаемое окружение: Linux, CPython 3.13 или 3.14. Установите [uv](https://docs.astral.sh/uv/), при необходимости создайте приложение (`uv init`), затем добавьте Git-зависимость:

```sh
uv add 'lumivox-sttlab[gigaam-v4,cpu] @ git+https://github.com/LumivoxAI/sttlab.git@master'
```

Транзитивно устанавливается Lumivox Core из Git-ветки `master`. Ветка изменяема: храните lockfile приложения или закрепляйте commit для воспроизводимой production-установки. Наличие релиза PyPI не предполагается. Для разработки библиотеки используйте [инструкцию разработчика](development.md).

## Выбор extras

| Extra | Возможности / зависимости |
| --- | --- |
| `gigaam-v4` | Динамические ONNX-графы FP32 и SentencePiece |
| `smart-turn` | Предобработка NumPy |
| `livekit-turn` | Локальный токенизатор tiktoken; SDK Agents предоставляет приложение |
| `cpu` | `onnxruntime>=1.24.1,<1.26` |
| `gpu` | `onnxruntime-gpu>=1.24.1,<1.26` |

Устанавливайте только нужные семейства и **ровно один** runtime extra для ONNX-компонентов. Базовая установка содержит NumPy 2.x, но не inference runtime. Не совмещайте `cpu` и `gpu`, включая `--all-extras`: оба предоставляют ONNX Runtime и несовместимы в uv. Чистым контрактам PCM и helper-функциям model extras не нужны.

### Локальная настройка GigaAM v4

Для streaming нужны `stream_frontend`, `stream_step` и decoder/joint выбранной головы; для batch — `encoder` и `advance`. В обоих случаях нужен токенизатор выбранной головы. Режим `both` по умолчанию требует оба набора графов. Подготовьте совместимые динамические графы FP32 и tokenizer в каталоге `v4_rnnt` по [инструкции](../llm/lumivox-sttlab/references/setup.md#gigaam-v4). Веса `.ckpt` и графы фиксированного контекста не подходят. Конструкторы не скачивают артефакты. Для проверок репозитория используйте `just v4-test <model-root> <device>` и `just v4-bench <model-root> <device> <wav>`; для GPU-сборки задайте `STTLAB_ORT=gpu`.

## CPU и CUDA

V4 использует явно выбранное устройство без fallback на CPU. Smart Turn и текстовый scorer LiveKit используют CPU. Для CUDA создайте отдельное окружение, замените `cpu` на `gpu` и установите native CUDA/cuDNN, совместимые с ONNX Runtime. Python extra не устанавливает драйвер GPU. Проверьте доступность runtime:

```sh
uv run python -c 'import onnxruntime as ort; print(ort.__version__, ort.get_available_providers())'
```

Выбор CUDA provider не доказывает выполнение всех операций на GPU: ONNX Runtime может выполнять вспомогательные операции на CPU. Для таких утверждений нужен profiling. Безопасность параллельного native inference не гарантирована; сериализуйте обращения.

## Явная загрузка артефактов

Конструкторы принимают настраиваемые локальные пути и не скачивают веса. Команда ниже явно загружает исследованную модель Smart Turn; `huggingface-hub` — инструмент загрузки, а не постоянная зависимость проекта. Сохраняйте upstream-лицензии при распространении моделей.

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

Smart Turn v3.2: `smart-turn-v3.2-cpu.onnx`, SHA-256 `2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f`. Для LiveKit Multilingual установите `livekit-turn` и один runtime. Только внутри LiveKit Agents: соблюдайте [условия лицензии и подготовьте локальный snapshot](../llm/lumivox-sttlab/references/setup.md#livekit-agents-only). SDK и Silero предоставляет приложение.

Работоспособность в исследовании не доказывает качество на ваших записях.

## Подготовка звука и диагностика

`run_wav` не ресэмплирует и не декодирует произвольные медиаформаты. Явно преобразуйте запись через FFmpeg (необязательный внешний инструмент):

```sh
ffmpeg -i input.flac -ac 1 -ar 16000 -c:a pcm_s16le recording.wav
```

- Не найден optional-модуль: установите extra модели; ONNX-моделям также нужен `cpu` или `gpu`.
- Не найден файл или несовместимы тензоры: проверьте семейство артефакта, snapshot и путь.
- CUDA недоступна: проверьте native-библиотеки и providers; для v4 STTlab не переключается незаметно на CPU.
- WAV отклонён: проверьте каналы, частоту, PCM-кодирование и разрядность 16 бит.
- Нет раннего текста: используйте streaming GigaAM v4; при EOF обязателен `finish()`.
- `OverflowError`: задайте подходящий лимит или сегментируйте снаружи STTlab; не подавайте звук в завершённый run повторно.

См. [использование](usage.md) по lifecycle и ошибкам.
