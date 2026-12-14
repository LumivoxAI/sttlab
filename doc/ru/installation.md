# Установка и подготовка моделей

[Обзор](index.md) · [English](../en/installation.md)

## Зависимость приложения

Поддерживаемое окружение: Linux, CPython 3.13 или 3.14. Установите
[uv](https://docs.astral.sh/uv/), при необходимости создайте приложение (`uv init`),
затем добавьте Git-зависимость:

```sh
uv add 'lumivox-sttlab[gigaam,gigaam-v4,smart-turn,cpu] @ git+https://github.com/LumivoxAI/sttlab.git@master'
```

Эквивалентная запись в `pyproject.toml` приложения (объедините с существующими
зависимостями), после которой выполните `uv sync`:

```toml
[project]
dependencies = [
    "lumivox-sttlab[gigaam,gigaam-v4,smart-turn,cpu] @ git+https://github.com/LumivoxAI/sttlab.git@master",
]
```

Транзитивно устанавливается Lumivox Core из Git-ветки `master`. Ветка изменяема:
храните lockfile приложения или закрепляйте commit для воспроизводимого production.
Наличие опубликованного релиза PyPI не предполагается. Для разработки самой
библиотеки используйте [инструкцию разработчика](development.md), а не Git-установку
потребителя.

## Выбор extras
Устанавливайте только нужные семейства моделей и **ровно один** runtime extra для
ONNX-компонентов. Базовая установка содержит NumPy 2.x, но не inference runtime.

| Extra | Возможности / зависимости |
| --- | --- |
| `gigaam` | два мультиязычных ONNX CTC-варианта через `onnx-asr>=0.12,<0.13` |
| `gigaam-v4` | Динамические ONNX-графы FP32, SentencePiece |
| `smart-turn` | Предобработка NumPy, без дополнительных зависимостей |
| `livekit-turn` | Локальный токенизатор tiktoken, SDK устанавливает приложение |
| `cpu` | `onnxruntime>=1.24.1,<1.26` |
| `gpu` | `onnxruntime-gpu>=1.24.1,<1.26` |

Устанавливайте только нужные семейства моделей и **ровно один** runtime extra для
ONNX-компонентов. Базовая установка содержит NumPy 2.x, но не inference runtime.
Не совмещайте `cpu` и `gpu`, в том числе через `--all-extras`: оба предоставляют
`onnxruntime`, и uv считает их несовместимыми. Чистым контрактам и правилам model
extras не нужны.

### Локальная настройка GigaAM v4

Для streaming нужны `stream_frontend`, `stream_step` и decoder/joint выбранной головы; для batch — `encoder` и `advance`. В обоих случаях нужен токенизатор выбранной головы, но не метаданные экспорта. Режим `both` (по умолчанию) требует оба набора графов. Для проверок в репозитории используйте полный экспорт с обеими головами: `just v4-test <model-root> <device>` и `just v4-bench <model-root> <device> <wav>` (минимум шесть секунд моно PCM16, 16 кГц). Для GPU-сборки задайте `STTLAB_ORT=gpu`.

Передайте каталог `v4_rnnt`, содержащий `onnx/` с динамическими графами FP32 и токенизаторами. [Подготовка и проверка](../llm/lumivox-sttlab/references/setup.md#gigaam-v4) выполняются отдельно от приложения. Веса `.ckpt` и графы фиксированного контекста не подходят. Задайте `STTLAB_V4_DIR` и `STTLAB_V4_DEVICE=cpu` или `cuda` для модельных тестов.

## CPU и CUDA

V4 требует явно выбранное устройство. Оба детектора используют CPU provider и в сборке `gpu`. Только для CTC по умолчанию действует
`providers=("CUDAExecutionProvider", "CPUExecutionProvider")`: перебирают доступные
providers по порядку, пробуя следующий при ошибке инициализации. Передайте
`providers=["CPUExecutionProvider"]` для CPU или
`providers=["CUDAExecutionProvider"]` для обязательной CUDA без fallback библиотеки
на CPU. Выбранный provider доступен в `.provider`.

Для CUDA создайте отдельное окружение, замените `cpu` на `gpu` и установите native
CUDA/cuDNN, совместимые с выбранным ONNX Runtime. Python extra не устанавливает
драйвер GPU. Диагностика доступности:

```sh
uv run python -c 'import onnxruntime as ort; print(ort.__version__, ort.get_available_providers())'
```

Выбор CUDA provider не доказывает выполнение всех операций на GPU: ONNX Runtime
может выполнять вспомогательные операции на CPU. Для таких утверждений нужен
profiling. Безопасность одновременного inference ещё не гарантирована;
сериализуйте обращения.

## Явная загрузка артефактов

Конструкторы принимают настраиваемые локальные пути и не скачивают веса.
Команды ниже явно загружают исследованные артефакты. Оставьте только вызовы для
нужных моделей. `huggingface-hub` здесь — инструмент скачивания, а не новая
постоянная зависимость проекта. В checkout используйте игнорируемый `data/`;
приложение может выбрать любой каталог. Сохраняйте upstream-лицензии при
распространении моделей.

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

Используйте пути в [примерах](examples.md). Для мультиязычных CTC-моделей выберите
`config.json`, словарь и ONNX-файлы для нужной модели и квантизации.
Большие FP32-модели могут требовать внешние `.onnx.data`.
Не смешивайте семейства и не переименовывайте quantized-файл, выдавая его за
обычный. См. [выбор модели в API](api.md).

Smart Turn v3.2 CPU INT8: `smart-turn-v3.2-cpu.onnx`, SHA-256
`2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f`.
Для Multilingual установите `livekit-turn` и один runtime. Только внутри LiveKit Agents: [лицензия, snapshot и конфликт Silero с GPU](../llm/lumivox-sttlab/references/setup.md#livekit-agents-only). SDK и Silero устанавливает приложение.

Работоспособность в исследовании не доказывает качество на ваших записях.

## Подготовка звука и диагностика

`run_wav` не ресэмплирует и не декодирует произвольные медиаформаты. Явно
преобразуйте запись через FFmpeg (необязательный внешний инструмент):

```sh
ffmpeg -i input.flac -ac 1 -ar 16000 -c:a pcm_s16le recording.wav
```

- Не найден optional-модуль: установите extra модели; `cpu` или `gpu` нужны только для ONNX.
- Не найден файл или несовместимы тензоры: проверьте семейство, полноту snapshot
  и путь; импорт библиотеки не заполняет каталог моделями.
- CUDA недоступна: проверьте native-библиотеки и providers; требуйте CUDA явно,
  если fallback на CPU нарушит условия развёртывания.
- WAV отклонён: проверьте каналы, частоту, PCM-кодирование и разрядность 16 бит.
- Нет раннего текста: мультиязычные модели CTC работают только с целым сегментом.
  Для частей слов используйте `streaming` у v4, а `recognize` — для full-context.
  В конце потока вызывайте `finish()`.
- `OverflowError`: задайте обоснованный лимит или сегментируйте снаружи STTlab;
  не повторяйте подачу в уже завершённый запуск.

Все правила lifecycle и ошибок описаны в [использовании](usage.md).
