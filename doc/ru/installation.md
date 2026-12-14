# Установка и подготовка моделей

[Обзор](index.md) · [English](../en/installation.md)

## Зависимость приложения

Поддерживаемое окружение: Linux, CPython 3.13 или 3.14. Установите
[uv](https://docs.astral.sh/uv/), при необходимости создайте приложение (`uv init`),
затем добавьте Git-зависимость:

```sh
uv add 'lumivox-sttlab[tone,gigaam,smart-turn,cpu] @ git+https://github.com/LumivoxAI/sttlab.git@master'
```

Эквивалентная запись в `pyproject.toml` приложения (объедините с существующими
зависимостями), после которой выполните `uv sync`:

```toml
[project]
dependencies = [
    "lumivox-sttlab[tone,gigaam,smart-turn,cpu] @ git+https://github.com/LumivoxAI/sttlab.git@master",
]
```

Транзитивно устанавливается Lumivox Core из Git-ветки `master`. Ветка изменяема:
храните lockfile приложения или закрепляйте commit для воспроизводимого production.
Наличие опубликованного релиза PyPI не предполагается. Для разработки самой
библиотеки используйте [инструкцию разработчика](development.md), а не Git-установку
потребителя.

## Выбор extras

| Extra | Возможности / зависимости |
| --- | --- |
| `tone` | Ресэмплинг T-one через `soxr>=0.5,<1` |
| `gigaam` | v3/multilingual GigaAM через `onnx-asr>=0.12,<0.13` |
| `gigaam-v4` | native streaming/full-context v4: `torch==2.10.0`, `torchaudio==2.10.0`, `sentencepiece`, `omegaconf` |
| `smart-turn` | Закреплённые NumPy 2.3.3 и transformers 4.57.1 для preprocessing |
| `cpu` | `onnxruntime>=1.24.1,<1.26` |
| `gpu` | `onnxruntime-gpu>=1.24.1,<1.26` |

Устанавливайте только нужные семейства моделей и **ровно один** runtime extra для
ONNX-компонентов. Базовая установка содержит NumPy 2.x, но не inference runtime.
Не совмещайте `cpu` и `gpu`, в том числе через `--all-extras`: оба предоставляют
`onnxruntime`, и uv считает их несовместимыми. Чистым контрактам и правилам model
extras не нужны. Версии smart-turn сохраняют проверенное соответствие признаков
и scores; более новые зависимости не считаются автоматически совместимыми.

### Локальная настройка GigaAM v4

Отдельно установите `gigaam-v4`; он не устанавливает и не использует upstream `gigaam`.
Локально подготовьте исходный pinned-каталог v4 с `v4_rnnt.ckpt` и tokenizer выбранной
головы: `v4_rnnt_raw_tokenizer.model` или `v4_rnnt_e2e_tokenizer.model`. Adapter
проверяет хеши до десериализации checkpoint. Не изменяйте и не подменяйте файлы.
Для модельных тестов задайте `STTLAB_V4_DIR`, при необходимости `STTLAB_V4_DEVICE`
(по умолчанию `cpu`; `cuda` для CUDA), затем выполните `tests/test_gigaam_v4.py`
в среде с extra и весами. Пропущенный тест не подтверждает работоспособность.
Автозагрузки нет; не считайте параллельный inference безопасным без отдельной проверки.

## CPU и CUDA

По умолчанию конструкторы используют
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

### Локальная настройка GigaAM v4

Отдельно установите `gigaam-v4`; он не устанавливает и не использует upstream `gigaam`.
Локально подготовьте исходный pinned-каталог v4 с `v4_rnnt.ckpt` и tokenizer выбранной
головы: `v4_rnnt_raw_tokenizer.model` или `v4_rnnt_e2e_tokenizer.model`. Adapter
проверяет хеши до десериализации checkpoint. Не изменяйте и не подменяйте файлы.
Для модельных тестов задайте `STTLAB_V4_DIR`, при необходимости `STTLAB_V4_DEVICE`
(по умолчанию `cpu`; `cuda` для CUDA), затем выполните `tests/test_gigaam_v4.py`
в среде с extra и весами. Пропущенный тест не подтверждает работоспособность.
Автозагрузки нет; не считайте параллельный inference безопасным без отдельной проверки.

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

Используйте пути в [примерах](examples.md). Для русских v3 GigaAM исследован
snapshot `istupakov/gigaam-v3-onnx` с revision
`322c3b29492673eb7d0b434bfa9dfb8653e34d02`. Выбирайте соответствующие `config.json`,
словарь и файлы конкретного model ID и quantization. Для RNNT нужны
encoder/decoder/joint; большие fp32-модели могут требовать внешние `.onnx.data`.
Не смешивайте семейства и не переименовывайте quantized-файл, выдавая его за
обычный. См. [выбор модели в API](api.md).

SHA-256 исследованной модели T-one:
`707e4a282d5036304a0b8603ad83945840c3075f53c49911ef88c19bcc5a7d52`;
smart-turn CPU:
`fb68d55c2d542ce79e44b12013bfd571e90df8594ab096d757198e851b0c6594`.
Работоспособность в исследовании не доказывает качество на ваших записях.

## Подготовка звука и диагностика

`run_wav` не ресэмплирует и не декодирует произвольные медиаформаты. Явно
преобразуйте запись через FFmpeg (необязательный внешний инструмент):

```sh
ffmpeg -i input.flac -ac 1 -ar 16000 -c:a pcm_s16le recording.wav
```

- Не найден optional-модуль: установите extra модели и один runtime extra.
- Не найден файл или несовместимы тензоры: проверьте семейство, полноту snapshot
  и путь; импорт библиотеки не заполняет каталог моделями.
- CUDA недоступна: проверьте native-библиотеки и providers; требуйте CUDA явно,
  если fallback на CPU нарушит условия развёртывания.
- WAV отклонён: проверьте каналы, частоту, PCM-кодирование и разрядность 16 бит.
- Нет раннего текста: GigaAM — batch-only; T-one выдаёт завершённые фразы, а не
  частичные слова. Всегда вызывайте `finish()` после EOF.
- `OverflowError`: задайте обоснованный лимит или сегментируйте снаружи STTlab;
  не повторяйте подачу в уже завершённый запуск.

Все правила lifecycle и ошибок описаны в [использовании](usage.md).
