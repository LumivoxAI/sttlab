# Справочник API

[Обзор](index.md) · [English](../en/api.md)

API STTlab синхронный и блокирующий. Формат аудио — моно PCM S16LE 16 кГц (`bytes`); позиции считаются отсчётами от начала run, а не байтами или временем.

## Распознавание (`lumivox_sttlab.recognition`)

- `SAMPLE_RATE = 16_000`.
- `RunOutcome(str, Enum)`: `FINISHED`, `ABORTED`, `FAILED`, `OVERFLOW`; открытый run возвращает `None`.
- `IntermediateOutput(str, Enum)`: `NONE`, `APPEND_ONLY`.
- Неизменяемый `RecognitionCapabilities(intermediate, requires_complete_segment)`. `require(*, intermediate=IntermediateOutput.NONE) -> None` вызывает `ValueError`, если явно требуемая возможность выдавать промежуточный текст отсутствует. `NONE` не требует промежуточного вывода.
- Неизменяемый `Transcript(text, revision, sample_end, final)`: снимок текста; версия локальна run, `sample_end` — абсолютная позиция отсчёта run.
- Протокол `RecognitionRun`: `.outcome`; `feed(pcm: bytes) -> tuple[Transcript,...]`; `finish() -> tuple[Transcript,...]`; `abort() -> None`. Ввод последовательный, непрерывный и содержит полные 16-битные отсчёты. `finish()` обязателен для flush и закрытия входа.
- Протокол `BatchRecognizer`: `.recognize(pcm: bytes) -> Transcript`; принимает полный PCM-сегмент и возвращает один финальный результат, включая пустой ввод. Лимит размера приложения задаётся до inference.
- Протокол `StreamingRecognizer`: `.capabilities`; `.new_run(*, max_samples: int) -> RecognitionRun`. Лимит — положительное число отсчётов 16 кГц. Run изолированы; вызовы одного run сериализуются.
- `feed_pcm(run, pcm: bytes, *, chunk_samples: int=1600) -> tuple[Transcript,...]` передаёт буфер равными чанками (последний может быть короче), не завершает run. Размер должен быть положительным целым.

Конструкторы распознавания принимают необязательный keyword-only `logger: lumivox_core.logger.Logger | None = None`. Библиотека не настраивает глобальное логирование. Она выдаёт только безопасные диагностические события инициализации модели; политика, корреляция и тайминг принадлежат приложению.

### `lumivox_sttlab.gigaam_v4`

`GigaamV4(path: str | Path, *, device: str, head: Literal["raw", "e2e"], mode: Literal["streaming", "batch", "both"]="both", logger: lumivox_core.logger.Logger | None=None)` загружает локальные динамические ONNX-графы и tokenizer выбранной головы. Устройство и голова указываются явно. `mode="streaming"` загружает только streaming-подмножество графов; `.streaming(future_context_ms=...)` работает, `.recognize(...)` вызывает `RuntimeError`. `mode="batch"` загружает только encoder/advance и tokenizer; `.recognize(pcm)` работает, `.streaming(...)` вызывает `RuntimeError`. По умолчанию `both` загружает оба пути. Недоступные операции не загружаются лениво и не используют fallback. `.mode` и `.capabilities` описывают конфигурацию.

### `lumivox_sttlab.smart_turn`

`SmartTurn(path: str | Path, *, threads: int=1, logger: lumivox_core.logger.Logger | None=None)`. Загружает локальный артефакт Smart Turn v3.2 CPU INT8 с проверкой SHA-256. `score(pcm: bytes) -> float` возвращает исходный score; ввод — моно PCM S16LE 16 кГц, оцениваются последние восемь секунд с upstream preprocessing и дополнением короткого ввода нулями. Вызовы блокирующие. Состояния реплики и endpoint-политики нет.

### `lumivox_sttlab.livekit_turn`

`Multilingual(snapshot_dir, *, logger: lumivox_core.logger.Logger | None=None)` — синхронный CPU scorer только для LiveKit Agents. Необязательный logger использует тот же безопасный keyword-only контракт инъекции. `score(messages: Sequence[tuple[str, str]]) -> float` принимает упорядоченные пары (роль, текст); `threshold(language: str) -> float | None` получает локальный порог. Адаптацию SDK и политику предоставляет приложение; передавайте финальный текст и сериализуйте вызовы вне цикла событий.

## WAV-источник (`lumivox_sttlab.sources`)

`run_wav(recognizer, path: str | os.PathLike[str], *, chunk_samples: int=1600, max_samples: int | None=None) -> tuple[Transcript,...]`. Поддерживается несжатый моно WAV, PCM 16 кГц, 16 бит. Все объявленные кадры читаются в память до создания run, затем буфер передаётся чанками и выполняется finish; расход памяти O(размера файла). Положительный `max_samples` отклоняет слишком длинный ввод до чтения PCM. Обрезки и ресэмплинга нет. Пустой WAV допустим. Некорректный WAV или лимиты дают `ValueError`, превышение ограничения — `OverflowError`.

## PCM helpers (`lumivox_sttlab`)

`feed_pcm` описан выше. Он не декодирует, не пересэмплирует, не захватывает и не сегментирует произвольные медиа.
