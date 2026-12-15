# Использование

[Обзор](index.md) · [English](../en/usage.md)

STTlab — синхронная встраиваемая библиотека компонентов, а не сервер или приложение для микрофона. Распознавание принимает упорядоченный моно PCM S16LE 16 кГц (`bytes`). Вызовы блокируют вызывающий поток: выполняйте их вне цикла событий asyncio и сериализуйте вызовы одного run. Модель можно использовать повторно для независимых run, но безопасность параллельных вызовов native runtime не гарантируется.

## Распознавание WAV-файла

```python
from lumivox_sttlab import run_wav
from lumivox_sttlab.gigaam_v4 import GigaamV4

recognizer = GigaamV4("models/gigaam/v4_rnnt", device="cpu", head="e2e", mode="streaming").streaming(future_context_ms=320)
updates = run_wav(recognizer, "recordings/utterance.wav", chunk_samples=1600)
for update in updates:
    print(update.text, update.final, update.sample_end)
```

WAV должен быть несжатым моно PCM 16 кГц, 16 бит. Весь конечный файл образует один run. `run_wav` сначала читает все объявленные PCM-кадры в память, затем передаёт чанки; расход памяти O(размера файла). По умолчанию `chunk_samples=1600`. Необязательный `max_samples` отклоняет слишком длинный WAV до чтения PCM; файл не обрезается и не делится. Пустой корректный WAV поддерживается. Другие форматы преобразуйте внешними средствами: helper не меняет частоту дискретизации.

## Потоковый PCM

После потери чанка или разрыва потока вызовите `abort()` и начните новый run. По байтам распознаватель не обнаружит пропущенные отсчёты.

```python
from lumivox_sttlab.gigaam_v4 import GigaamV4

recognizer = GigaamV4("models/gigaam/v4_rnnt", device="cpu", head="e2e", mode="streaming").streaming(future_context_ms=320)
run = recognizer.new_run(max_samples=16_000 * 20)
try:
    for pcm in audio_chunks:  # упорядоченные PCM-байты предоставляет приложение
        for update in run.feed(pcm):
            consume(update)
    for update in run.finish():
        consume(update)
except BaseException:
    if run.outcome is None:
        run.abort()
    raise
```

`audio_chunks` и `consume` принадлежат приложению. В чанках должны быть полные 16-битные отсчёты. Пустой чанк не продвигает вход. Лимит задан числом отсчётов 16 кГц суммарно по всем вызовам. `feed_pcm(run, pcm, chunk_samples=1600)` делит буфер на чанки и не завершает run.

## Жизненный цикл и возможности

`run.outcome` равен `None`, пока run открыт, затем одному из `RunOutcome.FINISHED`, `ABORTED`, `FAILED`, `OVERFLOW`. `finish()` обрабатывает остаток аудио; `abort()` отбрасывает прерванный run. Вызовы после завершения вызывают `RuntimeError`. Некорректный PCM вызывает `ValueError`, не продвигая run; переполнение вызывает `OverflowError` и завершает его. Ошибки inference передаются без изменения и завершают run со статусом `FAILED`.

`recognizer.capabilities` — объявление `RecognitionCapabilities(intermediate, requires_complete_segment)`. Для проверки требований вызовите `capabilities.require(intermediate=...)`; `IntermediateOutput.NONE` означает, что промежуточный текст не требуется. `finish()` — обязательная операция EOF для run и создаёт финальный результат, если он предусмотрен backend.

Неизменяемый `Transcript` содержит `text`, положительный run-локальный `revision`, `sample_end` (абсолютная позиция отсчёта от начала run) и `final`. Считайте промежуточные версии снимками; не полагайтесь на добавление текста в конец, если backend не объявляет `APPEND_ONLY`. API передаёт транскрипты, но не значения уверенности, VAD, захват звука или политику реплик.

## Backend-компоненты

- `GigaamV4(path, *, device, head, mode="both", logger=None)` (`lumivox_sttlab.gigaam_v4`) загружает локальные ONNX-графы v4 и выбранный токенизатор. `head` — `"raw"` или `"e2e"`; режим — `"streaming"`, `"batch"` или `"both"`. Streaming включает `.streaming(...)`, batch — распознавание полного сегмента через `.recognize(pcm)`. По умолчанию доступны оба пути. Недоступная операция вызывает `RuntimeError`; ленивой загрузки и fallback нет. Необязательный `logger` — keyword-only `lumivox_core.logger.Logger` для безопасной диагностики инициализации модели; STTlab не настраивает глобальное логирование.
- `SmartTurn(path, *, threads=1, logger=None)` (`lumivox_sttlab.smart_turn`) — блокирующий CPU-only источник score. `score(pcm) -> float` оценивает последние восемь секунд моно PCM S16LE 16 кГц, короткий ввод дополняется нулями слева. Установите `smart-turn,cpu`; модель подготавливается отдельно. Для logger действует тот же контракт инъекции.
- `Multilingual(snapshot_dir, *, logger: lumivox_core.logger.Logger | None = None)` (`lumivox_sttlab.livekit_turn`) — синхронный CPU scorer текста только для LiveKit Agents; logger необязательный и keyword-only. Приложение предоставляет SDK Agents, лицензированный локальный snapshot и историю диалога; STTlab не принимает решение о завершении реплики и не реализует endpoint-политику.

Конструкторы моделей принимают необязательный keyword-only `logger: lumivox_core.logger.Logger | None = None`; глобальная настройка логирования не требуется. См. [установку](installation.md) по extras и моделям, [API](api.md) по сигнатурам.
