# Примеры

[Обзор](index.md) · [English](../en/examples.md)

Это примеры интеграции библиотеки, а не встроенные демо. Пути моделей, PCM-ввод, обработка результатов и выполнение действий принадлежат приложению. Конструкторы используют локальные пути и не скачивают веса.

## Распознавание WAV-файла

После [установки GigaAM v4 и подготовки динамических ONNX-графов](installation.md) сохраните совместимый WAV как `recording.wav`.

```python
from lumivox_sttlab import run_wav
from lumivox_sttlab.gigaam_v4 import GigaamV4

model = GigaamV4("data/model/gigaam/v4_rnnt", device="cpu", head="e2e", mode="streaming")
recognizer = model.streaming(future_context_ms=320)
for transcript in run_wav(recognizer, "recording.wav", max_samples=16_000 * 60):
    print("Финал:" if transcript.final else "Обновление:", transcript.text)
```

WAV длиннее явного лимита приводит к ошибке, а не обрезается. `run_wav` читает PCM-файл в память.

## Batch-распознавание полного сегмента

Если приложение уже владеет полным PCM-сегментом, вызывайте batch API напрямую — искусственные чанки и лимит run не нужны.

```python
from lumivox_sttlab.gigaam_v4 import GigaamV4

batch = GigaamV4(V4_DIR, device="cpu", head="e2e", mode="batch")
transcript = batch.recognize(pcm)  # моно PCM S16LE 16 кГц, bytes
print(transcript.text, transcript.final, transcript.sample_end)
```

`recognize` проверяет PCM перед inference и возвращает один финальный результат, включая пустой ввод. Ограничение размера приложения применяйте до вызова.

## Ограниченный потоковый run

```python
from lumivox_sttlab.gigaam_v4 import GigaamV4

model = GigaamV4("data/model/gigaam/v4_rnnt", device="cpu", head="e2e", mode="streaming")
recognizer = model.streaming(future_context_ms=320)
run = recognizer.new_run(max_samples=16_000 * 30)
try:
    for pcm in pcm_chunks:  # упорядоченные PCM-чанки предоставляет приложение
        for update in run.feed(pcm):
            publish(update.text)  # накопительный снимок, не фрагмент для склейки
    for update in run.finish():
        publish(update.text)
except BaseException:
    if run.outcome is None:
        run.abort()
    raise
```

Явно выберите `head="raw"` или `"e2e"`; `future_context_ms` должен быть 160, 320 или 640. У каждого run независимое состояние encoder/decoder. Обновления могут содержать части слов; не обрезайте фрагменты, не объединяйте raw/e2e и не угадывайте границы. Full-context — отдельный контроль, не гарантированная замена или улучшение качества. Используйте проверенные локальные ONNX-графы и соответствующий токенизатор.

## Подготовка только выбранного пути GigaAM v4

Если приложению нужен только один способ распознавания, задайте режим, чтобы второй набор графов не открывался и не требовался. В обоих случаях нужен токенизатор выбранной головы.

```python
stream_model = GigaamV4(V4_DIR, device="cuda", head="e2e", mode="streaming")
stream = stream_model.streaming(future_context_ms=320)
run = stream.new_run(max_samples=16_000 * 30)
for offset in range(0, len(complete_pcm), 640):
    for update in run.feed(complete_pcm[offset:offset + 640]):
        print(update.text)
final, = run.finish()

batch_model = GigaamV4(V4_DIR, device="cuda", head="e2e", mode="batch")
transcript = batch_model.recognize(complete_pcm)
```

Streaming-only требует `stream_frontend`, `stream_step`, decoder/joint выбранной головы и tokenizer; batch-only — `encoder`, `advance` и tokenizer. Для `head="raw"` используйте raw decoder/joint и токенизатор. `both` (по умолчанию) требует оба набора графов. Недоступная операция вызывает `RuntimeError`; ленивой загрузки и fallback нет.

## Оценивание завершения реплики

### Акустический score Smart Turn

Установите `smart-turn,cpu`, подготовьте модель v3.2 CPU INT8 по [инструкции установки](installation.md) и оцените PCM приложения:

```python
from lumivox_sttlab.smart_turn import SmartTurn

scorer = SmartTurn(SMART_TURN_MODEL, threads=1)
score = scorer.score(current_turn_pcm)  # моно PCM S16LE 16 кГц, bytes
```

Это исходный score, а не решение по порогу. Приложение хранит текущую реплику, выбирает периодичность оценки, отбрасывает устаревшие результаты и реализует политику завершения.

### Мультиязычное оценивание текста LiveKit Agents

Только внутри LiveKit Agents после принятия [лицензии и подготовки snapshot](../llm/lumivox-sttlab/references/setup.md#livekit-agents-only). Установите `livekit-turn` и один runtime. Приложение предоставляет Agents, Silero и историю. Используйте финальный, не промежуточный текст:

```python
import asyncio
from lumivox_sttlab.livekit_turn import Multilingual

def score_final(snapshot_dir, final):
    detector = Multilingual(snapshot_dir)
    threshold = detector.threshold("ru")
    if threshold is None:
        raise ValueError("unsupported language")
    return detector.score([("user", final)]), threshold

score, threshold = await asyncio.to_thread(score_final, SNAPSHOT_DIR, FINAL_TEXT)
should_end = score >= threshold  # политика приложения; реплику фиксирует только LiveKit
```

Переиспользуйте экземпляр и сериализуйте вызовы. В STTlab нет CLI или demo-команды: нужны аудио, модельные файлы и обработка результатов от приложения.
