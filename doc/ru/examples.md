# Примеры

[Обзор](index.md) · [English](../en/examples.md)

Это примеры интеграции библиотеки, а не встроенные демо. `MODEL_PATH`, `WAV_PATH`, источник PCM-чанков, обработка результатов и выполнение действий принадлежат встраивающему приложению. Файлы моделей приложение получает и проверяет отдельно; конструкторы их не скачивают.

## Распознавание WAV-файла

После [установки GigaAM v4 и подготовки динамических ONNX-графов](installation.md) сохраните WAV под именем `recording.wav`.

```python
from lumivox_sttlab import run_wav
from lumivox_sttlab.gigaam_v4 import GigaamV4

model = GigaamV4("data/model/gigaam/v4_rnnt", device="cpu", head="e2e")
recognizer = model.streaming(future_context_ms=320)
for transcript in run_wav(recognizer, "recording.wav", max_samples=16_000 * 60):
    print("Финал:" if transcript.final else "Обновление:", transcript.text)
```

Слишком длинный WAV лучше ограничить явно: превышение вызовет ошибку, а не скрытую обрезку.

```python
transcripts = run_wav(recognizer, WAV_PATH, max_samples=16_000 * 60)
```

## Полный сегмент для batch-распознавания

Если приложение уже владеет полным PCM-сегментом, вызывайте batch API напрямую,
не создавая искусственные чанки или лимит run.

```python
from lumivox_sttlab.gigaam_v4 import GigaamV4

batch = GigaamV4(V4_DIR, device="cpu", head="e2e")
transcript = batch.recognize(pcm)  # моно PCM S16LE 16 кГц
print(transcript.text, transcript.final, transcript.sample_end)
```

`recognize` проверяет PCM перед inference и возвращает финальный результат, в том числе
для пустого входа. Ограничение размера приложения применяйте до вызова.

## Потоковый GigaAM v4 и full-context

```python
from lumivox_sttlab.gigaam_v4 import GigaamV4

model = GigaamV4("data/model/gigaam/v4_rnnt", device="cpu", head="e2e")
streaming = model.streaming(future_context_ms=320)
run = streaming.new_run(max_samples=16_000 * 30)
try:
    for pcm in pcm_chunks:  # чанки произвольного размера от приложения
        for update in run.feed(pcm):
            publish(update.text)  # накопительный снимок, не фрагмент для склейки
    for update in run.finish():
        publish(update.text)  # один финальный снимок, даже если текст не изменился
except BaseException:
    if run.outcome is None:
        run.abort()
    raise

full_context = model.recognize(complete_pcm)
```

Явно выберите `head="raw"` или `"e2e"`; допустимы `future_context_ms` 160, 320,
640. У каждого run независимое состояние encoder/decoder. Сохраняйте пробелы дельт
и части слов; не обрезайте фрагменты, не объединяйте raw/e2e и не угадывайте границы.
Full-context — отдельный контроль, а не гарантированная замена или улучшение качества.
Используйте проверенные локальные ONNX-графы и соответствующий токенизатор.

## Подготовка только выбранного пути GigaAM v4

Если приложению нужен только один способ распознавания, задайте соответствующий режим, чтобы второй набор графов не открывался и не требовался. Оставьте в каталоге только перечисленные файлы; tokenizer выбранной головы нужен в обоих режимах.

```python
from lumivox_sttlab.gigaam_v4 import GigaamV4

stream_model = GigaamV4(V4_DIR, device="cuda", head="e2e", mode="streaming")
print(stream_model.mode, stream_model.capabilities)
stream = stream_model.streaming(future_context_ms=320)
run = stream.new_run(max_samples=16_000 * 30)
for offset in range(0, len(complete_pcm), 640):
    for update in run.feed(complete_pcm[offset:offset + 640]):
        print(update.text)
final, = run.finish()
print(final.text)
```

В отдельном развёртывании только для batch:

```python
from lumivox_sttlab.gigaam_v4 import GigaamV4

batch_model = GigaamV4(V4_DIR, device="cuda", head="e2e", mode="batch")
transcript = batch_model.recognize(complete_pcm)
```

Streaming-only требует `stream_frontend`, `stream_step`, `e2e_decoder`, `e2e_joint` и `v4_rnnt_dynamic_e2e_tokenizer.model`; batch-only требует `encoder`, `advance` и этот tokenizer. Для `head="raw"` используйте `raw_decoder`/`raw_joint` и raw tokenizer. Режим `both` (по умолчанию) требует оба набора. Вызов недоступной операции приводит к `RuntimeError`; ленивой загрузки и fallback нет. Не создавайте `batch_model` в streaming-only окружении и наоборот.

## PCM, передаваемый приложением

```python
from lumivox_sttlab.gigaam import Gigaam

# MODEL_DIR — внешний каталог модели onnx-asr GigaAM multilingual CTC.
recognizer = Gigaam("gigaam-multilingual-ctc", MODEL_DIR, quantization="int8")
transcript = recognizer.recognize(complete_pcm)  # моно PCM S16LE 16 кГц
publish(transcript)
```

Приложение передаёт целый сегмент моно PCM S16LE 16 кГц и реализует `publish`. Мультиязычные CTC-модели не используют потоковые запуски.

## Turn detection

### Акустический score Smart Turn

Установите `smart-turn,cpu`, подготовьте модель v3.2 по [инструкции установки](installation.md), затем выполните:

```sh
just smart-turn MODEL WAV
```

Передаются ровно два аргумента: путь модели и WAV. WAV — моно PCM S16LE 16 кГц. Результат — исходный score, без порога или решения endpoint.

### Мультиязычное определение конца реплики LiveKit Agents

Только внутри LiveKit Agents после принятия [лицензии и подготовки snapshot](../llm/lumivox-sttlab/references/setup.md#livekit-agents-only). Установите `livekit-turn` и один runtime. Приложение предоставляет Agents, Silero и историю. Внутри job передайте доступный финал, не промежуточный текст:

```python
import asyncio
from lumivox_sttlab.livekit_turn import Multilingual

async def probe(snapshot_dir, final):
    detector = await asyncio.to_thread(Multilingual, snapshot_dir)
    threshold = detector.threshold("ru")
    if threshold is None:
        raise ValueError("unsupported language")
    score = await asyncio.to_thread(detector.score, [("user", final)])
    return score, score >= threshold
```

Сохраните экземпляр для следующих вызовов, сериализуйте их. Offline-проверка в тестовом job: `just livekit-turn "$STTLAB_LIVEKIT_DIR" "$FINAL"`. Только LiveKit фиксирует конец реплики.
## Правило тишины с edge-срабатыванием

```python
from lumivox_sttlab.turn import FiringMode, RuleState, SilenceRule, SilenceTracker

tracker = SilenceTracker(source="vad", max_samples=16_000 * 20)
rule = SilenceRule(
    source="vad",
    threshold_samples=16_000,  # одна секунда
    action="consider_turn_complete",
    firing=FiringMode.EDGE,
)
state = RuleState()
try:
    for pcm, speech in labelled_audio:  # байты и метки предоставляет приложение
        for observation in tracker.feed(pcm, speech=speech):
            result = rule.evaluate(observation, state)
            state = result.state
            for selection in result.actions:
                # Это данные о выборе, не выполнение действия.
                handle_action(selection.action, selection.source, selection.sample_position)
    for observation in tracker.finish():
        result = rule.evaluate(observation, state)
        state = result.state
finally:
    if tracker.outcome is None:
        tracker.abort()
```

Для каждого правила и run храните отдельное состояние. Метки тишины поступают от приложения; VAD в STTlab нет. Выбор действия возникает при пересечении порога и точно указывает позицию порога, даже если его пересекает один большой чанк.

## Потоковое распознавание вместе с тишиной

```python
from lumivox_sttlab.composition import SilenceEndpointPipeline, ActionEvent
from lumivox_sttlab.gigaam_v4 import GigaamV4
from lumivox_sttlab.turn import SilenceRule

recognizer = GigaamV4(V4_DIR, device="cpu", head="e2e").streaming(future_context_ms=320)
pipeline = SilenceEndpointPipeline(
    recognizer,
    recognizer_source="gigaam-v4",
    silence_source="host-vad",
    rule=SilenceRule(source="host-vad", threshold_samples=16_000, action="endpoint"),
)
run = pipeline.new_run(max_samples=16_000 * 45)
try:
    for pcm, speech in labelled_audio:
        for event in run.feed(pcm, speech=speech):
            if isinstance(event, ActionEvent) and event.visibility.value == "external":
                dispatch(event.selection)  # логика приложения
            else:
                consume_event(event)
    for event in run.finish():
        consume_event(event)
except BaseException:
    if run.outcome is None:
        run.abort()
    raise
```

Аудио поступает и в распознаватель, и в трекер тишины; bool-метки управляют только логикой тишины. События сохраняют раздельную атрибуцию источников. Вызовы блокирующие; выбирайте способ dispatch с учётом планировщика host.

## Условная замена финала batch-распознавателем

Рецепт требует потоковый и полный сегментный распознаватели, а также scorer приложения с `.source` и `score(transcript, *, transcript_source, event_id, sample_end)`. Ниже — только структура интеграции; замените scorer реальным приложенческим компонентом, а не фиксированной/тестовой оценкой.

```python
from lumivox_sttlab.composition import ActionEvent, ActionVisibility, RecognitionEvent, TextEndpointBatchPipeline
from lumivox_sttlab.gigaam_v4 import GigaamV4
from lumivox_sttlab.turn import ScoreComparison, ScoreProvenance, ScoreRule, TextScore

class ApplicationTextScorer:
    source = "text-policy"

    def score(self, transcript, *, transcript_source, event_id, sample_end) -> TextScore:
        value = application_model_score(transcript.text)  # реальный scorer приложения
        return TextScore(
            source=self.source,
            event_id=event_id,
            sample_end=sample_end,
            value=value,
            provenance=ScoreProvenance(model="text-policy"),
            transcript_source=transcript_source,
            transcript_revision=transcript.revision,
            transcript_sample_end=transcript.sample_end,
        )

batch = GigaamV4(V4_DIR, device="cpu", head="e2e")
streaming = batch.streaming(future_context_ms=320)
scorer = ApplicationTextScorer()
pipeline = TextEndpointBatchPipeline(
    streaming,
    batch,
    scorer,
    streaming_source="gigaam-v4",
    batch_source="gigaam-v4-full",
    input_source="input",
    rule=ScoreRule(
        source=scorer.source,
        score_type=TextScore,
        threshold=0.8,  # только пример, не проверенный порог завершения реплики
        comparison=ScoreComparison.AT_LEAST,
        action="confirm_text",
    ),
)
run = pipeline.new_run(max_samples=16_000 * 45)
try:
    for pcm, speech in labelled_audio:
        for event in run.feed(pcm, speech=speech):
            if isinstance(event, ActionEvent) and event.visibility is ActionVisibility.EXTERNAL:
                dispatch(event.selection)
    for event in run.finish():
        if isinstance(event, RecognitionEvent) and event.selected_final:
            print(event.source, event.transcript.text, event.supersedes)
finally:
    if run.outcome is None:
        run.abort()
```

Во время `run.feed(pcm, speech=...)` обрабатывайте транскрипты/оценки и отправляйте только `ActionEvent` с external visibility. Совпадение запрашивает batch этап внутренне, но не запускает его во время feed. При `run.finish()` batch получает всё сохранённое аудио, его финал содержит `supersedes` со ссылкой на последний потоковый транскрипт. Если правило не совпало, streaming-финал выбирается и batch пропускается. Атрибуция score должна точно совпасть с транскриптом, иначе run падает. Буфер ограничен `max_samples` и освобождается при finish/abort/ошибке.

В библиотеке нет предполагаемой этими примерами команды CLI или demo. Нужны аудио, модельные файлы и, где применимо, scorer/VAD/обработчики действий от приложения.
