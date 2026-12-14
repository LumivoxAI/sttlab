# Примеры

[Обзор](index.md) · [English](../en/examples.md)

Это примеры интеграции библиотеки, а не встроенные демо. `MODEL_PATH`, `WAV_PATH`, источник PCM-чанков, обработка результатов и выполнение действий принадлежат встраивающему приложению. Файлы моделей приложение получает и проверяет отдельно; конструкторы их не скачивают.

## Распознавание WAV-файла

После [установки T-one и загрузки весов](installation.md) сохраните подходящий WAV под именем `recording.wav` и выполните пример из каталога, содержащего `data/`.

```python
from lumivox_sttlab import run_wav
from lumivox_sttlab.tone import Tone

MODEL_PATH = "data/tone/model.onnx"
WAV_PATH = "recording.wav"
recognizer = Tone(MODEL_PATH, providers=["CPUExecutionProvider"])
for transcript in run_wav(recognizer, WAV_PATH):  # WAV_PATH: моно WAV, PCM S16LE 16 кГц
    if transcript.final:
        print("Финал:", transcript.text)
    else:
        print("Завершённые фразы:", transcript.text)
```

Слишком длинный WAV лучше ограничить явно: превышение вызовет ошибку, а не скрытую обрезку.

```python
transcripts = run_wav(recognizer, WAV_PATH, max_samples=16_000 * 60)
```

## Полный сегмент для batch-распознавания

Если приложение уже владеет полным PCM-сегментом, вызывайте batch API напрямую,
не создавая искусственные чанки или лимит run.

```python
from lumivox_sttlab.gigaam import Gigaam

batch = Gigaam("gigaam-v3-e2e-rnnt", GIGAAM_V3_DIR, quantization="int8")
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
Используйте проверенный локальный checkpoint и соответствующий tokenizer.
## PCM, передаваемый приложением

```python
from lumivox_sttlab import IntermediateOutput
from lumivox_sttlab.gigaam import Gigaam

# MODEL_DIR — каталог модели onnx-asr GigaAM, установленный извне.
recognizer = Gigaam("gigaam-v3-ctc", MODEL_DIR, quantization="int8")
recognizer.capabilities.require(intermediate=IntermediateOutput.NONE, final_flush=True)
run = recognizer.new_run(max_samples=16_000 * 30)
try:
    # pcm_chunks выдаёт host приложения: устройство, транспорт или декодер файла.
    for pcm, speech in pcm_chunks:
        for update in run.feed(pcm, speech=speech):
            publish(update)
    for update in run.finish():
        publish(update)
except BaseException:
    if run.outcome is None:
        run.abort()
    raise
```

Host обязан передать моно PCM S16LE 16 кГц и одну bool-метку на весь чанк. `speech=False` не отбрасывает аудио. Захват и `publish` намеренно оставлены приложению; batch GigaAM возвращает текст только при finish.

## Оценка окна реплики

```python
from lumivox_sttlab.smart_turn import SmartTurn

scorer = SmartTurn(
    SMART_TURN_ONNX,  # внешний совместимый ONNX smart-turn-v3.1
    source="endpoint-model",
    configuration="dialogue-v1",
)
# retained_pcm хранит приложение: от отсчёта ноль до sample_end.
score = scorer.score(
    retained_pcm,
    sample_start=0,
    sample_end=sample_end,
    event_id=1,
)
print(score.value, score.sample_start, score.sample_end, score.provenance)
```

Оцениваются последние 8 секунд. Короткое окно дополняется нулями слева. Score не является откалиброванной вероятностью или решением; приложение выбирает момент вызова, хранит аудио и интерпретирует результат/порог. Требуются extras `smart-turn` и совместимый ONNX Runtime. Вызов блокирует поток.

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
from lumivox_sttlab.tone import Tone
from lumivox_sttlab.turn import SilenceRule

recognizer = Tone(TONE_ONNX)  # внешний совместимый артефакт
pipeline = SilenceEndpointPipeline(
    recognizer,
    recognizer_source="tone",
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
from lumivox_sttlab.gigaam import Gigaam
from lumivox_sttlab.tone import Tone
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

streaming = Tone(TONE_ONNX)  # внешний артефакт T-one
batch = Gigaam("gigaam-v3-e2e-rnnt", GIGAAM_MODEL_DIR, quantization="int8")
scorer = ApplicationTextScorer()
pipeline = TextEndpointBatchPipeline(
    streaming,
    batch,
    scorer,
    streaming_source="tone",
    batch_source="gigaam",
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
