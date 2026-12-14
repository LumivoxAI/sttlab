# Справочник API

[Обзор](index.md) · [English](../en/api.md)

API STTlab синхронный и блокирующий. Формат аудио — моно PCM S16LE 16 кГц (`bytes`); позиции отсчётов считаются от начала одного run, а не в байтах или времени. Если модуль не указан, импорты идут из `lumivox_sttlab`.

## Распознавание (`lumivox_sttlab.recognition`, часть экспортируется из корневого пакета)

- `SAMPLE_RATE = 16_000`.
- `RunOutcome(str, Enum)`: `FINISHED`, `ABORTED`, `FAILED`, `OVERFLOW`. Открытый run возвращает `None`.
- `IntermediateOutput(str, Enum)`: `NONE`, `COMPLETED_PHRASES`, `REVISABLE_PARTIALS`, `APPEND_ONLY`.
- Неизменяемый `RecognitionCapabilities(intermediate, requires_complete_segment, final_flush)`. Метод `require(*, intermediate=IntermediateOutput.NONE, final_flush=True) -> None` вызывает `ValueError`, если запрошенный тип промежуточного результата отличается или недоступен финальный flush. `NONE` не требует промежуточного результата.
- Неизменяемый `Transcript(text, revision, sample_end, final, phrase_start=None, phrase_end=None)`: снимок текста; версия локальна run, `sample_end` — абсолютная позиция отсчёта, необязательные границы фразы заданы в секундах. `final=True` относится только к flush этого распознавателя при EOF.
- Протокол `RecognitionRun`: `.outcome`; `feed(pcm: bytes, *, speech: bool=True) -> tuple[Transcript,...]`; `finish() -> tuple[Transcript,...]`; `abort() -> None`. Ввод последовательный, содержит полные 16-битные моноотсчёты и одну bool-метку на весь чанк. Метка не удаляет аудио из распознавания.
- Протокол `BatchRecognizer`: `.recognize(pcm: bytes) -> Transcript`; проверяет PCM и возвращает один финальный снимок, включая пустой текст для пустого ввода. Не нужны искусственные run/чанки/лимиты; лимит приложения применяется до inference.
- Протокол `StreamingRecognizer`: `.capabilities`; `new_run(*, max_samples: int) -> RecognitionRun`. Лимит — положительное число отсчётов 16 кГц. Run изолированы; вызовы одного run сериализуются.
- `feed_pcm(run, pcm: bytes, *, chunk_samples: int=1600) -> tuple[Transcript,...]`: передаёт буфер чанками указанного размера (последний может быть короче), все с `speech=True`; не завершает run. Размер должен быть положительным целым, bool запрещён.

Backend-классы импортируются из подмодулей и не экспортируются из корневого пакета.

### `lumivox_sttlab.tone`

`Tone(path: str | Path, *, providers: Sequence[str]=DEFAULT_PROVIDERS)`. `path` — существующий совместимый ONNX-артефакт T-one. `.capabilities`: завершённые фразы / streaming / финальный flush; `.provider` — выбранный ONNX provider. `new_run(*, max_samples: int) -> ToneRun`. `ToneRun` реализует API recognition run. Накопительные транскрипты завершённых фраз могут содержать `phrase_start`/`phrase_end`; незавершённые частичные фразы не гарантируются.

### `lumivox_sttlab.gigaam`

`Gigaam(model: str, path: str | Path, *, quantization: str | None=None, providers: Sequence[str]=DEFAULT_PROVIDERS)`. `model` — один из поддерживаемых идентификаторов v3/multilingual; `path` — существующий каталог onnx-asr. `.model` хранит имя модели, `.provider` — выбранный ONNX provider. Реализует `BatchRecognizer`: `recognize(pcm)` проверяет PCM и возвращает одну финальную транскрипцию, включая пустой результат для пустого PCM. Run lifecycle и автозагрузка отсутствуют.

### `lumivox_sttlab.gigaam_v4`

`GigaamV4(path: str | Path, *, device: str, head: Literal["raw", "e2e"])` загружает локальный каталог pinned checkpoint v4 и tokenizer выбранной головы. `device` задаётся явно, `head` обязателен. `recognize(pcm)` выполняет full-context inference. `streaming(*, future_context_ms: int=160)` возвращает потоковый распознаватель с общими весами; допустимы 160, 320, 640 мс. Каждый `new_run(*, max_samples)` владеет отдельными frontend, encoder и decoder состояниями. Возможность `APPEND_ONLY` означает накопительные снимки из дельт выбранной головы; публикуются только непустые дельты, flush всегда выдаёт один финальный снимок. Дельты могут завершаться внутри слова; нельзя обрезать, нормализовать пробелы, угадывать границы слов или соединять головы. Streaming не равен full-context, future context не является измеренной задержкой. Установите `gigaam-v4`; upstream-пакет `gigaam` не используется.

### `lumivox_sttlab.smart_turn`

`SmartTurn(path: str | Path, *, source: str, model: str="smart-turn-v3.1", configuration: str | None=None, providers: Sequence[str]=DEFAULT_PROVIDERS)`. Нужен существующий ONNX-файл, непустой source/model и, если задана, непустая configuration. `.source`, `.provenance`, `.provider` идентифицируют producer, модель/конфигурацию и provider.

`score(pcm: bytes, *, sample_start: int, sample_end: int, event_id: int) -> AcousticScore`. Требуются полные PCM-отсчёты, неотрицательный диапазон, где `sample_end - sample_start == len(pcm)//2`, и положительный event ID. Оцениваются последние 8 секунд; короткий ввод дополняется нулями слева, избыток обрезается слева. Возвращаемый `sample_start=max(input_start, input_end-128000)`, `sample_end` равен концу ввода. Результат — исходный выход модели, а не калиброванная вероятность или решение об endpoint. Вызов блокирующий.

По умолчанию сначала пробуется CUDA, затем CPU. Передайте непустую последовательность имён, не строку. Недоступные провайдеры пропускаются, при ошибке инициализации пробуется следующий. Если нет доступных кандидатов, возникает `ValueError`; если ни один не запустился — `RuntimeError` с последней ошибкой в `__cause__`.

## WAV-источник (`lumivox_sttlab.sources`; корневой пакет)

`run_wav(recognizer, path: str | os.PathLike[str], *, chunk_samples: int=1600, max_samples: int | None=None) -> tuple[Transcript,...]`. Поддерживается только несжатый моно WAV, PCM 16 кГц, 16 бит. Все объявленные PCM-кадры сначала читаются в память до создания run, затем буфер передаётся чанками с `speech=True` и выполняется finish; расход памяти O(размера файла), даже с потоковым распознавателем. Пустой WAV допустим. Положительный `max_samples` до создания run отклоняет слишком длинный файл; обрезки/разбиения нет. Некорректные лимиты дают `ValueError`; неподходящий/повреждённый WAV — `ValueError`, превышение ограничения — `OverflowError`, усечённые данные — `ValueError`. Если обработка или finish падает при открытом run, run прерывается и исходное исключение передаётся дальше.

## Наблюдения и правила реплик

Импорт из `lumivox_sttlab.turn`.

Все dataclass наблюдений неизменяемые и keyword-only. `TurnObservation(*, source: str, event_id: int, sample_end: int)` требует непустой source, положительный event ID и неотрицательную позицию; `.identity` равно `(source, event_id)`.

- `SilenceObservation(*, source, event_id, sample_end, sample_start, speech, silence_start)`: непустой интервал `[sample_start, sample_end)`, speech — bool. Для речи требуется `silence_start=None`; для тишины — неотрицательное начало не позже `sample_start`.
- `ScoreProvenance(*, model: str, configuration: str | None=None)`: непустая model и, если задана, непустая configuration.
- `AcousticScore(*, source, event_id, sample_end, sample_start, value, provenance)`: неотрицательный упорядоченный диапазон, конечный числовой score (bool запрещён), требуется `ScoreProvenance`.
- `TextScore(*, source, event_id, sample_end, value, provenance, transcript_source, transcript_revision, transcript_sample_end)`: конечный числовой score, валидные provenance/source/revision; конец транскрипта не позже конца score.
- `BooleanObservation(*, source, event_id, sample_end, value)`: значение bool.
- `LifecycleSignal(str, Enum)`: `END_OF_INPUT`, `ABORTED`.
- `LifecycleObservation(*, source, event_id, sample_end, signal)`: signal должен быть `LifecycleSignal`.

`SilenceTracker(*, source: str, max_samples: int)` ведёт ограниченное состояние run. `.outcome`; `feed(pcm: bytes, *, speech: bool=True) -> tuple[SilenceObservation,...]`; `finish() -> tuple[LifecycleObservation,...]`; `abort() -> tuple[LifecycleObservation,...]`. Каждый непустой чанк даёт одно наблюдение; пустой — ни одного и не меняет позиции. Речь сбрасывает начало тишины, непрерывные неречевые чанки сохраняют его. Переполнение завершает tracker и вызывает `OverflowError`; вызов после завершения — `RuntimeError`.

Конфигурации правил неизменяемые и keyword-only. `FiringMode`: `EDGE`, `LEVEL`; `ScoreComparison`: `AT_LEAST`, `AT_MOST`. `RuleState(last_event_id: int|None=None, active: bool=False, next_sample: int|None=None)` хранится вызывающим кодом. `ActionSelection(action, source, event_id, sample_position)` — выбор, а не выполнение действия. `RuleEvaluation(state, actions=())` содержит новое состояние и кортеж выборов.

- `SilenceRule(*, source, threshold_samples, action, firing=FiringMode.EDGE, repeat_samples=None)`. Порог положительный. Для level нужен положительный период повтора; для edge он запрещён. Сопоставляется с `SilenceObservation` заданного source; речь сбрасывает активное состояние. Edge срабатывает при пересечении порога, с точной атрибуцией `silence_start + threshold_samples`, даже если порог пройден внутри большого чанка. Level срабатывает на пороге и далее через период до конца наблюдения.
- `ScoreRule(*, source, score_type, threshold, comparison, action, firing=FiringMode.EDGE)`. `score_type` — именно `AcousticScore` или `TextScore`, порог конечный, comparison — enum. Сопоставление по source/типу и заданному сравнению.
- `BooleanRule(*, source, expected, action, firing=FiringMode.EDGE)`. Срабатывает при совпадении bool-наблюдения с expected.
- `LifecycleRule(*, source, signal, action, firing=FiringMode.EDGE)`. Срабатывает при совпадении lifecycle-сигнала и source.

`rule.evaluate(observation: TurnObservation, state: RuleState=RuleState()) -> RuleEvaluation` чистый. Несовпавшие наблюдения сохраняют состояние; повторный event ID игнорируется, убывающий вызывает `ValueError`. Edge срабатывает при переходе из неактивного состояния в активное; level — при каждом подходящем событии. Каждому правилу нужен собственный state на каждый run. Правила не исполняют строки действий.

## Композиция (`lumivox_sttlab.composition`)

Экспериментальные явные рецепты; event dataclass неизменяемы. `RuntimeFailure(Exception)` — необязательная метка исключения runtime. `StageFailure(stage: str, shared_runtime: bool, exception: Exception)` хранит сведения о сбое. `TranscriptRef(source, revision, sample_end)` — идентичность транскрипта. `RecognitionEvent(source, transcript, selected_final=False, supersedes=None)` имеет `.reference`; selected final и замена — семантика рецепта. `ObservationEvent(observation)` оборачивает наблюдение. `ActionVisibility`: `INTERNAL`, `EXTERNAL`. `ActionEvent(selection, visibility, transcript=None)` оборачивает выбор действия и необязательную ссылку транскрипта. `PipelineEvent` — объединение этих типов. Протокол `TextScoreProducer` требует `.source` и `score(transcript, *, transcript_source, event_id, sample_end) -> TextScore`.

### Рецепт silence endpoint

`SilenceEndpointPipeline(recognizer, *, recognizer_source: str, silence_source: str, rule: SilenceRule)`; `.new_run(*, max_samples: int) -> SilenceEndpointRun`.

У run доступны `.feed(pcm: bytes, *, speech: bool=True) -> tuple[PipelineEvent,...]`, `.finish() -> tuple[PipelineEvent,...]`, `.abort() -> tuple[PipelineEvent,...]`, `.outcome`, `.failure`, `.sample_end`, `.max_samples`. Источники recognition/silence должны отличаться, source правила совпадает с silence source; распознаватель обязан поддерживать streaming и flush. Порядок событий feed: события распознавания, затем наблюдение тишины и внешние действия. Finish выдаёт EOF-наблюдение и финальные события распознавателя с отметкой выбранного результата. Abort выдаёт lifecycle-наблюдение aborted. Действия не выполняются автоматически.

### Текстовое правило и условный batch

`TextEndpointBatchPipeline(streaming, batch, scorer, *, streaming_source: str, batch_source: str, input_source: str, rule: ScoreRule)`; `.new_run(*, max_samples: int) -> TextEndpointBatchRun`. Streaming должен выдавать промежуточный текст и flush; batch должен требовать полный сегмент, не выдавать intermediate и поддерживать flush. Источники streaming/batch/input/scorer различны; правило должно быть `TextScore` для scorer source.

Run дополнительно предоставляет `.retained_samples`, остальные методы/свойства совпадают. Оцениваются только транскрипты из `feed()`: после каждого приходит наблюдение `TextScore`. При совпадении правило один раз выдаёт внутреннее действие `activate_batch_after_finish` и внешние действия, привязанные к TranscriptRef. Finish сначала выдаёт EOF lifecycle observation и финальный streaming event. Если запрошен batch, ему при EOF передаётся всё сохранённое аудио, его финал выбирается, `supersedes` указывает на последний streaming TranscriptRef; иначе выбирается streaming финал. Точное совпадение source/revision/end транскрипта проверяется, несоответствие завершает run ошибкой. При abort выдаётся aborted lifecycle observation и буфер освобождается. Исключения этапов передаются исходными; `.failure` сообщает этап и признак `RuntimeFailure`. Переполнение прерывает этапы и освобождает буфер; обрезки и скрытых повторов нет.
