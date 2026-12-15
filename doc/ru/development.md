# Разработка

[Обзор](index.md) · [English](../en/development.md)

## Репозиторий и workspace

Нужны Linux, Python 3.13–3.14, [uv](https://docs.astral.sh/uv/) и [just](https://just.systems/). Из репозитория:

```sh
just --list
just postclone
```

`postclone` создаёт окружение workspace с системным Python и system-site packages. В общем GPU-workspace Lumivox перед рецептами задайте `export STTLAB_ORT=gpu`; в командах ниже замените `--extra cpu` на `--extra gpu`. Для чистой CPU-проверки используйте отдельный checkout вне workspace.

Если склонирован только STTlab, зависимость Lumivox Core из Git разрешается по сети и фиксируется в собственном `uv.lock`. Lock закрепляет конкретный commit; обновление изменяемой ветки выполняйте явно: `uv lock --upgrade-package lumivox-core`.

## Команды

| Команда | Назначение |
| --- | --- |
| `just sync` | Синхронизация основных зависимостей |
| `just lock` / `just lock_check` | Обновление / проверка lock проекта или workspace |
| `just fmt` / `just fmt_check` | Форматирование / проверка Ruff |
| `just lint` / `just lint_fix` | Проверка Ruff / исправления |
| `just typecheck` | Строгий mypy для библиотеки и тестов |
| `just test` | Тесты с model extras и одним runtime; по умолчанию без `model` |
| `just precommit` | Форматирование, lint, типы, тесты и lock |
| `just build` | Сборка через `uv build --no-sources --clear` |

Для сфокусированных изменений распознавания:

```sh
uv run --extra gigaam-v4 --extra smart-turn --extra livekit-turn --extra cpu pytest tests/test_recognition.py tests/test_sources.py
```

Для сравнения Smart Turn с эталоном задайте `STTLAB_SMART_MODEL`, `STTLAB_SMART_PCM` и `STTLAB_SMART_REFERENCE` ([отдельный интерпретатор с эталонной реализацией](../llm/lumivox-sttlab/references/development.md)). `just v4-test ROOT DEVICE` проверяет обе головы v4, все режимы и потоковые контексты на закреплённой записи. `ROOT` содержит `onnx/`, `DEVICE` — `cpu` или `cuda`. `just v4-bench ROOT DEVICE WAV` сравнивает режимы загрузки на шести секундах речи. Обычные тесты не доказывают размещение операций на GPU или качество распознавания.

## Структура и границы

- `src/lumivox_sttlab/`: типизированная библиотека распознавания, model adapters и источники.
- `tests/`: детерминированные тесты и opt-in тесты `model`.
- `doc/en/`, `doc/ru/`: эквивалентная документация.
- `doc/llm/lumivox-sttlab/`: skill агента с тематическими справочниками.
- `.agent/`: архитектура, решения, задачи и исследования.
- `data/`: игнорируемые записи, веса и изолированные окружения исследований.

Перед реализацией прочитайте [архитектуру](../../.agent/architecture.md), [открытые решения](../../.agent/open-questions.md) и [трекер задач](../../.agent/tasks/README.md). Исследовательские скрипты могут требовать исторических зависимостей; это не production-примеры и не условия обычного импорта.

Модели переиспользуются; изменяемое состояние run изолировано и ограничено. Сохраняйте sample-time и порядок результатов. Не добавляйте транспортную политику, глобальные очереди или автоматическую загрузку моделей. Вызовы блокирующие; последовательное чередование run не доказывает безопасность одновременного native inference.

При изменении API, поведения или установки одновременно обновляйте автономный skill, его русскую версию, README и затронутые страницы на обоих языках. Проверяйте примеры от лица потребителя. После проверки сохраняйте решения в БЗ, измерения — в `.agent/research/`, затем удаляйте завершённые задачи из очереди.
