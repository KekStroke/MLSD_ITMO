# MLSD_ITMO

**Self-Supervised Representation Learning for Rare Events in Continuous Signals**

Учебный исследовательский проект по курсу ML System Design в ИТМО: разработка
SSL-энкодера для извлечения представлений редких событий из непрерывных сигналов,
в которых преобладают фоновые данные. Проверяем представления на записях
морских млекопитающих.

## Демонстратор

Загрузите запись гидрофона или откройте встроенный пример. Детектор OrcaHello отмечает
возможные вокализации косаток. Нажатие на интервал проигрывает фрагмент, а таблицу
с границами в секундах и оценками модели можно скачать в CSV.

Для запуска нужны Python 3.12 и uv. Из корня ветки `hw_4_demo` выполните:

```shell
uv run --locked --extra demo python -m src.detector download
uv run --locked --extra demo python -m src.demo
```

Откройте [демонстратор](http://127.0.0.1:8764). После загрузки весов (103 МБ) он работает
без интернета. Принимается один PCM WAV с одним или двумя каналами, от 3 до 60 секунд,
до 24 МиБ. Для вызова API отправьте WAV как тело запроса. В Windows PowerShell
используйте `curl.exe`:

```shell
curl -H "Content-Type: audio/wav" --data-binary @src/bush-point.wav http://127.0.0.1:8764/api/detect
```

В примере использованы первые 12 секунд записи Orcasound в Bush Point от 7 сентября 2021 г.,
переведённые в моно, 20 кГц. Фрагмент распространяется под той же лицензией, что и
исходная запись. [Запись DORI-SRKW](https://huggingface.co/datasets/DORI-SRKW/orcasound_hackathon2024/blob/b5aefd514724650a4e21b117a0715e1baa7a746f/validation/positive/000/rpi-bush-point_2021_09_07_10_54_27.flac) · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) · [Веса OrcaHello и условия использования](https://huggingface.co/orcasound/orcahello-srkw-detector-v1/tree/f8705749f36d65d870cc7b5d21e71802ae77059e).

## Цель и задачи проекта

Цель — разработать и исследовать метод самосупервизорного обучения (SSL),
позволяющий извлекать информативные представления редких событий при низкой
частоте их появления.

1. Изучить существующие методы SSL для временных рядов и их ограничения при работе
   с редкими событиями.
2. Разработать подход к обучению SSL-энкодера с учётом преобладания фона.
3. Провести экспериментальную оценку на акустике морских млекопитающих.
4. Сравнить подход с существующими SSL-моделями на downstream-задачах классификации
   и обнаружения событий; исследовать применимость к другим временным рядам.

## ДЗ3. Обучение моделей и подготовка пилота

Акустический отбор окон при дообучении EAT не улучшил распознавание типов сигналов косаток.
[Сравнение моделей](docs/experiments/README.md) · [План пилота](docs/ml_system_design_doc.md#3-подготовка-пилота) · [EDA и примеры аудио](docs/eda/README.md).

## Требования

- Git.
- Python 3.12.
- uv 0.9.25. Установка: `python -m pip install uv==0.9.25`.

Этого достаточно для пересчёта метрик и обучения линейной головы
по готовым признакам. Для дообучения самого EAT нужен отдельный
стек PyTorch и fairseq. [Инструкция по обучению](docs/h04.md).

## Быстрый старт

Клонируйте репозиторий, перейдите на ветку сдачи и подготовьте окружение:

```shell
git clone https://github.com/KekStroke/MLSD_ITMO.git
cd MLSD_ITMO
git switch hw_4_demo
uv sync --locked --extra experiments
uv run --locked pre-commit install
uv run --locked pre-commit run --all-files
```

`uv sync --locked` создаёт `.venv` и устанавливает зависимости из lock-файла.
После установки hook проверки запускаются автоматически перед каждым коммитом.
Команды одинаковы для PowerShell, Linux и macOS; активация `.venv` не требуется.

## Проверки и автоисправление

```shell
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pre-commit run --all-files --show-diff-on-failure
uv run --locked python -m compileall -q src
```

Для автоисправления используйте `uv run --locked ruff check --fix .` и
`uv run --locked ruff format .`. Pre-commit дополнительно проверяет YAML/TOML,
конфликты слияния, размер файлов, пробелы в конце строк и завершающий перевод строки.
GitHub Actions повторяет проверки при push и открытии PR.

## Структура

```text
.
├── .github/
│   └── workflows/quality.yml       # CI: Ruff и pre-commit
├── docs/
│   ├── eda/                       # Исходные данные и диагностика
│   ├── experiments/               # Сравнение моделей и агрегаты по классам
│   └── ml_system_design_doc.md    # Исследование, пилот и внедрение
├── src/
│   ├── h04.py                     # Отбор окон для дообучения EAT
│   ├── train_eat.py               # Доменное дообучение энкодера
│   ├── extract_eat.py             # Признаки клипов для линейной головы
│   ├── probe.py                   # Выбор слоя и обучение линейной головы
│   ├── detector.py                # CPU-инференс OrcaHello
│   └── demo.py                    # Локальный веб-интерфейс и HTTP API
├── .pre-commit-config.yaml
├── .python-version
├── pyproject.toml
└── uv.lock
```

В Git хранятся код, протокол и агрегаты. Для расчёта опубликованных
метрик по классам достаточно CSV из отчёта. В демонстратор включён короткий открытый
пример Orcasound. Для повторного обучения
понадобятся исходное аудио и чекпойнт EAT.
