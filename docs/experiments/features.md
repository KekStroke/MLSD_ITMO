# Оценка EAT на типах сигналов косаток

## Извлечение признаков

Используйте окружение EAT для Python 3.10 с PyTorch и torchaudio 2.1.2.
Для чтения и передискретизации аудио нужны `soundfile==0.12.1` и
`scipy==1.11.4`. [Подготовка окружения и модели](../h04.md).

В файле когорты `olga.json` нужны `fingerprint` и массив `rows` с полями
`row_id`, `split`, `path`, `start_seconds`, `end_seconds`, `label` и `group`.
Извлекаются только строки `train` в исходном порядке. Если WAV перенесены,
передайте `--audio-map audio_paths.json` со словарём `row_id → путь к файлу`.

Задайте `EAT_DIR` путём к исходникам EAT. Из корня проекта выполните команду
для каждого checkpoint, указав отдельный выходной каталог:

```bash
CHECKPOINT=models/h04-coverage.pt
SHA256=$(sha256sum "$CHECKPOINT" | cut -d' ' -f1)
python -m src.extract_eat \
  --eat-dir "$EAT_DIR" --checkpoint "$CHECKPOINT" --sha256 "$SHA256" \
  --format fairseq --cohort olga.json --output artifacts/features/coverage --device cuda
```

Формат `fairseq` подходит для опубликованного EAT-base epoch10 и результата
`src.train_eat`. Для исследовательских архивов с
`encoder.format=marine_ssl_native_eat_encoder_v1` укажите
`--format student-export`. SHA-256 исходного `EAT-base-epoch10/model.pt` —
`2e73f84a7acba3a0706144ee65699b769fa364627c0c82ad452d814e81e55852`.
Для CPU используйте `--device cpu`.

Из каждого интервала берётся первый канал на 16 кГц. Короткие клипы
дополняются до 200 мс, длинные делятся на равные части до пяти секунд.
После извлечения 128 mel-полос слои 6, 9 и 12 дают по 768 координат.
Для каждого слоя по всем полным временным патчам считаются среднее и
стандартное отклонение (`ddof=0`). Файл `pooled.npy` содержит
`float32`-массив формы «число клипов × 3 × 1536», а `features.json` —
порядок строк и слоёв, контрольные суммы признаков и весов.
[Расчёт признаков](../../src/extract_eat.py).

## Обучение и оценка линейной головы

В файле аудита `source_cohort_fingerprint` должен совпадать с `fingerprint`
когорты. Три записи `selection.folds` содержат упорядоченные списки
`train_row_ids` и `validation_row_ids`. Скрипт проверяет разбиение по
`group`, а при наличии — также по `recording_id` и контрольной сумме аудио.
Запустите из корня проекта в окружении Python 3.12:

```bash
uv run --locked --extra experiments python -m src.probe \
  --cache artifacts/features/coverage --cohort olga.json --audit olga_audit.json
```
