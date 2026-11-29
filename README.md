# Pruning ранних vs поздних Transformer-блоков

Qwen2.5-7B Base, [WikiText-2 raw](https://huggingface.co/datasets/Salesforce/wikitext). Сравниваем одинаковые бюджеты в блоках 1–14 и 15–28. Одна исходная модель и по две версии при каждой доле 10, 20, 30, 40, 50, 60, 70%. Измерения выполняются сразу после маски на validation и test. Обучение Qwen выполнялось до нашего исследования.

## Локально на Ubuntu

Из корня распакованного репозитория, Python 3.12:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m jupyterlab
```

Откройте Pruning.ipynb и выполните Run All. В новом окружении начнётся загрузка 15,23 ГБ весов с Hugging Face в .qwen_cache/; до запуска оставьте свободное место под веса и библиотеки. На CUDA используйте подходящую сборку PyTorch вместо CPU-сборки. На компьютере с медленным BF16 вычисление на CPU может занять существенно больше времени. В нашем окружении CLI с готовым кешем занял 45.2 мин (CPU, 8 потоков). Замер относится к расширенной серии.

Альтернатива Jupyter:

```bash
python test_experiment.py
python experiment.py
python plot_results.py
python verify_checkpoint.py
```

CLI и notebook используют одну реализацию. Веса читаются по одному блоку. PRUNING_OUT меняет папку таблиц (по умолчанию results); PRUNING_CACHE — кеш; PRUNING_THREADS — потоки CPU. Для CPU с ограниченной оперативной памятью можно задать перед запуском `export MALLOC_ARENA_MAX=2 ONEDNN_PRIMITIVE_CACHE_CAPACITY=8`. Чтобы сохранить поставляемые CSV для сравнения, задайте другой PRUNING_OUT. Необязательный PRUNING_RESUME_DIR включает контрольные точки после блоков 7, 14, 21, 28. Для этого подготовьте ещё около 3,5 ГБ на диске. При возобновлении сохраните состав, версии, пути, устройство и параметры. Время в run.json относится к текущему вызову.

## Google Colab

В extended/ есть автономный Pruning_extended.ipynb. Загрузите его в Colab, выберите GPU, выполните установку из вводной ячейки и Run all. Другой путь — оба скрипта из этой же папки: run_extended.py рассчитывает CSV, plot_extended.py строит рисунки. Автономный вариант по умолчанию пишет в results_extended/. Инструкция скачивания results_extended.zip прилагается. Чтобы использовать demo с этими файлами, укажите PRUNING_OUT до запуска подготовительной ячейки.

## Результаты

По 60 статей, окно 128 токенов, по 7620 целевых позиций на конфигурацию и разбиение. В validation при 50% Baseline / Early / Late дали 2,000 / 2,359 / 8,110. Разность Early − Late равна −5,751, точечный 95%-й интервал [−6,225; −5,313]. На test — −5,656, [−6,104; −5,216]. Полная сетка находится в results/summary.csv. Для доли 0 ранняя и поздняя стратегии имеют один общий Baseline.

| Путь | Содержание |
|---|---|
| Pruning.ipynb, experiment.py | Полный эксперимент |
| Defense_demo.ipynb | D1: токены; D2: реальная маска Qwen; D3: бюджеты; D4: пересчёт измерений |
| test_experiment.py, verify_checkpoint.py | Тесты правила отбора, причинности и стандартный forward на настоящей статье |
| plot_results.py | Парные bootstrap-интервалы и 6 графиков в PNG/SVG |
| results/articles.csv | Потеря и точные предсказания каждой статьи |
| results/masks.csv | Блоки и матрицы: выбранные позиции и исходные нули |
| results/summary.csv, paired.csv, metric_intervals.csv | Сводка, парные разности, интервалы для рисунков |
| results/run.json, environment.json, checks/ | Окружение, длительность и независимая сверка |
| extended/ | Автономный комплект расширенных файлов |
| report/ | Отчёт PDF, DOCX и TeX |

Защита: после полного опыта либо из опубликованных results/ запустите подготовку в Defense_demo.ipynb, затем D1–D4. Полный прогон при этом не требуется. Для D2 нужен кеш исходных весов, для D3–D4 — таблицы. Маска хранится в плотных матрицах; скорость и экономия памяти не были предметом сравнения.

[Qwen2.5-7B Base, закреплённая версия](https://huggingface.co/Qwen/Qwen2.5-7B/tree/d149729398750b98c0af14eb82c78cfe92750796) · [Метод Han et al.](https://arxiv.org/abs/1506.02626)
