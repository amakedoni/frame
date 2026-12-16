# Обогащение данных для поиска спама и повреждений дорог

Курсовая работа Александра Македонского и Владимира Гурцева, группа 201 МАИ.

На комментариях YouTube мы проверяли, как дополнительные примеры влияют на распознавание спама. На снимках дорог искали четыре вида повреждений и оценивали, насколько точно модель определяет границы каждого дефекта.

[Анализ данных в Jupyter](notebooks/01_initial_eda.ipynb) · [Правила разметки](docs/annotation_codebook.md) · [Журнал работ](https://docs.google.com/spreadsheets/d/1eKTf9lv4wn08cCIXezxPcAv8wK-EnIC8t8nCBzanycE/edit)

## Материалы проекта

| Этап | Что смотреть |
| --- | --- |
| Исходные данные | [Наборы и источники](docs/first_session_requirements.md), [первичная проверка](reports/initial_eda.md), [контрольные суммы](logs/downloads.json) |
| Подготовка разметки | [Отбор примеров](reports/annotation_preparation.md), [настройки для текста](annotation/label_studio/youtube.xml) и [фото](annotation/label_studio/rdd.xml) |
| Пилотная разметка | [Источники](reports/november_sources.md), [два прохода](annotation/november/README.md), [сопоставление ответов](reports/annotation_agreement.md) |

Мы сравнили шесть вариантов обучающих данных. Комментарии разделили по видео, фотографии сгруппировали по участкам дороги. Текстовый классификатор использует символьные признаки TF-IDF и LinearSVC. Для поиска повреждений мы обучили свёрточную сеть с нуля.

Результаты обучения, подтверждение импорта в SciBox и демонстрационные ноутбуки собраны отдельно. В репозитории можно повторить первичный анализ и проверить процедуру разметки.

## Запуск

Нужны Python 3.12 и PowerShell. Загрузчик получает [YouTube Spam Collection](https://doi.org/10.24432/C58885) и американскую часть [RDD2022](https://doi.org/10.6084/m9.figshare.21431547).

~~~powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe scripts/download_data.py
.venv/Scripts/python.exe scripts/eda.py
.venv/Scripts/python.exe -m unittest discover -s tests
~~~

Расчёт создаёт таблицы в `data/processed` и диаграммы в `reports/figures`. Их можно посмотреть в выполненном ноутбуке без повторной загрузки данных.

Для анализа используются NumPy, pandas, Pillow и Matplotlib. Конфигурации Label Studio лежат в `annotation/label_studio`, а зависимости разметки — в [отдельном файле](annotation/requirements.txt). Инструменты чтения и сверки экспортов находятся в [scripts](scripts).
