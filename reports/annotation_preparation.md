# Подготовка данных для разметки

В октябре на исходных наборах проверили правила на 50 комментариях и 50 снимках. Для [ноябрьского пилота](../annotation/november/README.md) из других источников отобрали 60 комментариев и 60 фотографий.

| Этап | Программа |
| --- | --- |
| Подготовить задания без исходных ответов | [prepare_annotation_pilot.py](../scripts/prepare_annotation_pilot.py) |
| Проверить фотографии и подготовить новые примеры | [prepare_image_candidates.py](../scripts/prepare_image_candidates.py), [prepare_november_candidates.py](../scripts/prepare_november_candidates.py) |
| Открыть локальные проекты участников | [start_annotation.ps1](../scripts/start_annotation.ps1), [setup_annotation_projects.py](../scripts/setup_annotation_projects.py) |
| Проверить формат и сопоставить результаты | [check_november_annotations.py](../scripts/check_november_annotations.py), [compare_november_exports.py](../scripts/compare_november_exports.py) |

В [правилах](../docs/annotation_codebook.md) заданы классы и порядок разбора спорных случаев. Задания, изображения и ответы участников хранятся отдельно от кода.
