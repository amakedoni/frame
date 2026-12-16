"""Проверка двух версий разметки EcuPDD без изменения исходных рамок."""
import argparse
import json
from pathlib import Path
from statistics import mean
from zipfile import ZipFile


def iou(a, b):
    dx = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    dy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return dx * dy / (area_a + area_b - dx * dy)


def pairs(left, right, threshold=0.5):
    """Сначала ищем пересечения в одном кадре, затем проверяем класс."""
    candidates = [(iou(a['xyxy'], b['xyxy']), i, j)
                  for i, a in enumerate(left) for j, b in enumerate(right)]
    used_a, used_b = set(), set()
    for overlap, i, j in sorted(candidates, reverse=True):
        if overlap < threshold:
            break
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
            yield left[i], right[j], overlap


def compare(archive, review):
    with ZipFile(archive) as source:
        first = {row['id']: row for row in map(json.loads, source.read('data/road_real.jsonl').splitlines())}
    second = {row['item_id']: row for row in json.loads(review.read_text(encoding='utf-8-sig'))['roads']}
    if first.keys() != second.keys():
        raise ValueError('Ожидались одни и те же снимки')
    scores, agreed, to_average = [], [], []
    for key, row in first.items():
        other = second[key]
        if (row['width'], row['height']) != (other['width'], other['height']):
            raise ValueError(f'Размеры не совпадают для {key}')
        for a, b, overlap in pairs(row['boxes'], other['boxes']):
            scores.append(overlap)
            if a['label'] != b['label']:
                continue
            agreed.append(overlap)
            x, y = a['xyxy'], b['xyxy']
            avg = [(u + v) / 2 for u, v in zip(x, y)]
            assert 0 <= avg[0] < avg[2] <= row['width'] and 0 <= avg[1] < avg[3] <= row['height']
            to_average.append((iou(x, avg) + iou(y, avg)) / 2)
    return dict(photos=len(first), pairs=len(scores), same_class=len(agreed),
                unpaired_a=sum(len(r['boxes']) for r in first.values()) - len(scores),
                unpaired_b=sum(len(r['boxes']) for r in second.values()) - len(scores),
                all_pairs_iou=mean(scores) if scores else None,
                same_class_iou=mean(agreed) if agreed else None,
                iou_to_average=mean(to_average) if to_average else None)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('review', type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.archive, args.review), indent=2))
