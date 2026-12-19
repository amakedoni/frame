"""Rebuild the archived set of 39 unresolved cases from the previous December review."""

import argparse
import csv
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
import json


HERE = Path(__file__).resolve().parent
ANNOTATION = HERE.parents[1] / 'results/roads/annotation/history/december_label_studio'


def load(name):
    return json.loads((ANNOTATION / name).read_bytes())


def by_id(rows):
    return {r['id']: r for r in rows}


def description(pairs, left, right):
    def unmatched(boxes, side):
        used = {p[side] for p in pairs}
        return ', '.join(f'{side.upper()}{i} {b["label"]}' for i, b in enumerate(boxes, 1) if i not in used) or 'нет'

    def note(p):
        a = f'A{p["a"]} {p["a_class"]}'
        b = f'B{p["b"]} {p["b_class"]}'
        return f'{a} ↔ {b} (IoU {p["iou"]:.2f})'

    matched = '; '.join(note(p) for p in pairs) or 'нет'
    return f'Пары геометрии: {matched}. Без пары A: {unmatched(left, "a")}. Без пары B: {unmatched(right, "b")}.'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--zip', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit('Choose an empty output folder so that private exports cannot enter the package.')
    if args.zip.resolve().is_relative_to(args.output.resolve()):
        raise SystemExit('Keep the ZIP outside the package directory.')
    source = load('passes.json')
    matching = load('metrics.json')['current_AB']['by_image']
    decisions = load('visual_decisions.json')
    a, b = by_id(source['A']), by_id(source['B'])
    c = by_id(load('road_reviewed.json'))
    cases = []
    with ZipFile(args.dataset) as data:
        original = by_id([json.loads(r) for r in data.read('data/road_real.jsonl').splitlines()])
        for key in sorted(decisions):
            if not decisions[key]['pending']:
                continue
            r = original[key]
            file = f'images/{key}.jpg'
            content = data.read(r['image'])
            digest = sha256(content).hexdigest()
            if not (digest == r['sha256'] == a[key]['sha256'] == b[key]['sha256'] == c[key]['sha256']):
                raise ValueError(f'JPEG hash mismatch: {key}')
            path = args.output / file
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
            cases.append(dict(id=key, image=file, sha256=digest, width=r['width'], height=r['height'],
                              A=a[key]['boxes'], B=b[key]['boxes'], C=c[key]['boxes'],
                              pairs=matching[key], note=decisions[key]['note'],
                              summary=description(matching[key], a[key]['boxes'], b[key]['boxes'])))
    if len(cases) != 39:
        raise ValueError(f'Expected 39 unresolved cases in the December review, found {len(cases)}.')
    baseline = dict(passes_sha256=sha256((ANNOTATION / 'passes.json').read_bytes()).hexdigest(),
                    consensus=sha256((ANNOTATION / 'road_reviewed.json').read_bytes()).hexdigest())
    packet = json.dumps(dict(baseline=baseline, cases=cases), ensure_ascii=False, allow_nan=False).replace('<', '\\u003c')
    html = (HERE / 'review_template.html').read_text(encoding='utf-8').replace('__FRAME_REVIEW_DATA__', packet)
    (args.output / 'index.html').write_text(html, encoding='utf-8')
    (args.output / 'cases.json').write_text(packet + '\n', encoding='utf-8')
    with (args.output / 'cases.csv').open('w', encoding='utf-8-sig', newline='') as csv_file:
        rows = csv.DictWriter(csv_file, fieldnames=['id', 'image', 'note', 'summary'])
        rows.writeheader()
        rows.writerows({col: r[col] for col in rows.fieldnames} for r in cases)
    instructions = ('# Согласование дорожной разметки\n\n'
                    'Откройте index.html после фиксации обоих независимых экспортов. '
                    'Пройдите карточки по порядку, запишите обоснование и скачайте журнал. '
                    'Для продолжения загрузите свой журнал в том же архиве.\n\n'
                    'Фото Leonardo Zambrano, EcuPDD, CC BY 4.0. https://doi.org/10.5281/zenodo.20454801\n')
    (args.output / 'README.md').write_text(instructions, encoding='utf-8')
    args.zip.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.zip, 'x', compression=ZIP_DEFLATED) as out:
        for path in sorted(args.output.rglob('*')):
            if path.is_file():
                out.write(path, path.relative_to(args.output).as_posix())
    print(f'{len(cases)} reviewed cases with original JPEGs.')


if __name__ == '__main__':
    main()
