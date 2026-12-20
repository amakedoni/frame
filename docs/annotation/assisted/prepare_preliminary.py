"""Build the 73-photo offline review and SciBox import from the published revision."""

import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import quote
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[2] / 'results/roads/annotation'


def load(path):
    return json.loads(path.read_bytes())


def dump(data):
    return json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n'


def index(rows):
    by_id = {r['id']: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError('Повтор идентификатора снимка.')
    return by_id


def match_boxes(a, b):
    values = []
    for left in a:
        x, y, u, v = left['xyxy']
        for right in b:
            l, t, r, d = right['xyxy']
            shared = max(0, min(u, r)-max(x, l)) * max(0, min(v, d)-max(y, t))
            score = shared / ((u-x)*(v-y)+(r-l)*(d-t)-shared)
            if score >= .5:
                values.append((score, left['index'], right['index']))
    used_a, used_b = set(), set()
    for score, i, j in sorted(values, reverse=True):
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
            yield dict(a=i, b=j, a_class=a[i-1]['label'], b_class=b[j-1]['label'], iou=score)


def task(frame, href, version):
    width, height = frame['width'], frame['height']
    regions = []
    for i, box in enumerate(frame['C'], 1):
        x, y, u, v = box['xyxy']
        if not (0 <= x < u <= width and 0 <= y < v <= height):
            raise ValueError(f"Рамка вне снимка {frame['id']}.")
        regions.append(dict(id=f"{frame['id']}-box{i}", from_name='damage', to_name='image',
                            type='rectanglelabels', original_width=width, original_height=height,
                            image_rotation=0, value=dict(x=x*100/width, y=y*100/height,
                                width=(u-x)*100/width, height=(v-y)*100/height, rotation=0,
                                rectanglelabels=[box['label']])))
    status = 'discuss' if frame['expert']['uncertain'] else 'accept' if regions else 'no_damage'
    regions.append(dict(id=f"{frame['id']}-review", from_name='review', to_name='image',
                        type='choices', value=dict(choices=[status])))
    if status == 'discuss':
        reason = ' '.join(point['reason'] for point in frame['expert']['uncertain'])
        regions.append(dict(id=f"{frame['id']}-reason", from_name='reason', to_name='image',
                            type='textarea', value=dict(text=[reason])))
    return dict(data=dict(item_id=frame['id'], image=href, image_sha256=frame['sha256']),
                predictions=[dict(model_version=version, result=regions)])


def build(archive, output, image_base, original_archive=None):
    if output.exists() and any(output.iterdir()):
        raise ValueError('Укажите пустую папку для комплекта.')
    consensus_path = RESULTS / 'road_reviewed.json'
    prior_path = RESULTS / 'history/december_expert/road_reviewed.json'
    historic_path = RESULTS / 'history/december_label_studio/road_reviewed.json'
    consensus = index(load(consensus_path))
    prior = index(load(prior_path))
    historic = index(load(historic_path))
    passes = load(RESULTS / 'passes.json')
    a, b = index(passes['A']), index(passes['B'])
    decisions = load(RESULTS / 'visual_decisions.json')
    stats = load(RESULTS / 'metrics.json')
    evidence = load(RESULTS / 'independent_audit.json')
    ecupdd = index(load(RESULTS / 'ecupdd_source_boxes.json')['items'])
    version = sha256(consensus_path.read_bytes()).hexdigest()
    prior_version = sha256(prior_path.read_bytes()).hexdigest()
    historic_version = sha256(historic_path.read_bytes()).hexdigest()
    if (version != stats['adjudication']['review_sha256']
            or prior_version != stats['adjudication']['previous_review_sha256']
            or historic_version != stats['adjudication']['original_consensus_sha256']
            or not (73 == len(consensus) and consensus.keys() == prior.keys() == historic.keys() == a.keys()
                    == b.keys() == decisions.keys() == ecupdd.keys())):
        raise ValueError('Не совпадают версии сохранённых рамок.')
    files = output / 'images'
    files.mkdir(parents=True, exist_ok=True)
    cards, tasks, manifest = [], [], []
    with ExitStack() as stack:
        source = stack.enter_context(ZipFile(archive))
        full = stack.enter_context(ZipFile(original_archive)) if original_archive else None
        if full is not None:
            (output/'originals').mkdir()
        original = index([json.loads(line) for line in source.read('data/road_real.jsonl').splitlines()])
        if original.keys() != consensus.keys():
            raise ValueError('Состав дорожного пополнения в архиве отличается.')
        for key,row in consensus.items():
            archived = original[key]
            dims = {f:row[f] for f in ('width','height','sha256')}
            if not all(r[f] == value for f,value in dims.items() for r in (archived,a[key],b[key],prior[key],historic[key])):
                raise ValueError(f'Отличаются версия снимка или его размеры {key}.')
            if not key.startswith('REAL-R') or not key[6:].isdigit():
                raise ValueError(f'Недопустимый ID {key}.')
            picture = source.read(archived['image'])
            if sha256(picture).hexdigest() != row['sha256']:
                raise ValueError(f'Не совпадает SHA-256 снимка {key}.')
            name = f'{key}.jpg'
            (files / name).write_bytes(picture)
            rel = f'images/{name}'
            original_link = None
            if full is not None:
                origin = ecupdd[key]
                raw = full.read(origin['source_member'])
                if sha256(raw).hexdigest()!=origin['original_sha256'] or origin['dataset_sha256']!=row['sha256']:
                    raise ValueError(f'Не совпадает версия исходного JPEG {key}.')
                original_link = f'originals/{name}'
                (output/original_link).write_bytes(raw)
            pairs = list(match_boxes(a[key]['boxes'], b[key]['boxes']))
            links = ', '.join(f"A{p['a']} {p['a_class']} и B{p['b']} {p['b_class']} (IoU {p['iou']:.2f})" for p in pairs)
            notes = ' '.join(f"{role} — {r['status']}. {' '.join(r['reasons'])}" for role,r in (('A',a[key]),('B',b[key])))
            card = dict(id=key, image=rel, original=original_link, **dims, A=a[key]['boxes'], B=b[key]['boxes'], C=row['boxes'],
                        previous=prior[key]['boxes'], historic=historic[key]['boxes'], pairs=pairs, expert=decisions[key],
                        note=f"{decisions[key]['note']} {notes}", summary=f"Пары по IoU ≥ 0,50. {links or 'Пар нет.'}")
            cards.append(card)
            tasks.append(task(card, image_base + quote(name), f'frame-preliminary-{version[:12]}'))
            manifest.append(dict(id=key, image=rel, **dims, rectangles=len(row['boxes'])))
    baseline = dict(consensus=version, previous_consensus=prior_version,
                    historic_consensus=historic_version, independent_audit=evidence['source_audit_sha256'],
                    exports=stats['export_sha256'], manifest=stats['manifest_sha256'])
    payload = dump(dict(mode='independent-audit-v1', cases=cards, baseline=baseline)).replace('<','\\u003c')
    template = (HERE.parent/'review_template.html').read_text(encoding='utf8')
    (output/'ПРОВЕРКА.html').write_text(template.replace('__FRAME_REVIEW_DATA__', payload), encoding='utf8')
    (output/'scibox_predictions.json').write_text(dump(tasks), encoding='utf8')
    (output/'manifest.json').write_text(dump(dict(baseline=baseline, items=manifest)), encoding='utf8')
    (output/'roads.xml').write_bytes((HERE.parent/'roads.xml').read_bytes())
    (output/'independent_box_audit.csv').write_bytes((RESULTS/'independent_box_audit.csv').read_bytes())
    (output/'audit_summary.json').write_text(dump(evidence),encoding='utf8')
    instructions = (HERE/'preliminary_review.md').read_text(encoding='utf8')
    (output/'ПРОЧТИ.md').write_text(instructions.replace('`prepare_preliminary.py`',
                                                       'скрипт `prepare_preliminary.py` из репозитория'), encoding='utf8')
    print(f'73 снимка, {sum(m["rectangles"] for m in manifest)} рамок, SHA-256 {version}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--original-archive', type=Path)
    parser.add_argument('--image-base', default='/data/local-files/?d=frame_review_73/images/')
    args = parser.parse_args()
    build(args.archive, args.output, args.image_base, args.original_archive)
