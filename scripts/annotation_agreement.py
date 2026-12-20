"""Сверка сохранённых заданий и отдельных экспортов Label Studio."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import pandas as pd
from IPython.display import display

if __package__:
    from .compare_boxes import pairs
else:
    from compare_boxes import pairs



from hashlib import sha256
from math import isfinite

from statistics import median


STATUSES = ('accept', 'discuss', 'exclude', 'no_damage')


def agreement_table(values, categories):
    counts = Counter(values)
    table = pd.DataFrame([[counts[a, b] for b in categories] for a in categories],
                         index=categories, columns=categories)
    table.index.name = 'A ↓ / B →'
    n = int(table.to_numpy().sum())
    same = sum(counts[label, label] for label in categories)
    counts_by_category = []
    for label in categories:
        left, right = int(table.loc[label].sum()), int(table[label].sum())
        overlap = counts[label, label]
        counts_by_category.append(dict(label=label, A=left, B=right, matched_class=overlap,
                                       fraction_A=overlap/left if left else None,
                                       fraction_B=overlap/right if right else None))
    marginal_products = [r['A'] * r['B'] for r in counts_by_category]
    p_o = same / n if n else None
    p_e = sum(marginal_products) / n**2 if n else None
    kappa = (p_o - p_e) / (1 - p_e) if n and p_e < 1 else None
    return table, dict(n=n, same=same, marginal_products=marginal_products,
                       labels=list(categories), matrix=table.to_numpy().tolist(), counts_by_category=counts_by_category,
                       p_o=p_o, p_e=p_e, percentage=100*p_o if n else None, kappa=kappa)


def show_agreement(title, values, categories):
    table, m = agreement_table(values, categories)
    print(title)
    display(table)
    n = m['n']
    if not n:
        print('Пар для расчёта нет.')
        return m
    products = ' + '.join(f"{r['A']}×{r['B']}" for r in m['counts_by_category'])
    print(f"p_o = {m['same']}/{n} = {m['p_o']:.6f}. Percentage Agreement = {m['percentage']:.2f} %")
    print(f"p_e = ({products})/{n}² = {m['p_e']:.6f}")
    if m['kappa'] is None:
        print('κ не определена при p_e = 1.')
    else:
        print(f"κ = ({m['p_o']:.6f} − {m['p_e']:.6f})/(1 − {m['p_e']:.6f}) = {m['kappa']:.6f}")
    return m


CLASSES = ('D00', 'D10', 'D20', 'D40')


def pilot_pairs(folder, kind):
    runs_ab = []
    for side in ('A', 'B'):
        tasks = json.loads((folder / f'{side}_{kind}_assistant.json').read_bytes())
        side_rows = {}
        for task in tasks:
            item = task['data']
            assert item['item_id'] not in side_rows
            prediction, = task['predictions']
            regions = prediction['result']
            choices = {r['from_name']: r['value']['choices'][0]
                       for r in regions if r['type'] == 'choices' and r['value']['choices']}
            side_rows[item['item_id']] = dict(choices, fingerprint=item['task_sha256'], regions=regions)
        runs_ab.append(side_rows)
    left, right = runs_ab
    assert left.keys() == right.keys()
    assert all(left[key]['fingerprint'] == right[key]['fingerprint'] for key in left)
    return [(key, left[key], right[key]) for key in left]



def verify_text_addition(inputs, real, test):
    dataset = inputs / 'data/Датасеты_итог_Македонский_Гурцев.zip'
    if dataset.is_file():
        with ZipFile(dataset) as archive:
            collected_real = list(map(json.loads, archive.read('data/text_real.jsonl').splitlines()))
            collected_test = list(map(json.loads, archive.read('data/text_test.jsonl').splitlines()))
        for selected, collected in [(real, collected_real), (test, collected_test)]:
            assert {(r['id'], r['label']) for r in selected} == {(r['id'], r['label']) for r in collected}
        for field in ('group', 'channel_group', 'split_group'):
            assert {r[field] for r in collected_real}.isdisjoint(r[field] for r in collected_test)
    reviewed_rows = inputs / 'annotation/december/Разметка_173.json'
    reviewed = {row['item_id']: row for row in json.loads(reviewed_rows.read_bytes())['text']}
    assert set(reviewed) == {row['id'] for row in real}
    same_labels = sum(row['label'] == reviewed[row['id']]['label'] for row in real)
    mismatched = [row['id'] for row in real
                  if sha256(row['text'].encode()).hexdigest() != reviewed[row['id']]['sha256']]
    return same_labels, mismatched


def unpack_controls(result, name, kind, value):
    matches = [r for r in result if r['from_name'] == name]
    if len(matches) > 1 or any(r['type'] != kind for r in matches):
        raise ValueError(f'Некорректное поле {name}')
    return matches[0]['value'][value] if matches else None


def measured_seconds(value):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value <= 0:
        raise ValueError(f'Некорректное активное время {value!r}')
    return value



def result_sha256(regions):
    raw = json.dumps(regions, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return sha256(raw.encode('utf-8')).hexdigest()


def assisted_context(manifest, folder, side, cohort, items):
    profile = manifest['profiles'][side]
    drafts = json.loads((folder / 'drafts' / f'{side}_{cohort}.json').read_bytes())
    original = profile['prediction_sha256'][cohort]
    expected = {r['id'] for r in items}
    if profile['role'] != side or drafts.keys() != expected or original.keys() != expected:
        raise ValueError(f'{side} {cohort}: исходные предложения не соответствуют манифесту')
    return dict(side=side, version=profile['model_version'], original=original,
                drafts=drafts, agent_timing=profile['timing'])


def read_assisted_origin(task, config):
    data = task['data']
    key = data['item_id']
    expected = config['original'][key]
    if (data.get('frame_review_role') != config['side'] or data.get('frame_ai_model') != config['version']
            or data.get('frame_prediction_sha256') != expected):
        raise ValueError(f'{key}: экспорт другого прохода или версии предложений')
    if result_sha256(config['drafts'][key]) != expected:
        raise ValueError(f'{key}: исходное предложение отличается от сохранённой версии')
    # Полный JSON Label Studio CE может перечислять в predictions ID вместо объектов.
    # Неизменённое предложение и его SHA-256 в любом случае есть в пакете пересчёта.
    annotation, = task['annotations']
    predictions = task.get('predictions') or []
    if predictions:
        if len(predictions) != 1:
            raise ValueError(f'{key}: в экспорте несколько предложений')
        proposed, = predictions
        if isinstance(proposed, dict):
            valid = proposed['model_version'] == config['version'] and result_sha256(proposed['result']) == expected
        else:
            parent = annotation.get('parent_prediction')
            valid = type(proposed) is int and proposed > 0 and parent in (None, proposed)
        if not valid:
            raise ValueError(f'{key}: экспорт содержит другую предварительную разметку')
    reviewed = unpack_controls(annotation['result'], 'human_verified', 'choices', 'choices') or []
    if reviewed != ['Проверено человеком']:
        raise ValueError(f'{key}: отсутствует отметка проверки человеком')
    return config['drafts'][key]


def comparable_labels(labels):
    if 'boxes' not in labels:
        return labels.get('label')
    return sorted((box['label'], tuple(round(v, 4) for v in box['xyxy'])) for box in labels['boxes'])


def load_manual_pass(path, items, kind, folder, read_labels, *, assisted=None):
    """Проверить идентичность материалов, ровно один результат и допустимые поля."""
    expected = {r['id']: r for r in items}
    if len(expected) != len(items) or not expected:
        raise ValueError('Манифест пуст или содержит повторяющиеся ID')
    raw = json.loads(path.read_bytes())
    if not isinstance(raw, list):
        raise ValueError(f'{path.name} должен быть полным экспортом Label Studio JSON')
    parsed = {}
    for task in raw:
        d = task['data']
        key = d['item_id']
        if key in parsed or key not in expected:
            raise ValueError(f'{path.name}: неизвестный или повторяющийся ID {key}')
        if assisted is None and task.get('predictions'):
            raise ValueError(f'{path.name}: в ручном проходе есть predictions для {key}')
        ref = expected[key]
        if kind == 'text':
            fingerprint = sha256(d['text'].encode('utf-8')).hexdigest()
        else:
            if d.get('image_sha256') != ref['sha256'] or d['image'] != '/data/local-files/?d=' + ref['file']:
                raise ValueError(f'{key}: ссылка или SHA-256 снимка не совпадает с заданием')
            image = (folder / ref['file']).resolve()
            if not image.is_relative_to(folder.resolve()):
                raise ValueError(f'{key}: путь снимка выходит за каталог задания')
            fingerprint = sha256(image.read_bytes()).hexdigest()
        if fingerprint != ref['sha256']:
            raise ValueError(f'{key}: SHA-256 материала не совпадает')
        annotations = task.get('annotations', [])
        if len(annotations) != 1 or annotations[0].get('was_cancelled') or annotations[0].get('ground_truth'):
            raise ValueError(f'{path.name}: требуется одна отправленная человеком запись для {key}')
        annotation, = annotations
        if assisted is None and any(annotation.get(k) is not None for k in ('parent_prediction', 'parent_prediction_id')):
            raise ValueError(f'{key}: ручной проход связан с исходной подсказкой')
        result = annotation['result']
        choices = unpack_controls(result, 'review', 'choices', 'choices') or []
        allowed = STATUSES if kind == 'roads' else STATUSES[:3]
        if len(choices) != 1 or choices[0] not in allowed:
            raise ValueError(f'{key}: требуется один допустимый статус')
        status, = choices
        reasons = unpack_controls(result, 'reason', 'textarea', 'text') or []
        if status in ('discuss', 'exclude') and not any(s.strip() for s in reasons):
            raise ValueError(f'{key}: для {status} необходимо пояснение')
        active = measured_seconds(unpack_controls(result, 'time_seconds', 'number', 'number'))
        lead = annotation.get('lead_time')
        if lead is not None and (isinstance(lead, bool) or not isinstance(lead, (int, float))
                                 or not isfinite(lead) or lead < 0):
            raise ValueError(f'{key}: некорректное lead_time')
        labels = read_labels(result, ref, status)
        parsed[key] = dict(status=status, reasons=reasons, active_seconds=active, lead_time=lead, **labels)
        if kind == 'roads':
            estimate = unpack_controls(result, 'estimated_time_seconds', 'number', 'number')
            parsed[key]['estimated_time_seconds'] = measured_seconds(estimate)
        if assisted is not None:
            if kind == 'text' and active is None:
                raise ValueError(f'{key}: нужны отметка проверки, Submit и активное время человека')
            draft = read_assisted_origin(task, assisted)
            draft_status, = unpack_controls(draft, 'review', 'choices', 'choices')
            draft_reasons = unpack_controls(draft, 'reason', 'textarea', 'text') or []
            draft_labels = read_labels(draft, ref, draft_status)
            changed = (draft_status != status or draft_reasons != reasons
                       or comparable_labels(draft_labels) != comparable_labels(labels))
            parsed[key]['corrected_after_draft'] = changed
    if missing := sorted(expected.keys() - parsed.keys()):
        raise ValueError(f'{path.name}: отсутствует {len(missing)} ID, первые {missing[:5]}')
    return parsed


def show_timing(passes, kind):
    summary, by_item = [], []
    fields = ['active_seconds', 'lead_time']
    if kind == 'roads':
        fields.append('estimated_time_seconds')
    for side, records in passes.items():
        for key, row in records.items():
            record = dict(id=key, side=side, time_seconds=row['active_seconds'], lead_time=row['lead_time'])
            if kind == 'roads':
                record['estimated_time_seconds'] = row['estimated_time_seconds']
            by_item.append(record)
        for field in fields:
            values = [r[field] for r in records.values() if r[field] is not None]
            measured = field != 'estimated_time_seconds'
            summary.append(dict(side=side, field=field, available=len(values), expected=len(records),
                                sum_s=sum(values) if values and measured else None,
                                median_s=median(values) if values and measured else None))
    display(pd.DataFrame(summary))
    return by_item


def analyze_annotation_batches(folder, kind, cohorts, labels, score):
    manifest_path = folder / 'manifest.json'
    manifest = json.loads(manifest_path.read_bytes())
    mode = manifest.get('mode', 'manual')
    if mode not in ('manual', 'assisted-review-v1'):
        raise ValueError(f'Неизвестный режим входных данных: {mode}')
    for cohort in cohorts:
        if cohort not in manifest['cohorts'] and mode == 'assisted-review-v1':
            continue
        items = manifest['cohorts'][cohort]
        export_names = ('A_' + cohort + '.json', 'B_' + cohort + '.json')
        paths = {side: folder / 'exports' / name for side, name in zip('AB', export_names)}
        print(f'{cohort}: заданий на участника {len(items)}')
        if missing := [path.name for path in paths.values() if not path.is_file()]:
            print('Ожидаются ' + ', '.join(missing))
            continue
        fingerprints = {side: sha256(path.read_bytes()).hexdigest() for side, path in paths.items()}
        if fingerprints['A'] == fingerprints['B']:
            raise ValueError(f'{cohort}: один и тот же файл передан как A и B')
        contexts = ({side: assisted_context(manifest, folder, side, cohort, items) for side in 'AB'}
                    if mode == 'assisted-review-v1' else {})
        passes = {side: load_manual_pass(path, items, kind, folder, labels, assisted=contexts.get(side))
                  for side, path in paths.items()}
        a, b = passes['A'], passes['B']
        status = show_agreement('Согласие по статусам, все задания',
                                [(a[key]['status'], b[key]['status']) for key in a],
                                STATUSES if kind == 'roads' else STATUSES[:3])
        report = score(a, b)
        if contexts:
            report['agent_wall_time'] = {side: c['agent_timing'] for side, c in contexts.items()}
            report['corrections'] = {side: sum(r['corrected_after_draft'] for r in rows.values())
                                     for side, rows in passes.items()}
            display(pd.DataFrame([{'Проход': side, 'Правки после предложения ИИ': n, 'Подтверждено': len(passes[side])}
                                  for side, n in report['corrections'].items()]))
        report.update(mode=mode, status=status, time_by_item=show_timing(passes, kind),
                      manifest_sha256=sha256(manifest_path.read_bytes()).hexdigest(),
                      export_sha256=fingerprints)
        out = folder / 'analysis'
        out.mkdir(exist_ok=True)
        (out / (cohort + '.json')).write_text(json.dumps(report, ensure_ascii=False,
                                                        indent=2, allow_nan=False) + '\n', encoding='utf-8')
        print(f"Строк с отсутствующим активным временем: {sum(t['time_seconds'] is None for t in report['time_by_item'])}.")


def read_manual_text(result, ref, status):
    values = unpack_controls(result, 'label', 'choices', 'choices') or []
    if len(values) > 1 or any(v not in ('ham', 'spam') for v in values) or (status == 'accept' and not values):
        raise ValueError(f"{ref['id']}: проверьте класс комментария")
    return {'label': values[0] if values else None}


def score_manual_text(a, b):
    all_pairs = [(a[k]['label'], b[k]['label']) for k in a
                 if all(t[k]['label'] and t[k]['status'] != 'exclude' for t in (a, b))]
    accepted = [(a[k]['label'], b[k]['label']) for k in a
                if all(t[k]['status'] == 'accept' for t in (a, b))]
    print(f'Охват классов: {len(accepted)}/{len(a)} приняты обоими, {len(all_pairs)}/{len(a)} с двумя классами.')
    by_label = show_agreement('Классы, приняты обоими (критерий пилота)', accepted, ('ham', 'spam'))
    provisional = show_agreement('Классы, включая предварительные метки', all_pairs, ('ham', 'spam'))
    queue = [dict(id=k, A=a[k], B=b[k]) for k in a
             if a[k]['status'] != 'accept' or b[k]['status'] != 'accept' or a[k]['label'] != b[k]['label']]
    print(f'Для ручного согласования: {len(queue)} из {len(a)}.')
    return dict(class_both_accept=by_label, class_with_provisional=provisional, disagreements=queue)


def read_manual_road(result, ref, status):
    boxes = []
    w, h = ref['width'], ref['height']
    for r in result:
        if r['type'] != 'rectanglelabels':
            continue
        v = r['value']
        if (r['from_name'] != 'damage' or r['to_name'] != 'image'
                or (r['original_width'], r['original_height']) != (w, h)
                or v.get('rotation', 0) != 0 or r.get('image_rotation', 0) != 0):
            raise ValueError(f"{ref['id']}: неверный тип рамки, размер или вращение")
        label, = v['rectanglelabels']
        x, y, width, height = (v[k] for k in ('x', 'y', 'width', 'height'))
        if (label not in CLASSES or not all(isfinite(q) for q in (x, y, width, height))
                or not (0 <= x < x+width <= 100+1e-8 and 0 <= y < y+height <= 100+1e-8)):
            raise ValueError(f"{ref['id']}: класс или координаты рамки вне допустимой области")
        # Допуск 1e-8 процентного пункта только для ошибки сложения чисел с плавающей точкой.
        xyxy = [x*w/100, y*h/100, min(100, x+width)*w/100, min(100, y+height)*h/100]
        boxes.append(dict(index=len(boxes)+1, label=label, xyxy=[round(q, 8) for q in xyxy]))
    if (status == 'accept' and not boxes) or (status in ('no_damage', 'exclude') and boxes):
        raise ValueError(f"{ref['id']}: статус не согласуется с количеством рамок")
    return {'boxes': boxes}


def score_manual_roads(a, b):
    links, queue = [], []
    for key in a:
        left, right = a[key]['boxes'], b[key]['boxes']
        matched = list(pairs(left, right, threshold=0.5))
        links.extend((key, u, v, overlap) for u, v, overlap in matched)
        used_a = {u['index'] for u, _, _ in matched}
        used_b = {v['index'] for _, v, _ in matched}
        only_a = [x for x in left if x['index'] not in used_a]
        only_b = [x for x in right if x['index'] not in used_b]
        # IoU — критерий отбора пар для метрик. Для согласования нужен ответ человека.
        proposed = [dict(A=u, B=v, iou=s) for u, v, s in matched]
        unresolved = (a[key]['status'] != b[key]['status'] or a[key]['status'] in ('discuss', 'exclude')
                      or only_a or only_b or any(u['label'] != v['label'] or u['xyxy'] != v['xyxy']
                                                for u, v, _ in matched))
        if unresolved:
            queue.append(dict(id=key, A=a[key], B=b[key], pairs=proposed,
                              unmatched_A=only_a, unmatched_B=only_b))
    agreements = show_agreement('Классы рамок, сопоставленных по IoU ≥ 0,50',
                                [(u['label'], v['label']) for _, u, v, _ in links], CLASSES)
    display(pd.DataFrame(agreements['counts_by_category']).round(4))
    n = len(links)
    totals = [sum(len(t['boxes']) for t in side.values()) for side in (a, b)]
    overlap = [s for _, _, _, s in links]
    covered_frames = len({key for key, *_ in links})
    coverage = dict(frames_total=len(a), frames_with_match=covered_frames, pairs=n,
                    unmatched_A=totals[0]-n, unmatched_B=totals[1]-n,
                    coverage_A=n/totals[0] if totals[0] else None,
                    coverage_B=n/totals[1] if totals[1] else None,
                    mean_iou=mean(overlap) if n else None, median_iou=median(overlap) if n else None)
    print(f'Снимки с парой: {covered_frames}/{len(a)}. Рамки с парой: A {n}/{totals[0]}, B {n}/{totals[1]}.')
    if n:
        print(f"Средняя IoU = {sum(overlap):.6f}/{n} = {coverage['mean_iou']:.6f}")
    print(f'Для ручного согласования: {len(queue)} из {len(a)}.')
    display(pd.DataFrame([coverage]))
    return dict(class_on_pairs=agreements, coverage=coverage, disagreements=queue,
                matched_boxes=[dict(id=k, A=u['index'], B=v['index'], iou=s) for k, u, v, s in links])



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, help="Распакованный комплект с manifest.json и exports/")
    parser.add_argument("--domain", choices=("text", "roads", "all"), default="all")
    args = parser.parse_args()
    if args.domain in ("text", "all"):
        analyze_annotation_batches(args.inputs, "text", ("text_real", "text_pilot"),
                                   read_manual_text, score_manual_text)
    if args.domain in ("roads", "all"):
        analyze_annotation_batches(args.inputs, "roads", ("road_real", "road_pilot", "road_reserve"),
                                   read_manual_road, score_manual_roads)


if __name__ == "__main__":
    main()
