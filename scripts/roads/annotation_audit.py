"""Восстановление предварительной разметки EcuPDD из журнала аудита."""
import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

if __package__:
    from ..compare_boxes import pairs
else:
    from sys import path as module_path

    module_path.insert(0, str(Path(__file__).resolve().parents[1]))
    from compare_boxes import pairs


CLASSES = ('D00', 'D10', 'D20', 'D40')


def read_json(path):
    return json.loads(path.read_bytes())


def reconstruct_review(annotation_dir, dataset_path=None, original_archive=None, output=None):
    passes = read_json(annotation_dir / 'passes.json')
    measures = read_json(annotation_dir / 'metrics.json')

    def indexed(rows):
        result = {r['id']: r for r in rows}
        assert len(result) == len(rows)
        return result

    def validate_boxes(row):
        for box in row['boxes']:
            x, y, u, v = box['xyxy']
            assert box['label'] in CLASSES and np.isfinite(box['xyxy']).all()
            assert 0 <= x < u <= row['width'] and 0 <= y < v <= row['height'], row['id']

    first, second = indexed(passes['A']), indexed(passes['B'])
    previous = indexed(read_json(annotation_dir / 'history/december_label_studio/road_reviewed.json'))
    assert len(first) == 73 and first.keys() == second.keys() == previous.keys()
    assert len({r['sha256'] for r in first.values()}) == 73
    for key,a in first.items():
        b,p = second[key],previous[key]
        assert all(a[k] == b[k] == p[k] for k in ('sha256','width','height'))
        for row in (a,b,p):
            validate_boxes(row)
        assert a['confirmed_in_export'] and b['confirmed_in_export']
    if dataset_path is not None:
        with ZipFile(dataset_path) as data:
            source = indexed([json.loads(r) for r in data.read('data/road_real.jsonl').splitlines()])
            ecuador = [json.loads(r) for r in data.read('data/road_test.jsonl').splitlines()]
            assert source.keys() == first.keys()
            for key,row in source.items():
                raw = data.read(row['image'])
                assert hashlib.sha256(raw).hexdigest() == first[key]['sha256']
                with Image.open(io.BytesIO(raw)) as im:
                    assert im.size == (first[key]['width'],first[key]['height'])
            assert {r['group'] for r in source.values()}.isdisjoint(r['group'] for r in ecuador)
            assert {r['sha256'] for r in source.values()}.isdisjoint(r['sha256'] for r in ecuador)

    log = read_json(annotation_dir / 'visual_decisions.json')
    audit = read_json(annotation_dir / 'independent_audit.json')
    expert_log = (annotation_dir/'independent_expert_decisions.jsonl').read_bytes()
    assert hashlib.sha256(expert_log).hexdigest() == audit['source_audit_sha256']
    expert_ids = {json.loads(line)['id'] for line in expert_log.decode('utf-8-sig').splitlines() if line.strip()}
    proposed_before = indexed(read_json(annotation_dir/'history/december_expert/road_reviewed.json'))
    source_boxes = indexed(read_json(annotation_dir/'ecupdd_source_boxes.json')['items'])
    assert first.keys() == second.keys() == previous.keys() == proposed_before.keys() == log.keys() == source_boxes.keys() == expert_ids
    if original_archive is not None:
        with ZipFile(original_archive) as ecupdd:
            for src in source_boxes.values():
                photo = ecupdd.read(src['source_member'])
                assert hashlib.sha256(photo).hexdigest() == src['original_sha256']
                assert hashlib.sha256(ecupdd.read(src['source_label_member'])).hexdigest() == src['source_label_sha256']
                with Image.open(io.BytesIO(photo)) as im:
                    assert list(im.size) == src['original_size']

    result = []
    for key,row in proposed_before.items():
        old = previous[key]
        src = source_boxes[key]
        w,h = src['original_size']
        sx,sy = row['width']/w,row['height']/h
        choices = log[key]
        assert row['sha256'] == old['sha256'] == src['dataset_sha256']
        assert [e['i'] for e in choices['old_audit']] == list(range(1,len(old['boxes'])+1))
        assert [e['i'] for e in choices['previous_audit']] == list(range(1,len(row['boxes'])+1))
        versions = {'C':old['boxes'],'P':row['boxes'],'A':first[key]['boxes'],'B':second[key]['boxes']}
        boxes = []
        for action in choices['actions']:
            role = action['method']
            if role in versions:
                chosen = versions[role][action['index']-1]
                box = {k:chosen[k] for k in ('label','xyxy')}
            else:
                assert role in ('S','manual')
                chosen = src['boxes'][action['index']-1] if role=='S' else action
                coords = [round(x*(sx if i%2==0 else sy),6) for i,x in enumerate(chosen['xyxy'])]
                box = dict(label=chosen['label'],xyxy=coords)
            assert action['reason'] and action['result_index']==len(boxes)+1 and action['result']==box and box not in boxes
            boxes.append(box)
        item = dict(row,boxes=boxes)
        validate_boxes(item)
        result.append(item)

    serialization = json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False) + '\n'
    digest = hashlib.sha256(serialization.encode('utf8')).hexdigest()
    assert digest == measures['adjudication']['review_sha256']
    assert serialization.encode('utf8') == (annotation_dir/'road_reviewed.json').read_bytes()
    if output is not None:
        output.mkdir(parents=True,exist_ok=True)
        (output/'road_reviewed.json').write_text(serialization,encoding='utf8',newline='\n')

    reviews = [e for row in log.values() for e in row['old_audit']]
    totals = Counter(e['decision'] for e in reviews)
    assert dict(totals)==audit['old_box_decisions'] and sum(totals.values())==402
    old_matches = {k:sum(len(list(pairs([b for b in previous[r]['boxes'] if b['label']==k],
                                       [b for b in proposed_before[r]['boxes'] if b['label']==k])))
                         for r in previous) for k in CLASSES}
    assert old_matches==audit['old_same_class_iou_pairs_by_class']
    unresolved = [key for key,d in log.items() if d['uncertain']]
    changed = [r['id'] for r in result if r['boxes']!=proposed_before[r['id']]['boxes']]
    assert unresolved==measures['adjudication']['uncertain_ids'] and changed==measures['adjudication']['changed_ids']

    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--original", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    annotation = Path(__file__).resolve().parents[2] / "results/roads/annotation"
    rows = reconstruct_review(annotation, args.dataset, args.original, args.out)
    print(f"Проверено {len(rows)} кадров и {sum(len(row['boxes']) for row in rows)} рамок.")


if __name__ == "__main__":
    main()
