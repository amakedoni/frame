"""Deterministic split of US proxy groups. No predictions or prior scores enter the partition."""
from collections import Counter
import csv
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from sampling import volume_sample
from road_features import LABELS

SEED = 42
ARMS = ['base', 'real', 'volume_control', 'synthetic', 'combined', 'full']


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf8')


def count(rows):
    boxes = Counter(b['label'] for r in rows for b in r['boxes'])
    return dict(images=len(rows), groups=len({r['group'] for r in rows}), boxes=sum(boxes.values()),
                classes=dict(sorted(boxes.items())), images_per_class={
                    c:sum(any(b['label']==c for b in r['boxes']) for r in rows) for c in LABELS})


def choose_groups(us):
    rng = np.random.default_rng(SEED)
    sizes = Counter(r['group'] for r in us)
    assert sum(sizes.values()) == 4803 and len(sizes) == 71
    # First exact subset in seeded order. Do not rank candidate tests by metrics or labels.
    possible = {0: []}
    for group in rng.permutation(sorted(sizes)).tolist():
        for k, selected in list(possible.items()):
            n = k + sizes[group]
            if n <= 950:
                possible.setdefault(n, selected + [group])
        if 950 in possible:
            break
    test = set(possible[950])
    remaining = sorted(set(sizes) - test)
    loads = [0]*5
    fold = {}
    for g in sorted(rng.permutation(remaining).tolist(), key=lambda k:-sizes[k]):
        f = loads.index(min(loads))
        loads[f] += sizes[g]
        fold[g] = f
    return test, fold, rng


def assign(records, dest, archives):
    dest.mkdir(exist_ok=True, parents=True)
    by_id = {r['id']:r for r in records}
    assert len(records)==len(by_id)
    us = [r for r in records if r['partition'] in ('road_base','road_full')]
    test, fold, rng = choose_groups(us)
    for r in records:
        r['source_partition'] = r['partition']
        if r['partition'] in ('road_base','road_full','road_synthetic'):
            group = r['group']
            r['fold'] = fold.get(group)
            if group in test:
                r['partition'] = 'excluded' if r['partition']=='road_synthetic' else 'road_us_test'
        elif r['partition'] == 'road_test':
            r['partition'] = 'road_ec_test'
    # Keep every allowed base image. Refill each fold up to 600 from the remaining US images.
    for f in range(5):
        original = [r for r in us if r['fold']==f and r['partition']=='road_base']
        pool = sorted((r for r in us if r['fold']==f and r['partition']=='road_full'),key=lambda r:r['id'])
        missing = 600-len(original)
        assert 0 <= missing <= len(pool)
        for i in rng.permutation(len(pool))[:missing]:
            pool[i]['partition'] = 'road_base'
    def part(key):
        return [r for r in records if r['partition']==key]
    base, extra, H, S, U, E, excluded = [part(k) for k in (
        'road_base','road_full','road_real','road_synthetic','road_us_test','road_ec_test','excluded')]
    assert [len(g) for g in [base,extra,H,S,U,E,excluded]] == [3000,853,73,3821,950,120,984]
    for r in S+excluded:
        par = by_id[r['parent']]
        assert par['group']==r['group'] and par['fold']==r['fold']
        assert par['partition']==('road_us_test' if r['partition']=='excluded' else 'road_base')
    assert set(r['group'] for r in H).isdisjoint(r['group'] for r in E)
    assert {r['group'] for r in U}.isdisjoint(r['group'] for r in base+extra+S)
    assert {b['label'] for r in U for b in r['boxes']}==set(LABELS)
    assert len(S)>=len(base)
    assert sum(r['method']=='global_augmentation' for r in S) <= .25*len(S)
    summary = dict(seed=SEED, test_groups=sorted(test), us_development=count(base+extra),
                   us_test=count(U), ecuador_test=count(E), base=count(base), real_addition=count(H),
                   synthetic=count(S), methods=dict(Counter(r['method'] for r in S)),
                   removed_derivatives=len(excluded), archive_sha256=archives, folds={})
    with (dest/'assignment.csv').open('w', encoding='utf-8-sig', newline='') as fp:
        fields = ['id','source_partition','partition','group','fold','parent','image']
        out = csv.DictWriter(fp, fieldnames=fields, extrasaction='ignore')
        out.writeheader()
        out.writerows(records)
    for f in [0,1,2,3,4,None]:
        name = 'test' if f is None else str(f)
        R = [r for r in base if r['fold']!=f]
        F = R + [r for r in extra if r['fold']!=f]
        V = U if f is None else [r for r in base if r['fold']==f]
        synth = [r for r in S if r['fold']!=f]
        assert {b['label'] for r in V for b in r['boxes']}==set(LABELS)
        parents = {x['id'] for x in R}
        assert all(r['parent'] in parents for r in synth)
        ctl = volume_sample(SimpleNamespace(rows=synth),[('base', i) for i in range(len(synth))],
                            SimpleNamespace(rows=H),[('added', i) for i in range(len(H))],SEED+(9 if f is None else f))
        eq = [synth[int(i)] for _, i in ctl]
        assert len({r['id'] for r in eq})==len(H)
        arms = dict(base=R,real=R+H,volume_control=R+eq,synthetic=R+synth,combined=R+H+synth,full=F)
        summary['folds'][name] = dict(validation=count(V), train={a:len(t) for a,t in arms.items()},
            control_aug=sum(r['method']=='global_augmentation' for r in eq),
            synthetic_aug=sum(r['method']=='global_augmentation' for r in synth))
        for arm, training in arms.items():
            assert {r['group'] for r in training}.isdisjoint(r['group'] for r in U+E+V)
            assert all(r['partition'] not in ('road_us_test','road_ec_test','excluded') for r in training)
            write_json(dest/f'{arm}_{name}.json', dict(configuration={'archive_sha256':archives},
                       training_ids=[r['id'] for r in training], validation_ids=[r['id'] for r in V],
                       external_ids=[r['id'] for r in E] if f is None else []))
    write_json(dest/'design.json', summary)
    for k in ['us_test','ecuador_test','us_development','synthetic','methods']:
        print(k,summary[k],flush=True)
