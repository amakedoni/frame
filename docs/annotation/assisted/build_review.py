"""Convert two independent agent drafts into isolated Label Studio review packages."""

import argparse
from datetime import datetime
from hashlib import sha256
from math import isfinite
from pathlib import Path
from shutil import copyfile
from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile
import json


HERE = Path(__file__).resolve().parent
PROTOCOL = 'assisted-review-v1'
COHORTS = {'text_real': ('text', 100), 'road_real': ('roads', 73)}
CLASSES = ('D00', 'D10', 'D20', 'D40')
STATUSES = ('accept', 'discuss', 'exclude', 'no_damage')


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


def digest(value):
    return sha256(canonical(value)).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8', newline='\n')


def require_new(folder):
    if folder.exists() and any(folder.iterdir()):
        raise ValueError(f'Use an empty output directory: {folder}')
    folder.mkdir(parents=True, exist_ok=True)


def records(values, key, expected):
    if not isinstance(values, list):
        raise ValueError('Expected JSON array')
    indexed = {r[key]: r for r in values}
    if len(indexed) != len(values) or indexed.keys() != expected:
        raise ValueError(f'Unexpected, duplicate or missing IDs: {sorted(indexed.keys() ^ expected)[:10]}')
    return indexed


def choice(name, target, value):
    return dict(id=name, from_name=name, to_name=target, type='choices', value=dict(choices=[value]))


def numeric(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value)


def convert_draft(row, kind, ref):
    target = 'text' if kind == 'text' else 'image'
    allowed = STATUSES[:3] if kind == 'text' else STATUSES
    key = ref['id']
    status, reason = row['status'], row['reason']
    if status not in allowed or not isinstance(reason, str) or (status in ('discuss','exclude') and not reason.strip()):
        raise ValueError(f'{key}: invalid status or reason')
    regions = []
    if kind == 'text':
        label = row['label']
        if label not in ('ham', 'spam', None) or (status == 'accept' and label is None):
            raise ValueError(f'{key}: invalid text class')
        if label is not None:
            regions.append(choice('label', target, label))
    else:
        boxes = row['boxes']
        if (not isinstance(boxes, list) or (status == 'accept' and not boxes)
                or (status in ('no_damage', 'exclude') and boxes)):
            raise ValueError(f'{key}: box count contradicts status')
        for i, box in enumerate(boxes, 1):
            label, coords = box['label'], box['xyxy']
            if label not in CLASSES or len(coords) != 4 or not all(numeric(v) for v in coords):
                raise ValueError(f'{key} box {i}: invalid class or coordinates')
            x1, y1, x2, y2 = coords
            if not (0 <= x1 < x2 <= 100 and 0 <= y1 < y2 <= 100):
                raise ValueError(f'{key} box {i}: coordinate outside the original image')
            regions.append(dict(id=f'box_{i}', from_name='damage', to_name='image', type='rectanglelabels',
                                original_width=ref['width'], original_height=ref['height'], image_rotation=0,
                                value=dict(x=x1, y=y1, width=x2-x1, height=y2-y1, rotation=0,
                                           rectanglelabels=[label])))
    regions.append(choice('review', target, status))
    if reason.strip():
        regions.append(dict(id='reason', from_name='reason', to_name=target, type='textarea', value=dict(text=[reason])))
    return regions


def check_source(task, ref, role_dir, source):
    data = task['data']
    expected = {'item_id', 'text'} if 'text' in data else {'item_id', 'image', 'image_sha256'}
    if set(task) != {'data'} or set(data) != expected or data['item_id'] != ref['id']:
        raise ValueError(f"{ref['id']}: blind input contains unexpected fields")
    if 'text' in data:
        content = data['text'].encode('utf-8')
    else:
        file = (source / ref['file']).resolve()
        if not file.is_relative_to(source.resolve()) or data['image'] != '/data/local-files/?d=' + ref['file']:
            raise ValueError(f"{ref['id']}: invalid local image path")
        content = file.read_bytes()
        if data['image_sha256'] != ref['sha256']:
            raise ValueError(f"{ref['id']}: invalid local image SHA-256")
        output = role_dir / ref['file']
        output.parent.mkdir(exist_ok=True, parents=True)
        output.write_bytes(content)
    if sha256(content).hexdigest() != ref['sha256']:
        raise ValueError(f"{ref['id']}: source material SHA-256 mismatch")
    return data


def label_config(kind):
    path = HERE.parent / ('text.xml' if kind == 'text' else 'roads.xml')
    view = ET.parse(path).getroot()
    container = view.find(".//Number[@name='time_seconds']/..")
    header = container.find("Header[@value='Активное время в секундах по секундомеру']")
    header.set('value', 'Проверьте предложение ИИ. Секунды активной проверки по секундомеру.')
    target = 'text' if kind == 'text' else 'image'
    container.find("TextArea[@name='reason']").set('editable', 'true')
    verified = ET.SubElement(container, 'Choices', name='human_verified', toName=target, choice='single', required='true')
    ET.SubElement(verified, 'Choice', value='Проверено человеком')
    ET.indent(view)
    return ET.tostring(view, encoding='unicode') + '\n'


def validate_run_time(path):
    raw = load(path)
    # Keep observed wall clock separate from human per-task measurements.
    begin = datetime.fromisoformat(raw.get('started_at_utc', raw.get('started_utc')).replace('Z', '+00:00'))
    finish = datetime.fromisoformat(raw.get('finished_at_utc', raw.get('ended_utc')).replace('Z', '+00:00'))
    seconds = (finish-begin).total_seconds()
    if begin.utcoffset() is None or finish.utcoffset() is None or not isfinite(seconds) or seconds <= 0:
        raise ValueError(f'{path}: invalid observed time range')
    return dict(started_at_utc=begin.isoformat(), finished_at_utc=finish.isoformat(),
                elapsed_seconds=seconds, measurement=raw.get('measurement', 'wall_clock_agent_pass'))


def package_role(role, draft, source, codebook, out, cohorts, timing):
    out.mkdir()
    existing = {cohort: records(load(draft / f'{kind}.json'), 'id', {r['id'] for r in cohorts[cohort]})
                for cohort, (kind, _) in COHORTS.items()}
    draft_sha = digest(existing)
    model_version = f'Frame-agent-{role}-{draft_sha[:12]}'
    all_digests = {}
    for cohort, (kind, n) in COHORTS.items():
        refs = cohorts[cohort]
        assert len(refs) == n
        raw_tasks = load(source / 'tasks' / (cohort+'.json'))
        by_id = {t['data']['item_id']: t for t in raw_tasks}
        if len(by_id) != len(raw_tasks) or by_id.keys() != {r['id'] for r in refs}:
            raise ValueError(f'{cohort}: invalid assignment IDs')
        tasks = []
        digests = {}
        for ref in refs:
            key = ref['id']
            data = check_source(by_id[key], ref, out, source)
            proposed = convert_draft(existing[cohort][key], kind, ref)
            digests[key] = digest(proposed)
            tagged = dict(data, frame_review_role=role, frame_ai_model=model_version, frame_prediction_sha256=digests[key])
            tasks.append(dict(data=tagged, predictions=[dict(model_version=model_version, result=proposed)]))
        write(out / 'tasks' / (cohort+'.json'), tasks)
        (out / (kind+'.xml')).write_text(label_config(kind), encoding='utf-8', newline='\n')
        all_digests[cohort] = digests
        print(f'{role} {cohort}: {len(tasks)} tasks with one prediction each')
    profile = dict(role=role, model_version=model_version, draft_sha256=draft_sha, timing=timing, prediction_sha256=all_digests)
    write(out / 'manifest.json', dict(mode=PROTOCOL, cohorts=cohorts, profile=profile))
    for name in ('start_review.py', 'START.cmd', 'review.md'):
        copyfile(HERE / name, out / name)
    copyfile(codebook, out / 'codebook.md')
    copyfile(HERE.parent / 'credits.md', out / 'credits.md')
    return profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('source', 'codebook', 'agent-a', 'agent-b', 'timing-a', 'timing-b', 'output'):
        parser.add_argument('--' + field, required=True, type=Path)
    args = parser.parse_args()
    require_new(args.output)
    native = load(args.source / 'manifest.json')['cohorts']
    cohorts = {key: native[key] for key in COHORTS}
    profiles = {}
    for role, source, wall in (('A', args.agent_a, args.timing_a), ('B', args.agent_b, args.timing_b)):
        directory = args.output / ('Frame_Review_' + role)
        profiles[role] = package_role(role, source, args.source, args.codebook,
                                      directory, cohorts, validate_run_time(wall))
        with ZipFile(directory.with_suffix('.zip'), 'x', compression=ZIP_DEFLATED) as archive:
            for file in sorted(directory.rglob('*')):
                if file.is_file():
                    archive.write(file, file.relative_to(directory).as_posix())
    central = args.output / 'analysis_input'
    central.mkdir()
    write(central / 'manifest.json', dict(mode=PROTOCOL, cohorts=cohorts, profiles=profiles))
    for ref in cohorts['road_real']:
        target = central / ref['file']
        target.parent.mkdir(exist_ok=True, parents=True)
        copyfile(args.source / ref['file'], target)
    for role in ('A', 'B'):
        for cohort in COHORTS:
            own = args.output / ('Frame_Review_' + role) / 'tasks' / (cohort + '.json')
            drafts = {r['data']['item_id']: r['predictions'][0]['result'] for r in load(own)}
            write(central / 'drafts' / f'{role}_{cohort}.json', drafts)
    (central / 'exports').mkdir()


if __name__ == '__main__':
    main()
