"""Build answer-free Label Studio assignments from local source packets."""

import argparse
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
from zipfile import ZIP_DEFLATED, ZipFile
import json


HERE = Path(__file__).resolve().parent
COUNTS = {'text_real': 100, 'road_real': 73, 'text_pilot': 60, 'road_pilot': 60, 'road_reserve': 8}


def load(archive, member):
    return json.loads(archive.read(member))


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def rows(archive, member):
    return [json.loads(line) for line in archive.read(member).splitlines() if line.strip()]


def add_text(text, id_, src_hash, output):
    digest = sha256(text.encode('utf-8')).hexdigest()
    if digest != src_hash:
        raise ValueError(f'Text differs from the training or pilot source: {id_}')
    output.append(({'data': {'item_id': id_, 'text': text}}, dict(id=id_, sha256=digest)))


def add_road(content, id_, expected_hash, w, h, out, cohort, output):
    digest = sha256(content).hexdigest()
    if digest != expected_hash:
        raise ValueError(f'JPEG differs from the manifest: {id_}')
    file = f'images/{cohort}/{id_}.jpg'
    target = out / file
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content)
    output.append(({'data': {'item_id': id_, 'image': '/data/local-files/?d=' + file,
                             'image_sha256': digest}},
                   dict(id=id_, sha256=digest, width=w, height=h, file=file)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('dataset', 'pilot', 'blind-december', 'reserve', 'output', 'zip'):
        parser.add_argument('--' + arg, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit('Choose an empty output folder so that private exports cannot enter the package.')
    if args.zip.resolve().is_relative_to(args.output.resolve()):
        raise SystemExit('Keep the ZIP outside the package directory.')
    args.output.mkdir(parents=True, exist_ok=True)
    cohorts = {name: [] for name in COUNTS}
    with (ZipFile(args.dataset) as data, ZipFile(args.pilot) as pilot,
          ZipFile(args.blind_december) as december):
        version = load(december, 'youtube/youtube_01.json')
        if any(set(r) != {'data'} for r in version):
            raise ValueError('December text assignments must contain data only.')
        blind = {r['data']['item_id']: r['data']['text'] for r in version}
        if len(blind) != len(version):
            raise ValueError('December text assignments contain duplicate IDs.')
        different = []
        for r in rows(data, 'data/text_real.jsonl'):
            text = blind[r['id']]
            source_hash = r['material_sha256']
            if sha256(r['text'].encode('utf-8')).hexdigest() != source_hash:
                raise ValueError(f"Training text hash differs: {r['id']}")
            # Use the established blinded copy with a masked phone number for both participants.
            if text == r['text']:
                add_text(text, r['id'], source_hash, cohorts['text_real'])
            else:
                different.append(r['id'])
                assignment_hash = sha256(text.encode('utf-8')).hexdigest()
                if r['id'] != 'REAL-T0093' or assignment_hash != 'f451e27bb4f325f6e9896483627bfccaadf0f7554abe3e5a94967066dfdf8490':
                    raise ValueError(f"Unexpected difference in blinded copy: {r['id']}")
                add_text(text, r['id'], assignment_hash, cohorts['text_real'])
                cohorts['text_real'][-1][1]['training_sha256'] = source_hash
        if different != ['REAL-T0093']:
            raise ValueError('The blinded copy must mask the known phone number on REAL-T0093.')
        for r in rows(data, 'data/road_real.jsonl'):
            add_road(data.read(r['image']), r['id'], r['sha256'], r['width'], r['height'],
                     args.output, 'road_real', cohorts['road_real'])
        text_manifest = {r['item_id']: r for r in load(pilot, 'text_manifest.json')}
        pilot_tasks = [r['data'] for r in load(pilot, 'text_tasks.json')]
        if {r['item_id'] for r in pilot_tasks} != set(text_manifest):
            raise ValueError('Pilot text manifest and assignments differ.')
        for r in pilot_tasks:
            add_text(r['text'], r['item_id'], text_manifest[r['item_id']]['content_sha256'], cohorts['text_pilot'])
        for r in load(pilot, 'road_manifest.json'):
            add_road(pilot.read(r['file_path']), r['item_id'], r['content_sha256'], r['width'], r['height'],
                     args.output, 'road_pilot', cohorts['road_pilot'])
    reserve = json.loads((args.reserve / 'source.json').read_bytes())
    for i, r in enumerate(reserve, 1):
        add_road((args.reserve / r['image']).read_bytes(), f'RES-R{i:04d}', r['sha256'], r['width'], r['height'],
                 args.output, 'road_reserve', cohorts['road_reserve'])
    manifest = {'cohorts': {}}
    for cohort, records in cohorts.items():
        tasks, entries = zip(*sorted(records, key=lambda pair: pair[1]['id']))
        if len(entries) != COUNTS[cohort] or len({r['id'] for r in entries}) != len(entries):
            raise ValueError(f'Non-unique IDs or unexpected count in {cohort}')
        write(args.output / 'tasks' / (cohort + '.json'), tasks)
        manifest['cohorts'][cohort] = entries
        print(f'{cohort}: {len(entries)} blank tasks')
    write(args.output / 'manifest.json', manifest)
    for name in ('text.xml', 'roads.xml', 'open-label-studio.ps1', 'codebook.md', 'participants.md', 'credits.md'):
        copyfile(HERE / name, args.output / name)
    args.zip.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.zip, 'x', compression=ZIP_DEFLATED) as archive:
        for path in sorted(args.output.rglob('*')):
            if path.is_file():
                archive.write(path, path.relative_to(args.output).as_posix())


if __name__ == '__main__':
    main()
