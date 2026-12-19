"""Build the joint review queue from complete, checked human Label Studio exports."""

import argparse
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
import json


HERE = Path(__file__).resolve().parent
OLD_FINAL = HERE.parents[2] / 'results/roads/annotation/road_reviewed.json'
REVIEW_TEMPLATE = HERE.parent / 'review_template.html'


def load(path):
    return json.loads(path.read_bytes())


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def protected_json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False).replace('<', '\\u003c')


def analysis(path, cohort, n):
    values = load(path / 'analysis' / (cohort + '.json'))
    expected = {side:fingerprint(path / 'exports' / f'{side}_{cohort}.json') for side in ('A','B')}
    if (values.get('mode') != 'assisted-review-v1' or values['manifest_sha256'] != fingerprint(path / 'manifest.json')
            or values['export_sha256'] != expected or values['status']['n'] != n
            or len(values['time_by_item']) != 2*n or any(r['time_seconds'] is None for r in values['time_by_item'])):
        raise ValueError(f'{cohort}: сначала выполните проверку двух полных экспортов в EDA')
    return values


def explanation(item):
    steps = []
    for role in ('A', 'B'):
        reviewed = item[role]
        explanation = ' '.join(reviewed['reasons'])
        steps.append(f"{role} — {reviewed['status']}" + (f'. {explanation}' if explanation else '.'))
    return ' '.join(steps)


def road_cases(inputs, out, road, manifest):
    existing = {r['id']: r for r in load(OLD_FINAL)}
    refs = {r['id']: r for r in manifest['cohorts']['road_real']}
    cases = []
    for disputed in road['disagreements']:
        key = disputed['id']
        ref = refs[key]
        original = (inputs / ref['file']).resolve()
        if (not original.is_relative_to(inputs.resolve()) or fingerprint(original) != ref['sha256']
                or existing[key]['sha256'] != ref['sha256']):
            raise ValueError(f'{key}: исходный снимок отличается от согласованной версии')
        rel = f'images/{key}.jpg'
        photo = out / rel
        photo.parent.mkdir(exist_ok=True, parents=True)
        copyfile(original, photo)
        matched = [dict(a=m['A']['index'], b=m['B']['index'], a_class=m['A']['label'],
                        b_class=m['B']['label'], iou=m['iou']) for m in disputed['pairs']]
        labels = ', '.join(f"A{p['a']} {p['a_class']} и B{p['b']} {p['b_class']} (IoU {p['iou']:.2f})"
                           for p in matched) or 'пар нет'
        unmatched = []
        for side in ('A','B'):
            unpaired = ', '.join(f"{side}{b['index']} {b['label']}" for b in disputed[f'unmatched_{side}']) or 'нет'
            unmatched.append(f'Без пары {side}: {unpaired}.')
        cases.append(dict(id=key, image=rel, sha256=ref['sha256'], width=ref['width'], height=ref['height'],
                          A=disputed['A']['boxes'], B=disputed['B']['boxes'], C=existing[key]['boxes'],
                          pairs=matched, note=explanation(disputed), summary=f"{labels}. {' '.join(unmatched)}"))
    if not cases:
        (out/'roads.html').write_text('<meta charset="utf-8"><p>По дорожным снимкам нет спорных случаев.</p>', encoding='utf-8')
        return
    packet = dict(cases=cases, baseline=dict(exports=road['export_sha256'], manifest=road['manifest_sha256'],
                                            consensus=fingerprint(OLD_FINAL)))
    markup = REVIEW_TEMPLATE.read_text(encoding='utf-8').replace('__FRAME_REVIEW_DATA__', protected_json(packet))
    markup = markup.replace('Здесь показаны рамки декабрьской сверки и текущая версия из курсовой.',
                            'Здесь показаны два подтверждённых прохода и прежняя согласованная версия из курсовой.')
    markup = markup.replace('`frame-review:${packet.baseline.consensus}`',
                            '`frame-joint:${packet.baseline.exports.A}:${packet.baseline.exports.B}`')
    (out/'roads.html').write_text(markup, encoding='utf-8')


def text_cases(inputs, out, text):
    data = {r['data']['item_id']: r['data']['text'] for r in load(inputs/'exports/A_text_real.json')}
    deck = dict(exports=text['export_sha256'], manifest=text['manifest_sha256'],
                cases=[dict(id=r['id'], text=data[r['id']], A=r['A'], B=r['B']) for r in text['disagreements']])
    (out/'text.json').write_text(protected_json(deck) + '\n', encoding='utf-8')
    html = '''<!doctype html><html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Согласование комментариев</title>
<style>body{font:17px/1.5 system-ui,sans-serif;max-width:950px;margin:auto;padding:16px;color:#17262e}article{padding:10px 0;border-bottom:1px solid #b9c9d2}blockquote{margin:8px 0;white-space:pre-wrap;overflow-wrap:anywhere}select,textarea,button{font:inherit;margin:5px}textarea{width:85%;display:block}</style></head>
<body><h1>Согласование комментариев</h1><p id="status"></p><button id="download">Скачать журнал решений</button><main></main>
<script type="application/json" id="packet">__JOINT_TEXT__</script>
<script>
const packet=JSON.parse(document.getElementById('packet').textContent);
const storage='frame-joint-text:'+packet.exports.A+packet.exports.B;
let state={}; try{state=JSON.parse(localStorage.getItem(storage)||'{}')}catch{}
const show=(tag,message='')=>{let e=document.createElement(tag);e.textContent=message;return e};
const status=document.getElementById('status');
status.textContent=`Спорных комментариев: ${packet.cases.length}.`;
for(const row of packet.cases){
  const view=show('article'); view.append(show('h2',row.id),show('blockquote',row.text));
  for(const side of ['A','B']){
    const r=row[side]; view.append(show('p',`${side} · ${r.label||'класс не выбран'} · ${r.status}. ${r.reasons.join(' ')}`));
  }
  const select=show('select'); select.setAttribute('aria-label','Итоговый класс '+row.id);
  for(const [value,name] of [['pending','Оставить открытым'],['ham','ham'],['spam','spam'],['exclude','Исключить']]){
    select.add(new Option(name,value));
  }
  const reason=show('textarea');reason.rows=2;reason.placeholder='Обоснование решения';reason.setAttribute('aria-label','Обоснование '+row.id);
  select.value=state[row.id]?.outcome||'pending'; reason.value=state[row.id]?.reason||'';
  function save(){state[row.id]={outcome:select.value,reason:reason.value};try{localStorage.setItem(storage,JSON.stringify(state))}catch{}}
  select.onchange=save; reason.oninput=save;view.append(select,reason);document.querySelector('main').append(view);
}
document.getElementById('download').onclick=()=>{
  const decisions=Object.fromEntries(packet.cases.map(r=>[r.id,state[r.id]||{outcome:'pending',reason:''}]));
  const withoutReason=Object.entries(decisions).find(([_,d])=>d.outcome!=='pending'&&!d.reason.trim());
  if(withoutReason){status.textContent='Укажите основание для '+withoutReason[0];return;}
  const uri=URL.createObjectURL(new Blob([JSON.stringify({manifest:packet.manifest,exports:packet.exports,decisions},null,2)+'\\n'],{type:'application/json'}));
  const link=show('a');link.href=uri;link.download='text_review.json';link.click();setTimeout(()=>URL.revokeObjectURL(uri),1000);
};</script></body></html>'''
    (out/'text.html').write_text(html.replace('__JOINT_TEXT__', protected_json(deck)), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit('Укажите пустую папку для совместной сверки.')
    source = load(args.inputs / 'manifest.json')
    text = analysis(args.inputs, 'text_real', 100)
    road = analysis(args.inputs, 'road_real', 73)
    args.output.mkdir(parents=True, exist_ok=True)
    text_cases(args.inputs, args.output, text)
    road_cases(args.inputs, args.output, road, source)
    print(f"Комментариев для согласования: {len(text['disagreements'])}. Снимков: {len(road['disagreements'])}.")


if __name__ == '__main__':
    main()
