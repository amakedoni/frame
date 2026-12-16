"""Проверка журналов и сборка таблиц для двух ноутбуков обучения."""
import argparse
from pathlib import Path
import csv
import hashlib
import json

ARMS = ['base', 'real', 'volume_control', 'combined', 'synthetic', 'full', 'mixed_small']


def read(f):
    return json.loads(f.read_bytes())


def table(dest, rows):
    with dest.open('w', encoding='utf-8', newline='') as f:
        writer=csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def collect(data, results):
    results.mkdir(exist_ok=True, parents=True)
    (results/'roads').mkdir(exist_ok=True)
    (results/'text').mkdir(exist_ok=True)
    texts = list(csv.DictReader((data/'text_curves.csv').open(encoding='utf-8-sig')))
    assert len(texts)==len(ARMS)*21
    for name in ARMS:
        folds={(r['fold'],float(r['fraction'])) for r in texts if r['variant']==name}
        assert folds=={(str(i),f) for i in range(1,6) for f in (.25,.5,.75,1.)}|{('test',1.)}
    index={r['id']:r for r in read(data/'cache/index.json')['rows']}
    usa={k for k,r in index.items() if r['partition']=='road_us_test'}
    ec={k for k,r in index.items() if r['partition']=='road_ec_test'}
    assert len(usa)==950 and len(ec)==120
    audit=read(data/'review/audit.json')
    assert hashlib.sha256((data/'review/road_reviewed.json').read_bytes()).hexdigest()==audit['sha256']
    runs,curves=[],[]
    for name in ARMS:
        covered=set()
        for i in ['0','1','2','3','4','test']:
            ident=f'{name}_{i}'
            fold=str(int(i)+1) if i!='test' else i
            rec=read(data/'results'/f'{ident}.json')
            conf=rec['configuration']
            split=read(data/'splits'/f'{ident}.json')
            assert conf['seed']==42 and not conf['pretrained'] and conf['steps']==512
            if name in ['real','combined','mixed_small']:
                assert conf['review_sha256']==audit['sha256']
            assert hashlib.sha256((data/'results'/f'{ident}.pt').read_bytes()).hexdigest()==rec['weight_sha256']
            for field in ('training_ids','validation_ids','external_ids'):
                assert rec[field]==split[field] and len(set(rec[field]))==len(rec[field])
            train=set(rec['training_ids'])
            val=set(rec['validation_ids'])
            assert not (train & (val|usa|ec))
            assert not ({index[k]['group'] for k in train}&{index[k]['group'] for k in val|usa|ec})
            assert all(index[k]['parent'] in train for k in train if index[k]['partition']=='road_synthetic')
            if i=='test':
                assert usa==val and ec==set(rec['external_ids'])
            else:
                assert not (val & (usa|ec|covered)) and len(val)==600
                covered.update(val)
            row=dict(variant=name, fold=fold, training=len(train), validation=len(val),
                     steps=conf['steps'],seconds=rec['wall_seconds'])
            for ds,key in [('us','scores'),('ec','ecuador')]:
                s=rec[key] or {}
                clean=s.get('clean',{})
                row[ds+'_map50']=clean.get('map50')
                row[ds+'_map']=clean.get('map50_95')
                for c in ('D00','D10','D20','D40'):
                    row[ds+'_'+c]=clean.get('classes',{}).get(c,{}).get('ap50')
                for kind in ('dark','blur'):
                    row[ds+'_'+kind]=s.get(kind,{}).get('map50')
            runs.append(row)
            assert [v['step'] for v in rec['curves']]==list(range(64,513,64))
            for v in rec['curves']:
                curves.append(dict(variant=name,fold=fold,step=v['step'],train_loss=v['train_loss'],
                                   valid_loss=v['validation_loss']))
        assert len(covered)==3000
    table(results/'roads/runs.csv',runs)
    table(results/'roads/curves.csv',curves)
    table(results/'text/curves.csv',texts)
    print('Проверено запусков детектора',len(runs),'и классификатора',len(texts))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('--out',type=Path,default=Path('recomputed/tables'))
    args=parser.parse_args()
    collect(args.folder,args.out)
