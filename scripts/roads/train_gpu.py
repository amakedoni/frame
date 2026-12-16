"""Train fresh detectors on DirectML, with a reserved 950-image US test and separate Ecuador evaluation."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

import numpy as np
import psutil
import torch

from detector import ARCH, Detector, AdamW, normalize, target, loss, get_gpu, decode, GRID, LABELS, SIZE

HERE=Path(__file__).resolve().parent
os.environ.setdefault('YOLO_CONFIG_DIR',str(HERE))
from train_coursework_roads import summarize_ap

SEED=42
ARMS=['base','real','volume_control','synthetic','combined','full']
PRIMARY=tuple(ARMS)
ARMS = [*PRIMARY, 'mixed_small']
BATCH=64
WIDTH=48
STEPS=512
PERIOD=64
LR=.003


def save(path,data):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    temp.replace(path)


class Data:
    def __init__(self,cache,splits):
        doc=json.loads((cache/'index.json').read_bytes())
        assert (doc['size'],doc['grid'])==(SIZE,GRID)
        self.sha=doc['archives']
        self.rows=doc['rows']
        self.review_sha = doc.get('review_sha256')
        self.key={r['id']:i for i,r in enumerate(self.rows)}
        assert len(self.key)==len(self.rows)
        self.splits=splits
        self.x=normalize(np.load(cache/'cells.npy',mmap_mode='r'))
        self.y=np.stack([target(r['target']) for r in self.rows])
        self.noisy=np.load(cache/'distorted.npy')
        self.testidx={k:i for i,k in enumerate(doc['distorted'])}

    def split(self,arm,fold):
        rec=json.loads((self.splits/f'{arm}_{fold}.json').read_bytes())
        if arm in ('real','combined','mixed_small'):
            assert self.review_sha and rec['configuration']['review_sha256']==self.review_sha, 'Run apply_review.py first'
        assert rec['configuration']['archive_sha256']==self.sha
        train=[self.key[k] for k in rec['training_ids']]
        valid=[self.key[k] for k in rec['validation_ids']]
        assert len(set(train))==len(train) and set(valid).isdisjoint(train)
        groups={self.rows[i]['group'] for i in valid}
        for i in train:
            r=self.rows[i]
            assert r['partition'] not in ('road_us_test','road_ec_test','excluded')
            if fold!='test' and r['partition']!='road_real':
                assert r['fold']!=int(fold) and r['group'] not in groups
            if fold=='test' and r['partition']=='road_real':
                assert r['group'] not in groups
        ids=set(rec['training_ids'])
        assert all(self.rows[i].get('parent') in ids for i in train if self.rows[i]['partition']=='road_synthetic')
        expect='road_us_test' if fold=='test' else 'road_base'
        assert len(valid)==len(set(valid))==(950 if fold=='test' else 600)
        assert all(self.rows[i]['partition']==expect for i in valid)
        assert all(self.rows[i]['fold']==(None if fold=='test' else int(fold)) for i in valid)
        assert {self.rows[i]['group'] for i in train}.isdisjoint(groups)
        tests={r['group'] for r in self.rows if r['partition'] in ('road_us_test','road_ec_test')}
        assert tests.isdisjoint(self.rows[i]['group'] for i in train)
        if fold=='test':
            ext=[self.key[k] for k in rec['external_ids']]
            assert len(ext)==len(set(ext))==120
            assert all(self.rows[i]['partition']=='road_ec_test' for i in ext)
        return np.array(train),np.array(valid)

    def ecuador(self,arm):
        rec=json.loads((self.splits/f'{arm}_test.json').read_bytes())
        return np.array([self.key[k] for k in rec['external_ids']])

    def batches(self,train,steps):
        rng=np.random.default_rng(SEED)
        pools=[np.array([i for i in train if any(a[0]==cls for a in self.rows[i]['target'])])
               for cls in range(4)]
        assert all(map(len,pools))
        count=steps*BATCH*3//4
        assert count>=len(train)
        allrows=np.concatenate([rng.permutation(train) for _ in range(math.ceil(count/len(train)))])[:count].reshape(steps,-1)
        extra=[rng.choice(g,size=(steps,BATCH//16),replace=True) for g in pools]
        for batch in np.concatenate([allrows,*extra],axis=1):
            x=self.x[batch]
            y=self.y[batch]
            # Mirror images, signed horizontal offsets and both diagonal ridge responses together.
            if rng.random()<.5:
                x=x[:,:,:,::-1].copy()
                x[:,[9,10]]=x[:,[10,9]]
                y=y[:,:,:,::-1].copy()
                y[:,4:8]*=-1
            factors=rng.uniform(.75,1.22,size=(len(x),1,1,1)).astype('f')
            x*=factors
            x[:,[0,13,14]]+=rng.uniform(-.45,.45,size=(len(x),1,1,1)).astype('f')
            yield torch.from_numpy(x),torch.from_numpy(y)


@torch.no_grad()
def evaluate(model,data,idx,gpu,mode='clean',metric=True):
    model.eval()
    preds=[]; costs=[]
    for i in range(0,len(idx),BATCH):
        sel=idx[i:i+BATCH]
        x=data.x[sel] if mode=='clean' else normalize(data.noisy[[data.testidx[j] for j in sel],int(mode=='blur')])
        output=model(torch.from_numpy(x).to(gpu))
        if metric:
            preds.extend(decode(output))
        else:
            costs.append(float(loss(output,torch.from_numpy(data.y[sel]).to(gpu)).item()))
    if metric:
        return summarize_ap([data.rows[i] for i in idx],preds)
    return mean(costs)


def train_one(data,arm,fold,gpu,name,out,steps):
    import torch_directml as dml
    tag=f'{arm}_{fold}'
    train,v=data.split(arm,fold)
    conf=dict(condition=arm,fold=None if fold=='test' else int(fold),seed=SEED,architecture=ARCH,width=WIDTH,
              training_size=len(train),validation_size=len(v),image_size=SIZE,grid=GRID,batch=BATCH,
              evaluation='us950' if fold=='test' else 'us_cv',extra_test_size=120 if fold=='test' else 0,
              split_sha256=hashlib.sha256((data.splits/(tag+'.json')).read_bytes()).hexdigest(),
              steps=steps,optimizer='AdamW',lr=LR,weight_decay=.001,pretrained=False,
              device=str(gpu),gpu=name,backend='torch-directml',archive_sha256=data.sha,
              trainer_sha256=hashlib.sha256(b''.join((HERE/f).read_bytes() for f in
                       ('detector.py','train_gpu.py','road_features.py','us_split.py','sampling.py','train_coursework_roads.py'))).hexdigest())
    if arm in ('real','combined','mixed_small'):
        conf['review_sha256']=data.review_sha
    meta=out/(tag+'.json')
    saved=out/(tag+'.pt')
    if saved.is_file() and meta.is_file():
        rec=json.loads(meta.read_bytes())
        if rec['configuration']==conf and rec['weight_sha256']==hashlib.sha256(saved.read_bytes()).hexdigest():
            print('Reusing',tag,flush=True)
            return rec
        raise ValueError(f'Choose a new output directory for {tag}')
    torch.manual_seed(SEED)
    net=Detector(WIDTH).to(gpu)
    assert all(p.device.type=='privateuseone' for p in net.parameters())
    initial=net.output.weight.detach().cpu().clone()
    opt=AdamW(net)
    curve=[]
    subset=np.random.default_rng(SEED).permutation(v)[:128]
    process=psutil.Process()
    rss=0; dml_alloc=0
    start=perf_counter()
    tick=start
    losses=[]
    net.train()
    print(tag,'start',len(train),'train',len(v),conf['evaluation'],flush=True)
    for step,(x,y) in enumerate(data.batches(train,steps),1):
        rate=LR*min(1.,.1+step/28.)*(.06+.94*(1.+math.cos(math.pi*step/steps))/2.)
        net.zero_grad(set_to_none=True)
        value=loss(net(x.to(gpu)),y.to(gpu))
        value.backward()
        opt.step(rate)
        losses.append(value.detach())
        if step%PERIOD==0:
            avg=float(torch.stack(losses).mean().item())
            assert math.isfinite(avg)
            seconds=perf_counter()-tick
            val_loss=evaluate(net,data,subset,gpu,metric=False) if fold!='test' else None
            rss=max(rss,process.memory_info().rss)
            dml_alloc=max(dml_alloc,sum(dml.gpu_memory(0)))
            curve.append(dict(step=step,train_loss=avg,validation_loss=val_loss,train_seconds=seconds,lr=rate))
            if step==steps: print(tag,step,'train %.4f'%avg,'validation',round(val_loss,4) if val_loss else '-',flush=True)
            losses=[]
            net.train()
            tick=perf_counter()
    assert opt.stepno==steps and not torch.equal(net.output.weight.detach().cpu(),initial)
    modes=['clean','dark','blur'] if fold=='test' else ['clean']
    scores={m:evaluate(net,data,v,gpu,m) for m in modes}
    ext=data.ecuador(arm) if fold=='test' else []
    scores_ec={m:evaluate(net,data,ext,gpu,m) for m in modes} if fold=='test' else {}
    obj={'weights':{k:v.detach().cpu() for k,v in net.state_dict().items()},'classes':LABELS,
         'architecture':ARCH,'configuration':conf,'trained_from_scratch':True}
    part=saved.with_suffix('.partial')
    torch.save(obj,part)
    part.replace(saved)
    rec={'configuration':conf,'scores':scores,'ecuador':scores_ec,'curves':curve,
         'external_ids':[data.rows[i]['id'] for i in ext],'rss_sampled_mb':rss/2**20,
         'dml_sampled_mb':dml_alloc,'wall_seconds':perf_counter()-start,
         'weight_sha256':hashlib.sha256(saved.read_bytes()).hexdigest(),
         'training_ids':[data.rows[i]['id'] for i in train],
         'validation_ids':[data.rows[i]['id'] for i in v]}
    save(meta,rec)
    print(tag,'mAP50 %.6f mAP50-95 %.6f'%(scores['clean']['map50'],scores['clean']['map50_95']),flush=True)
    return rec


def summarize(out):
    stats={}
    for arm in ARMS:
        folds=[json.loads((out/f'{arm}_{f}.json').read_bytes()) for f in range(5) if (out/f'{arm}_{f}.json').is_file()]
        if not folds:
            continue
        stats[arm]={'folds':len(folds)}
        for k in ('map50','map50_95'):
            vals=[r['scores']['clean'][k] for r in folds]
            stats[arm][k]={'mean':mean(vals),'sd':stdev(vals) if len(vals)>1 else None,'values':vals}
    best=None
    if all(stats.get(a,{}).get('folds')==5 for a in PRIMARY):
        best=max(PRIMARY,key=lambda k:stats[k]['map50_95']['mean'])
    us_test={a:json.loads((out/f'{a}_test.json').read_bytes())['scores'] for a in ARMS if (out/f'{a}_test.json').exists()}
    external={a:json.loads((out/f'{a}_test.json').read_bytes())['ecuador'] for a in us_test}
    save(out/'summary.json',dict(cv=stats,selected_by_cv=best,us_test=us_test,ecuador=external))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--cache',type=Path,default=HERE/'cache')
    parser.add_argument('--splits',type=Path,default=HERE/'splits')
    parser.add_argument('--out',type=Path,default=HERE/'results')
    parser.add_argument('--steps',type=int,default=STEPS)
    parser.add_argument('--arms',nargs='+',choices=ARMS,default=ARMS)
    parser.add_argument('--folds',nargs='+',choices=['0','1','2','3','4','test'],default=['0','1','2','3','4','test'])
    args=parser.parse_args()
    assert args.steps%PERIOD==0
    args.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2)
    gpu,name=get_gpu()
    print('GPU:',name,gpu,'fallback forbidden',flush=True)
    data=Data(args.cache,args.splits)
    for f in args.folds:
        if f=='test':
            cv=json.loads((args.out/'summary.json').read_bytes())
            assert cv['selected_by_cv'] is not None
            if not (args.out/'selection.json').exists():
                save(args.out/'selection.json',dict(criterion='max mean CV mAP50-95 among the six primary conditions, mixed_small is exploratory',cv=cv['cv'],selected_by_cv=cv['selected_by_cv']))
            print('Locked CV choice',cv['selected_by_cv'],flush=True)
        for a in args.arms:
            train_one(data,a,f,gpu,name,args.out,args.steps)
            summarize(args.out)


if __name__=='__main__':
    main()
