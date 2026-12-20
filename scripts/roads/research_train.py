"""Training loop, validation and the six road experiments."""
from dataclasses import asdict
from datetime import datetime
import gc
import json
import math
from pathlib import Path
from statistics import mean
from time import perf_counter
import warnings

import numpy as np
import psutil
import torch
from torchvision.ops import box_iou
from ultralytics.utils.metrics import ap_per_class, smooth

from .research_data import ARMS, LABELS, TESTS, CellCache, Geometry, Vram, read, save, sha
from .research_model import (
    N, AdamW, Objective, Settings, Targets, anchors_for, new_detector, normalize, weight_hash,
)

IOU = np.linspace(0.50, 0.95, 10)


def hardware():
    import torch_directml
    warnings.filterwarnings('error',message=r'.*fall back to run on the CPU.*')
    assert torch_directml.is_available()
    name = torch_directml.device_name(0).strip('\x00')
    device = torch_directml.device(0)
    assert device.type=='privateuseone' and 'basic render' not in name.lower() and 'warp' not in name.lower()
    return device,name


def horizontal_reflect(features,targets,detail):
    x=features[...,::-1].copy()
    y=targets[...,::-1].copy()
    x[:,[9,10]]=x[:,[10,9]]
    if detail:
        x[:,[16,17,18,19]]=x[:,[17,16,19,18]]
    y[:,N:2*N]*=-1
    return x,y


class Split:
    def __init__(self,data,cache,valid_cache,settings,arm,fold):
        train_ids,val_ids,ext_ids,fingerprint = data.split(arm,fold)
        core = data.split('base',fold)[0]
        self.geometry=cache.geometry
        core_targets=[cache.rows[cache.ids[i]]['target'] for i in core]
        self.targets=Targets(settings.grid,anchors_for(settings,core_targets),settings.region)
        self.class_weights=np.ones(N,dtype=np.float32)
        if settings.weighting=='inverse_sqrt':
            counts=np.bincount([box[0] for image in core_targets for box in image],minlength=N)
            assert all(counts)
            self.class_weights=np.sqrt(counts.max()/counts).clip(1,3).astype(np.float32)
        self.arm,self.fold,self.fingerprint=arm,fold,fingerprint
        self.train_ids,self.val_ids,self.ext_ids=train_ids,val_ids,ext_ids
        if settings.sample_limit:
            order=np.random.default_rng(settings.seed).permutation(len(train_ids))
            rare=[i for i in train_ids if any(b['label']=='D40' for b in data.rows[i]['boxes'])][:3]
            train_ids=list(dict.fromkeys([*rare,*(train_ids[i] for i in order)]))[:settings.sample_limit]
            self.train_ids=self.val_ids=train_ids
        selected_ids=list(dict.fromkeys(train_ids+([] if fold=='test' else self.val_ids)))
        train_index={key:i for i,key in enumerate(selected_ids)}
        self.rows=[cache.rows[cache.ids[i]] for i in selected_ids]
        self.train=np.array([train_index[i] for i in train_ids])
        self.val=np.array([train_index[i] for i in self.val_ids]) if fold!='test' else None
        g=settings.grid
        self.x=np.empty((len(selected_ids),cache.channels,g,g),np.float32)
        self.y=np.empty((len(selected_ids),5*N,g,g),np.float32)
        for start in range(0,len(selected_ids),128):
            section=slice(start,start+128)
            self.x[section]=normalize(cache.features(cache.lookup(selected_ids[section])))
            self.y[section]=np.stack([self.targets.encode(row['target']) for row in self.rows[section]])
        self.test=valid_cache

    def batches(self,settings):
        rng=np.random.default_rng(settings.seed)
        batch=settings.batch
        pool=[np.array([i for i in self.train if any(a[0]==cls for a in self.rows[i]['target'])])
              for cls in range(N)]
        if settings.rare=='boost':
            extra_counts=(0,0,batch//8,batch//8)
        elif settings.rare=='strong':
            extra_counts=(0,batch//32,batch//8,batch//4)
        elif settings.rare=='uniform':
            extra_counts=(0,0,0,0)
        else:
            extra_counts=(batch//16,)*4
        bulk=batch-sum(extra_counts)
        count=bulk*settings.steps
        assert count>=len(self.train)
        allrows=np.concatenate([rng.permutation(self.train) for _ in range(math.ceil(count/len(self.train)))])[:count].reshape(settings.steps,-1)
        extras=[rng.choice(g,size=(settings.steps,n),replace=True) for g,n in zip(pool,extra_counts) if len(g) and n]
        if sum(x.shape[1] for x in extras)!=sum(extra_counts):
            assert settings.sample_limit
            missing=sum(extra_counts)-sum(x.shape[1] for x in extras)
            extras.append(rng.choice(self.train,size=(settings.steps,missing),replace=True))
        for selection in np.concatenate([allrows,*extras],axis=1):
            x,y=self.x[selection],self.y[selection]
            if settings.augmentation!='none':
                if rng.random()<.5:
                    x,y=horizontal_reflect(x,y,settings.detail)
                lo,hi,brightness=(.60,1.35,.70) if settings.augmentation=='strong' else (.75,1.22,.45)
                factors=rng.uniform(lo,hi,size=(len(x),1,1,1)).astype('f')
                x*=factors
                x[:,[0,13,14]]+=rng.uniform(-brightness,brightness,size=(len(x),1,1,1)).astype('f')
            yield torch.from_numpy(x),torch.from_numpy(y)


def training_step(model, objective, optimizer, images, targets, device, learning_rate):
    model.zero_grad(set_to_none=True)
    prediction = model(images.to(device))
    loss = objective(prediction, targets.to(device))
    loss.backward()
    optimizer.step(learning_rate)
    return loss


def training_loop(model, split, settings, device, objective, optimizer, period, fold, memory, run, label, conf):
    curve=[]
    t0=tick=last_sample=perf_counter()
    vals=[]
    print('START',settings.label,label,conf['train'],conf['validation'],json.dumps(conf['settings']),flush=True)
    model.train()
    for step,(x,y) in enumerate(split.batches(settings),1):
        rate=settings.lr*min(1.,.1+step/settings.warmup)*(.06+.94*(1.+math.cos(math.pi*step/settings.steps))/2.)
        value = training_step(model, objective, optimizer, x, y, device, rate)
        vals.append(value.detach())
        now=perf_counter()
        if now-last_sample>=1.:
            memory()
            last_sample=now
        if step%period==0 or step==settings.steps:
            value=float(torch.stack(vals).mean().item())
            if not math.isfinite(value):
                raise ArithmeticError(f'{settings.label} {label}: invalid loss at step {step}')
            train_seconds=perf_counter()-tick
            started=perf_counter()
            validation,v_loss,preds=(evaluate(model,split,split.val,device,settings.batch,objective,
                                    small=step==settings.steps) if fold!='test' else (None,None,None))
            elapsed=perf_counter()-started
            row=dict(step=step,epoch_equivalent=step*settings.batch/len(split.train),lr=rate,train_loss=value,
                     valid_loss=v_loss,validation=validation,train_seconds=train_seconds,validation_seconds=elapsed)
            curve.append(row)
            memory()
            save(run/f'{label}.progress.json',dict(configuration=conf,curve=curve))
            print('STEP',settings.label,label,step,round(value,5),None if v_loss is None else round(v_loss,5),
                  None if validation is None else round(100*validation['map50_95'],4),round(train_seconds,2),flush=True)
            model.train()
            vals=[]
            tick=perf_counter()
    return curve,t0,preds


def summarize(rows,predictions,size,small_only=False,confidence_point=None):
    """Match highest confidence first, once per class and IoU threshold."""
    truth_labels=[]
    confidence,predicted_class,matches=[],[],[]
    for row,(boxes,scores,classes) in zip(rows,predictions,strict=True):
        target=torch.tensor(row['target'],dtype=torch.float32).reshape(-1,5)
        truth=target[:,0].numpy().astype(int)
        area=lambda b: ((b[:,2]-b[:,0])*(b[:,3]-b[:,1]))*(size**2)
        truth_ignore=area(target[:,1:]).numpy()>=32**2 if small_only else np.zeros(len(truth),bool)
        pred_ignore=area(boxes).numpy()>=32**2 if small_only else np.zeros(len(classes),bool)
        truth_labels.extend(truth[~truth_ignore])
        scores_np,classes_np=scores.numpy(),classes.numpy()
        match=np.zeros((len(classes),len(IOU)),dtype=bool)
        ignore=np.zeros_like(match)
        if len(classes) and len(truth):
            overlaps=box_iou(boxes,target[:,1:]).numpy()
            overlaps*=classes_np[:,None]==truth[None,:]
            for column,threshold in enumerate(IOU):
                taken=set()
                for prediction in np.flatnonzero(overlaps.max(axis=1)>=threshold):
                    options=[idx for idx in np.flatnonzero(overlaps[prediction]>=threshold) if idx not in taken]
                    if options:
                        best=max(options,key=lambda j:(not truth_ignore[j],overlaps[prediction,j]))
                        taken.add(best)
                        ignore[prediction,column]=truth_ignore[best]
                        match[prediction,column]=not truth_ignore[best]
        if small_only:
            ignore |= (~match & pred_ignore[:,None])
        confidence.extend(scores_np)
        predicted_class.extend(classes_np)
        matches.extend(zip(match,ignore))
    truth_labels=np.array(truth_labels,dtype=int)
    flags=np.array([m for m,_ in matches],dtype=bool).reshape(-1,len(IOU))
    ignores=np.array([m for _,m in matches],dtype=bool).reshape(-1,len(IOU))
    scores=np.array(confidence,dtype=float)
    classes=np.array(predicted_class,dtype=int)
    if small_only:
        records=[]
        for i in range(len(IOU)):
            ok=~ignores[:,i]
            records.append(ap_per_class(flags[ok,i,None],scores[ok],classes[ok],truth_labels))
        stats=records[0]
        ap=np.concatenate([r[5] for r in records],axis=1)
    else:
        stats=ap_per_class(flags,scores,classes,truth_labels)
        ap=stats[5]
    classes=stats[6]
    if not len(classes):
        return {'images':len(rows),'classes':{},'map50':None,'map50_95':None}
    if confidence_point is None:
        confidence_point=float(stats[10][smooth(stats[9].mean(axis=0),.1).argmax()])
        precisions,recalls=stats[2],stats[3]
    else:
        precisions,recalls=[],[]
        for c in classes:
            chosen=(np.asarray(predicted_class)==c)&(scores>=confidence_point)&~ignores[:,0]
            true=int(flags[chosen,0].sum())
            precisions.append(true/max(1,int(chosen.sum())))
            recalls.append(true/int((truth_labels==c).sum()))
    metrics={LABELS[c]:dict(ap50=float(a[0]),ap50_95=float(a.mean()),
                            objects=int((truth_labels==c).sum()),precision=float(p),recall=float(r))
             for c,a,p,r in zip(classes,ap,precisions,recalls)}
    return {'images':len(rows),'map50':float(ap[:,0].mean()),'map50_95':float(ap.mean()),
            'precision':float(np.mean(precisions)),'recall':float(np.mean(recalls)),
            'score_threshold':confidence_point,'classes':metrics}


@torch.no_grad()
def evaluate(model,split,idx,gpu,batch,objective,*,mode='clean',external=False,topk=256,max_det=80,small=False,confidence_point=None):
    model.eval()
    preds=[]
    numerator,denominator=0.,0.
    if external:
        rows=[split.test.rows[i] for i in idx]
    else:
        rows=[split.rows[i] for i in idx]
    for start in range(0,len(idx),batch):
        select=idx[start:start+batch]
        raw=normalize(split.test.features(select,mode)) if external else split.x[select]
        output=model(torch.from_numpy(raw).to(gpu))
        preds.extend(split.targets.decode(output,topk=topk,max_det=max_det))
        if not external:
            y=torch.from_numpy(split.y[select])
            positive=float(y[:,:N].sum())
            val=float(objective(output,y.to(gpu)).item())
            numerator+=val*(positive+.001)
            denominator+=positive+.001
    metrics=summarize(rows,preds,split.geometry.size,confidence_point=confidence_point)
    if small:
        metrics['small']=summarize(rows,preds,split.geometry.size,small_only=True,confidence_point=confidence_point)
    return metrics, (numerator/denominator if denominator else None), preds


def save_predictions(path,predictions,ids):
    boxes,scores,classes=zip(*predictions,strict=True)
    np.savez_compressed(path,ids=np.asarray(ids),length=np.asarray([len(x) for x in boxes]),
                        xyxy=torch.cat(boxes).numpy(),scores=torch.cat(scores).numpy(),
                        class_id=torch.cat(classes).numpy())


def save_evaluation(model, split, settings, objective, device, fold, selection, memory, run, label, curve, preds, ablate_decode):
    scores={}
    if fold=='test':
        validation_start=perf_counter()
        for name,ids in (('USA',split.val_ids),('Ecuador',split.ext_ids)):
            scores[name]={}
            for mode in ('clean','dark','blur'):
                result,_,p=evaluate(model,split,split.test.lookup(ids),device,settings.batch,objective,
                                    mode=mode,external=True,small=True,
                                    confidence_point=selection['reporting_score_threshold'])
                scores[name][mode]=result
                save_predictions(run/f'{label}_{name}_{mode}.npz',p,ids)
                memory()
    else:
        validation_start=None
        scores['validation']=curve[-1]['validation']
        save_predictions(run/f'{label}_validation.npz',preds,split.val_ids)
        if ablate_decode:
            scores['decode_controls']={}
            for topk,max_det in ((512,80),(512,150),(1024,150)):
                result,_,_=evaluate(model,split,split.val,device,settings.batch,objective,topk=topk,max_det=max_det)
                scores['decode_controls'][f'{topk}/{max_det}']=result
    return scores,validation_start


def save_checkpoint(path,model,conf,initial,weight_state):
    state={k:v.detach().cpu() for k,v in model.state_dict().items()}
    part=path.with_suffix('.partial')
    torch.save(dict(weights=state,configuration=conf,trained_from_scratch=True,
                    initialization_sha256=initial,parameter_sha256=weight_state,classes=LABELS),part)
    part.replace(path)


def start_training(settings, channels, device):
    model = new_detector(settings, channels)
    initial = weight_hash(model)
    parameters = sum(p.numel() for p in model.parameters())
    model = model.to(device)
    assert all(p.device.type == "privateuseone" for p in model.parameters())
    optimizer = AdamW(model, settings.decay)
    return model, initial, parameters, optimizer


def train(data,cache,settings,arm,fold,device,gpu_name,output,period=256,test_cache=None,ablate_decode=False):
    label=f'{arm}_{fold}'
    run=Path(output)/settings.label
    run.mkdir(exist_ok=True,parents=True)
    path=run/f'{label}.json'
    ckpt=run/f'{label}.pt'
    preprocessing_start=perf_counter()
    selection=None
    if fold=='test':
        assert test_cache is not None
        selection=read(Path(output)/'selection.json')
        assert selection['selected_by_cv']==arm and selection['settings']==asdict(settings)
    split=Split(data,cache,test_cache,settings,arm,fold)
    conf=dict(settings=asdict(settings),architecture='contrast_resnet',arm=arm,fold=fold,
              train=len(split.train_ids),validation=len(split.val_ids),split_sha256=split.fingerprint,
              data=data.index['inputs'],anchor=split.targets.anchor.tolist(),offset=split.targets.offset.tolist(),
              class_weights=split.class_weights.tolist(),
              device=str(device),gpu=gpu_name,backend=f'torch-directml / torch {torch.__version__}',
              pretrained=False, resume=False)
    if fold=='test':
        conf['reporting_score_threshold']=selection['reporting_score_threshold']
    if ckpt.exists() and path.exists():
        rec=read(path)
        archived={**rec['configuration']}
        archived['settings']=asdict(Settings(**archived['settings']))
        archived.setdefault('class_weights',[1.]*N)
        assert archived==conf and rec['weight_sha256']==sha(ckpt)
        print('REUSE',settings.label,label,flush=True)
        return rec
    model, initial, parameters, optimizer = start_training(settings, cache.channels, device)
    class_weights=split.class_weights if settings.weighting=='inverse_sqrt' else None
    objective=Objective(settings.objective,split.targets,device,class_weights)
    prep_seconds=perf_counter()-preprocessing_start

    process=psutil.Process()
    mem=Vram()
    usage=[]
    def memory():
        dedicated=mem.bytes()
        usage.append((process.memory_info().rss,dedicated))
    memory()
    curve,t0,preds = training_loop(model,split,settings,device,objective,optimizer,period,fold,memory,run,label,conf)
    assert optimizer.stepno==settings.steps
    weight_state=weight_hash(model)
    assert initial!=weight_state
    scores,validation_start = save_evaluation(model,split,settings,objective,device,fold,
        selection,memory,run,label,curve,preds,ablate_decode)
    save_checkpoint(ckpt,model,conf,initial,weight_state)
    sampled=[b for _,b in usage if b is not None]
    record=dict(configuration=conf,parameters=parameters,scores=scores,
                training_ids=split.train_ids,validation_ids=split.val_ids,external_ids=split.ext_ids,
                peaks=dict(rss_mib=max(r for r,_ in usage)/2**20,
                           vram_mib=max(sampled)/2**20 if sampled else None,vram_samples=len(sampled),
                           vram_method='WDDM GPU Process Memory Dedicated Usage, PID, sampled'),
                cache_path=cache.path,cache_open_seconds=cache.seconds,split_prepare_seconds=prep_seconds,
                curve=curve,wall_seconds=perf_counter()-t0,
                training_seconds=sum(r['train_seconds'] for r in curve),
                validation_seconds=sum(r['validation_seconds'] for r in curve),
                heldout_seconds=perf_counter()-validation_start if validation_start else None,
                completed_at=datetime.now().astimezone().isoformat(),
                initialization_sha256=initial,parameter_sha256=weight_state,weight_sha256=sha(ckpt))
    save(path,record)
    print('DONE',settings.label,label,record['wall_seconds'],record['peaks'],flush=True)
    return record


def validation_point(cache,run_directory,arm):
    rows,predictions=[],[]
    for fold in range(5):
        path=run_directory/f'{arm}_{fold}_validation.npz'
        with np.load(path,allow_pickle=False) as pack:
            ids=pack['ids']
            rows.extend(cache.rows[i] for i in cache.lookup(ids))
            offsets=np.r_[0,np.cumsum(pack['length'])]
            arrays=[torch.from_numpy(pack[key]) for key in ('xyxy','scores','class_id')]
            predictions.extend(tuple(a[left:right] for a in arrays) for left,right in zip(offsets[:-1],offsets[1:]))
    return summarize(rows,predictions,cache.geometry.size)['score_threshold']


def run_series(data,settings,output,cache_dir,device,name,legacy_cache=None):
    output=Path(output)
    started=perf_counter()
    dev_ids={k for k,v in data.rows.items() if v['partition'] not in (*TESTS,'excluded')}
    geometry=Geometry(settings.size,settings.grid,settings.kernels,settings.detail)
    cache=CellCache(data,geometry,cache_dir,dev_ids,legacy_cache=legacy_cache)
    cache_manifest=Path(cache.path)/'complete.json'
    cold=read(cache_manifest)['seconds'] if cache_manifest.is_file() else None
    print('SERIES CACHE',len(dev_ids),cache.seconds,cold,flush=True)
    records={arm:[] for arm in ARMS}
    for fold in range(5):
        common=data.split('base',fold)[1]
        arm_anchors=[]
        for arm in ARMS:
            rec=train(data,cache,settings,arm,fold,device,name,output,
                      period=128 if settings.steps<=512 else 256)
            records[arm].append(rec)
            assert rec['validation_ids']==common
            arm_anchors.append(rec['configuration']['anchor'])
            print('COMPLETED',arm,fold+1,rec['scores']['validation']['map50_95'],flush=True)
            gc.collect()
        assert all(a==arm_anchors[0] for a in arm_anchors)
    means={arm:mean([r['scores']['validation']['map50_95'] for r in results]) for arm,results in records.items()}
    selected=max(ARMS,key=means.get)
    holdout_point=validation_point(cache,output/settings.label,selected)
    selection=dict(settings=asdict(settings),criterion='five-fold mean mAP50-95',
                   selected_by_cv=selected,mean_map50_95=means,reporting_score_threshold=holdout_point,
                   weight_hashes={a:[x['weight_sha256'] for x in v] for a,v in records.items()},
                   locked_at=datetime.now().astimezone().isoformat(),
                   observed_series_wall_seconds=perf_counter()-started,
                   development_cache_cold_seconds=cold)
    path=output/'selection.json'
    if path.exists():
        saved=read(path)
        fields=('settings','selected_by_cv','mean_map50_95','weight_hashes','reporting_score_threshold')
        assert all(saved[k]==selection[k] for k in fields)
        return saved
    save(path,selection)
    print('SELECTION',selected,means,flush=True)
    return selection


def run_final(data,settings,output,cache_dir,device,name,legacy_cache=None):
    output=Path(output)
    pick=read(output/'selection.json')
    assert all(len(v)==5 for v in pick['weight_hashes'].values())
    assert pick['settings']==asdict(settings)
    arm=pick['selected_by_cv']
    train_ids,usa,ecuador,_=data.split(arm,'test')
    base=data.split('base','test')[0]
    geometry=Geometry(settings.size,settings.grid,settings.kernels,settings.detail)
    training=CellCache(data,geometry,cache_dir,set(train_ids)|set(base),legacy_cache=legacy_cache)
    evaluation=CellCache(data,geometry,cache_dir,usa+ecuador,modes=('clean','dark','blur'))
    return train(data,training,settings,arm,'test',device,name,output,
                 period=128 if settings.steps<=512 else 256,test_cache=evaluation)
