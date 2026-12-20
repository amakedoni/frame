"""Independent AP verification on saved predictions and preprocessing diagnostics."""
import argparse
from pathlib import Path
import sys

import numpy as np


def load_predictions(path):
    with np.load(path,allow_pickle=False) as data:
        ids=data['ids'].tolist()
        cuts=np.r_[0,np.cumsum(data['length'])]
        boxes,scores,classes=(data[k] for k in ('xyxy','scores','class_id'))
    assert cuts[-1]==len(boxes)==len(scores)==len(classes)
    assert len(set(ids))==len(ids)
    return ids,[(boxes[a:b],scores[a:b],classes[a:b]) for a,b in zip(cuts[:-1],cuts[1:])]


def overlaps(pred,truth):
    overlap=np.minimum(pred[:,None,2:],truth[None,:,2:])-np.maximum(pred[:,None,:2],truth[None,:,:2])
    intersection=np.maximum(overlap,0).prod(axis=2)
    a=np.prod(pred[:,2:]-pred[:,:2],axis=1)
    b=np.prod(truth[:,2:]-truth[:,:2],axis=1)
    return intersection/(a[:,None]+b[None,:]-intersection)


def independent_ap(rows,predictions,small_reference=None,confidence_point=None):
    """Use NumPy IoU and independent interpolation on a 101-point recall grid."""
    thresholds=np.linspace(.5,.95,10)
    hits,skips,all_scores,all_classes,truth_class=[],[],[],[],[]
    for row,(boxes,scores,classes) in zip(rows,predictions,strict=True):
        targets=np.asarray(row['target'],dtype=np.float32).reshape(-1,5)
        ids=targets[:,0].astype(int)
        assert np.all(scores[:-1]>=scores[1:]) and 0<=scores.min(initial=0)<=scores.max(initial=0)<=1
        assert np.all((classes>=0)&(classes<4))
        assert np.all((targets[:,1:]>=0)&(targets[:,1:]<=1))
        assert np.all((boxes>=0)&(boxes<=1))
        assert np.all((boxes[:,2:] - boxes[:,:2])>0)
        truth_area=np.prod(targets[:,3:]-targets[:,1:3],axis=1)
        pred_area=np.prod(boxes[:,2:]-boxes[:,:2],axis=1)
        outside=truth_area*(small_reference**2)>=32**2 if small_reference else np.zeros(len(ids),bool)
        truth_class.extend(ids[~outside])
        iou=overlaps(boxes,targets[:,1:])
        accepted=np.zeros((len(classes),len(thresholds)),bool)
        ignored=np.zeros_like(accepted)
        for k,th in enumerate(thresholds):
            available=np.ones(len(ids),dtype=bool)
            possible_match=(iou>=th)&(classes[:,None]==ids[None,:])
            for i in np.flatnonzero(possible_match.any(axis=1)):
                matched=np.flatnonzero(available & possible_match[i])
                if matched.size:
                    inner=matched[~outside[matched]]
                    possible=inner if len(inner) else matched
                    j=possible[np.argmax(iou[i,possible])]
                    available[j]=False
                    accepted[i,k]=not outside[j]
                    ignored[i,k]=outside[j]
            if small_reference:
                ignored[:,k] |= ~accepted[:,k] & (pred_area*small_reference**2>=32**2)
        hits.extend(accepted)
        skips.extend(ignored)
        all_scores.extend(scores)
        all_classes.extend(classes)
    sorted_idx=np.argsort(-np.asarray(all_scores))
    flat_truth=np.asarray(truth_class)
    truth_counts=np.bincount(flat_truth,minlength=4)
    flat_pred=np.asarray(all_classes)[sorted_idx]
    curves=np.array(hits,dtype=bool).reshape(-1,10)[sorted_idx]
    skip=np.array(skips,dtype=bool).reshape(-1,10)[sorted_idx]
    results=[]
    for cls in range(4):
        ap=[]
        for j in range(len(thresholds)):
            sample=curves[(flat_pred==cls)&~skip[:,j],j]
            if not truth_counts[cls] or not len(sample):
                ap.append(0.)
                continue
            tp=sample.cumsum()
            precision=tp/np.arange(1,len(sample)+1)
            recall=tp/truth_counts[cls]
            upper=np.maximum.accumulate(np.r_[0,precision[::-1],1])[::-1]
            y=np.interp(np.linspace(0,1,101),np.r_[0,recall,1],upper)
            ap.append(float((y[0]+y[-1]+2*y[1:-1].sum())/200))
        results.append(ap)
    values=np.asarray(results)
    included=values[truth_counts>0]
    summary=dict(map50=float(included[:,0].mean()),map50_95=float(included.mean()))
    if confidence_point is not None:
        score=np.asarray(all_scores)[sorted_idx]
        precision,recall=[],[]
        for c in np.flatnonzero(truth_counts):
            accepted=(flat_pred==c)&(score>=confidence_point)&~skip[:,0]
            tp=int(curves[accepted,0].sum())
            precision.append(tp/max(1,int(accepted.sum())))
            recall.append(tp/int(truth_counts[c]))
        summary.update(precision=float(np.mean(precision)),recall=float(np.mean(recall)))
    return values,truth_counts,summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('predictions',type=Path)
    parser.add_argument('run_record',type=Path)
    parser.add_argument('prepared_dataset',type=Path)
    args=parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from scripts.roads.research_data import Geometry, LABELS, read

    run = read(args.run_record)
    config=run['configuration']['settings']
    geometry=Geometry(config['size'],config['grid'],config['kernels'])
    index=read(args.prepared_dataset/'index.json')
    by_id={row['id']:row for row in index['rows']}
    ids,predictions=load_predictions(args.predictions)
    assert ids in (run['validation_ids'],run['external_ids'])
    rows=[dict(target=geometry.coordinates(by_id[i])) for i in ids]
    confidence=run['configuration'].get('reporting_score_threshold')
    ap,counts,scores=independent_ap(rows,predictions,confidence_point=confidence)
    for i,(label,n) in enumerate(zip(LABELS,counts)):
        print(f'{label}: {n} objects, AP50={ap[i,0]:.10f}, AP50–95={ap[i].mean():.10f}')
    print(f'{len(ids)} images',scores)


if __name__=='__main__':
    main()
