"""Reconcile EcuPDD annotations and build a separate cache. Original data are read-only."""
import argparse, csv, hashlib, json, shutil
from pathlib import Path
from collections import Counter
from road_features import LABELS, SIZE

HERE=Path(__file__).resolve().parent

def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def write(path, obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8",newline="\n")

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def iou(a,b):
    x,y,r,t=a
    u,v,s,w=b
    overlap=max(min(r,s)-max(x,u),0)*max(min(t,w)-max(y,v),0)
    return overlap/((r-x)*(t-y)+(s-u)*(w-v)-overlap)

def match(a,b):
    cand=[(iou(x["xyxy"],y["xyxy"]),i,j) for i,x in enumerate(a,1) for j,y in enumerate(b,1)]
    pairs={}
    for overlap,i,j in sorted(cand,reverse=True):
        if overlap>=.5 and i not in pairs and j not in pairs.values():
            pairs[i]=j
    return pairs

def load_rules():
    def nums(s):
        return [] if s=="-" else list(map(int,s.split(",")))
    def conv(s):
        return [] if s=="-" else [x.split("=") for x in s.split(",")]
    rules={}
    for line in (HERE/"review_rules.txt").read_text(encoding="utf8").splitlines():
        if line.startswith("#") or not line: continue
        num,drop,sub,extra,recode,note=line.split("|")
        rules[f"REAL-R{int(num):04}"]=(nums(drop),{int(i):int(j) for i,j in conv(sub)},nums(extra),{int(i):l for i,l in conv(recode)},note)
    return rules

def reconcile(rows, second):
    rules=load_rules()
    events=[]; merged=[]; summary=[]; seen=set()
    assert len(rows)==len(second)==73
    for row in sorted(rows,key=lambda x:x["id"]):
        key=row["id"]
        v=second[key]
        for field in ("sha256","width","height"):assert row[field]==v[field]
        a,b=row["boxes"],v["boxes"]
        pairs=match(a,b)
        good={i:j for i,j in pairs.items() if a[i-1]["label"]==b[j-1]["label"]}
        conflict=len(pairs)-len(good)
        if conflict or not pairs or v["status"]=="discuss":
            assert key in rules,key
            seen.add(key)
        drop,sub,extra,recode,note=rules.get(key,([],{},[],{},"Для совпавших объектов взяты средние границы. Остальные рамки оставлены по источнику."))
        assert set(drop+list(sub)+list(recode)).isdisjoint(good),key
        assert set(extra+list(sub.values())).isdisjoint(good.values()),key
        final=[]
        used=set()
        def record(i,j,how,box):
            if box:
                x,y,u,w=box["xyxy"]
                assert box['label'] in LABELS and 0<=x<u<=row["width"] and 0<=y<w<=row["height"]
                assert box not in final
                final.append(box)
            if j:
                assert j not in used
                used.add(j)
            events.append(dict(id=key,A=i,B=j,action=how,result_index=len(final) if box else None,
                            class_A=a[i-1]["label"] if i else None,class_B=b[j-1]["label"] if j else None,
                            overlap=round(iou(a[i-1]["xyxy"],b[j-1]["xyxy"]),6) if i and j else None,
                            result=box))
        for i,x in enumerate(a,1):
            j=pairs.get(i)
            if i in good:
                xyxy=[round((u+v)/2,6) for u,v in zip(x["xyxy"],b[j-1]["xyxy"])]
                record(i,j,"mean",dict(label=x["label"],xyxy=xyxy))
            elif i in drop:record(i,j,"omit",None)
            elif i in sub:
                assert not j or j==sub[i]
                record(i,sub[i],"select_B",b[sub[i]-1])
            elif i in recode:record(i,j,"relabel",dict(label=recode[i],xyxy=x["xyxy"]))
            else:record(i,j,"select_A" if j else "retain_source",x)
        for j in range(1,len(b)+1):
            if j in used:continue
            if j in extra:record(None,j,"add_B",b[j-1])
            else:record(None,j,"no_addition",None)
        summary.append(dict(id=key,status_B=v["status"],first=len(a),second=len(b),matches=len(pairs),
                averaged=len(good),class_conflicts=conflict,final=len(final),decision=note))
        merged.append(dict(id=key,sha256=row["sha256"],width=row["width"],height=row["height"],
                           source_url=row["source_url"],boxes=final))
    assert seen==set(rules)
    assert sum(x['averaged'] for x in summary)==105
    assert sum(x['class_conflicts'] for x in summary)==14
    assert sum(bool(e['A']) for e in events)==409 and sum(bool(e['B']) for e in events)==316
    return merged,summary,events

def targets(row):
    w,h=row['width'],row['height']
    ratio=SIZE/max(w,h)
    nw,nh=round(w*ratio),round(h*ratio)
    left,top=(SIZE-nw)//2,(SIZE-nh)//2
    sx,sy=nw/w,nh/h
    result=[]
    for box in row["boxes"]:
        x,y,u,v=box["xyxy"]
        result.append([LABELS.index(box['label']), (left+x*sx)/SIZE,(top+y*sy)/SIZE,
                       (left+u*sx)/SIZE,(top+v*sy)/SIZE])
    return result

def build(cache,splits,second_file,out):
    dst=out/'cache'; ss=out/'splits'; ann=out/'review'
    for f in [dst,ss,ann]:f.mkdir(exist_ok=True,parents=True)
    assert cache.resolve()!=dst.resolve() and splits.resolve()!=ss.resolve()
    data=read(cache/'index.json')
    rows=[r for r in data["rows"] if r['partition']=='road_real']
    second={r['item_id']:r for r in read(second_file)['roads']}
    merged,summary,events=reconcile(rows,second)
    write(ann/'road_reviewed.json',merged)
    write(ann/'box_history.json',events)
    with (ann/'decisions.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=summary[0].keys());writer.writeheader();writer.writerows(summary)
    fingerprint=sha(ann/'road_reviewed.json')
    data['review_sha256']=fingerprint
    revised={r['id']:r for r in merged}
    changed=0
    for row in rows:
        assert targets(row)==row['target']
        changed+=int(row["boxes"]!=revised[row['id']]['boxes'])
        row["boxes"]=revised[row['id']]['boxes']
        row["target"]=targets(row)
        row["label_provenance"]="reviewed v3 (see decisions.csv and box_history.json)"
    stats=dict(sha256=fingerprint,images=len(rows),changed=changed,frames={cl:sum(any(b["label"]==cl for b in r["boxes"]) for r in rows) for cl in LABELS},
               boxes=Counter(b["label"] for r in rows for b in r["boxes"]),empty=[r["id"] for r in rows if not r["boxes"]],
               actions=Counter(e["action"] for e in events),reviewed_cases=37)
    write(ann/'audit.json',stats)
    for name in ('cells.npy','distorted.npy'):shutil.copyfile(cache/name,dst/name)
    write(dst/'index.json',data)
    for name in ['base','volume_control','synthetic','full','real','combined']:
        for f in ['0','1','2','3','4','test']:
            file=f'{name}_{f}.json'
            if name in ('real','combined'):
                d=read(splits/file)
                assert set(revised)<=set(d['training_ids'])
                d['configuration']['review_sha256']=fingerprint
                write(ss/file,d)
                if name=='real':
                    base=set(read(splits/f'base_{f}.json')['training_ids'])
                    eq=read(splits/f'volume_control_{f}.json')['training_ids']
                    small=[item for item in eq if item not in base]
                    assert len(small)==len(revised)==73
                    d['training_ids']+=small
                    write(ss/f'mixed_small_{f}.json',d)
            else:shutil.copyfile(splits/file,ss/file)
    shutil.copyfile(splits/'assignment.csv',ss/'assignment.csv')
    design=read(splits/'design.json')
    design['real_addition']=dict(images=len(rows),groups=len({r['group'] for r in rows}),boxes=sum(stats['boxes'].values()),classes=stats['boxes'],images_per_class=stats['frames'])
    design['review_sha256']=fingerprint
    for f,row in design['folds'].items():row['train']['mixed_small']=row['train']['real']+73
    write(ss/'design.json',design)
    print(stats)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for arg in ['cache','splits','second','out']:parser.add_argument('--'+arg,type=Path,required=True)
    a=parser.parse_args()
    build(a.cache,a.splits,a.second,a.out)
