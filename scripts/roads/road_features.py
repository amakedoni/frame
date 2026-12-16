"""Fixed image filters and grouped manifests for the RDD2022 detector."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile
import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

SIZE = 384
GRID = 32
NCHAN = 16
LABELS = ('D00', 'D10', 'D20', 'D40')
K3 = np.ones((3, 3), np.uint8)
K7 = np.ones((7, 7), np.uint8)
K13 = np.ones((13, 13), np.uint8)
STEPS = [(0, 3), (3, 0), (2, 2), (2, -2)]
cv2.setNumThreads(1)


def filters(rgb):
    """16 measurements per cell. All kernels are fixed and have no fitted parameters."""
    x = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    def reduce(a):
        return cv2.resize(a, (GRID, GRID), interpolation=cv2.INTER_AREA)
    bright = cv2.morphologyEx(x, cv2.MORPH_TOPHAT, K7)
    dark = cv2.morphologyEx(x, cv2.MORPH_BLACKHAT, K7)
    c = cv2.cvtColor(reduce(rgb), cv2.COLOR_RGB2YCrCb)
    out = [c[:,:,i] for i in range(3)]
    out += [reduce(bright), reduce(dark), reduce(cv2.dilate(dark,K3)),
            reduce(cv2.morphologyEx(x,cv2.MORPH_BLACKHAT,K13))]
    # A thin dark ridge is darker than both of its sides.
    xx = cv2.copyMakeBorder(x,3,3,3,3,cv2.BORDER_REFLECT_101)
    for dy,dx in STEPS:
        a = xx[3+dy:3+dy+SIZE, 3+dx:3+dx+SIZE]
        b = xx[3-dy:3-dy+SIZE, 3-dx:3-dx+SIZE]
        out.append(reduce(cv2.dilate(cv2.subtract(cv2.min(a,b),x),K3)))
    for dx,dy in [(1,0),(0,1)]:
        out.append(reduce(cv2.convertScaleAbs(cv2.Sobel(x,cv2.CV_16S,dx,dy),alpha=.5)))
    out += [reduce(cv2.dilate(x,K7)), reduce(cv2.erode(x,K7)),
            reduce(cv2.dilate(bright,K3))]
    return np.stack(out,axis=-1)


def letterbox(im):
    w,h=im.size
    ratio = SIZE / max(w,h)
    new_w,new_h=round(w*ratio),round(h*ratio)
    left,top=(SIZE-new_w)//2,(SIZE-new_h)//2
    canvas=Image.new('RGB',(SIZE,SIZE),(114,114,114))
    canvas.paste(im.convert('RGB').resize((new_w,new_h),Image.Resampling.BILINEAR),(left,top))
    return canvas, (new_w,new_h,left,top)


def convert(pair):
    row,raw=pair
    with Image.open(BytesIO(raw)) as im:
        if im.size != (row['width'],row['height']):
            raise ValueError(row['id'])
        img,(nw,nh,dx,dy)=letterbox(im)
    targets=[]
    for box in row['boxes']:
        x,y,u,v=box['xyxy']
        assert 0<=x<u<=row['width'] and 0<=y<v<=row['height']
        sx,sy=nw/row['width'],nh/row['height']
        targets.append([LABELS.index(box['label']), (dx+x*sx)/SIZE,(dy+y*sy)/SIZE,
                        (dx+u*sx)/SIZE,(dy+v*sy)/SIZE])
    row['target']=targets
    result=[filters(np.asarray(img))]
    if row['partition'] in ('road_us_test','road_ec_test'):
        result.extend([filters(np.asarray(ImageEnhance.Brightness(img).enhance(.65))),
                       filters(np.asarray(img.filter(ImageFilter.GaussianBlur(1.5))))])
    return result


def sha(path):
    with path.open('rb') as stream:
        return file_digest(stream,'sha256').hexdigest()


def build(data, full, cache, workers, splits):
    cache.mkdir(parents=True,exist_ok=True)
    t0=perf_counter()
    records=[]
    sources=[]
    seen=set()
    with ZipFile(data) as z, ZipFile(full) as more:
        for name in ['road_base','road_real','road_full','road_synthetic','road_test']:
            source=more if name=='road_full' else z
            for line in source.read(f'data/{name}.jsonl').splitlines():
                row=json.loads(line)
                if row['id'] in seen:
                    assert name=='road_full'
                    continue
                seen.add(row['id'])
                row['partition']=name
                records.append(row)
                sources.append(source)
        from us_split import assign
        archives = [sha(data), sha(full)]
        assign(records, splits, archives)
        records, sources = zip(*[(r,source) for r,source in zip(records,sources) if r['partition']!='excluded'])
        print(f'{len(records)} images, {workers} workers',flush=True)
        array=np.empty((len(records),GRID,GRID,NCHAN),np.uint8)
        noisy={}
        with ThreadPoolExecutor(workers) as pool:
            for start in range(0,len(records),128):
                pairs=[(row,sources[k].read(row['image'])) for k,row in
                       enumerate(records[start:start+128],start)]
                for k,views in enumerate(pool.map(convert,pairs),start):
                    array[k]=views[0]
                    if len(views)>1:
                        noisy[k]=np.stack(views[1:])
                if start%1024==0:
                    print(f'{k+1}/{len(records)} ({perf_counter()-t0:.1f} s)',flush=True)
    np.save(cache/'cells.npy',array)
    np.save(cache/'distorted.npy',np.stack(list(noisy.values())))
    manifest={'size':SIZE,'grid':GRID,'channels':NCHAN,'archives':archives,
              'distorted':list(noisy),'rows':records,'seconds':perf_counter()-t0}
    (cache/'index.json').write_text(json.dumps(manifest),encoding='utf8')
    print(f'Finished in {perf_counter()-t0:.1f} s',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',required=True,type=Path)
    p.add_argument('--full',required=True,type=Path)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--workers',type=int,default=5)
    p.add_argument('--splits',type=Path,default=Path(__file__).resolve().parent/'splits')
    args=p.parse_args()
    build(args.data,args.full,args.cache,args.workers,args.splits)
