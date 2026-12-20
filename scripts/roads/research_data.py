"""Prepare and audit the unchanged split manifests and image-to-feature transform."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import file_digest
from io import BytesIO
import ctypes
import json
import os
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

LABELS = ('D00', 'D10', 'D20', 'D40')
ARMS = ('base', 'real', 'volume_control', 'combined', 'synthetic', 'full')
TESTS = ('road_us_test', 'road_ec_test')
SEED = 42
cv2.setNumThreads(1)


def sha(path):
    with Path(path).open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def save(path, data):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    temp.replace(path)

class Dataset:
    def __init__(self, dataset, splits):
        self.dataset, self.splits = Path(dataset), Path(splits)
        self.index = read(self.dataset/'index.json')
        self.rows = {r['id']:r for r in self.index['rows']}
        assert len(self.index['rows']) == len(self.rows)

    def split(self, arm, fold):
        path = self.splits/f'{arm}_{fold}.json'
        meta = read(path)
        tr,va,ext = (meta[k] for k in ('training_ids','validation_ids','external_ids'))
        q = meta['configuration']
        assert q['archive_sha256'] == self.index['inputs']['archives']
        if arm in ('real','combined'):
            assert q['review_sha256'] == self.index['inputs']['review']
        assert len(set(tr)) == len(tr) and len(set(va)) == len(va)
        assert set(tr).isdisjoint(va) and set(tr).isdisjoint(ext) and set(va).isdisjoint(ext)
        groups = lambda ids: {self.rows[i]['group'] for i in ids}
        pixels = lambda ids: {self.rows[i]['pixels'] for i in ids}
        assert groups(tr).isdisjoint(groups(va)|groups(ext))
        assert pixels(tr).isdisjoint(pixels(va)|pixels(ext))
        train_set = set(tr)
        assert all(self.rows[i]['partition'] not in (*TESTS,'excluded') for i in tr)
        assert all(self.rows[i].get('parent') in train_set for i in tr
                   if self.rows[i]['partition']=='road_synthetic')
        if fold == 'test':
            assert len(va)==950 and len(set(ext))==len(ext)==120
            assert all(self.rows[i]['partition']==TESTS[0] for i in va)
            assert all(self.rows[i]['partition']==TESTS[1] for i in ext)
        else:
            assert len(va)==600 and not ext
            assert all(self.rows[i]['partition']=='road_base' and self.rows[i]['fold']==int(fold) for i in va)
            assert not ({self.rows[i]['group'] for i in tr} & self.test_groups)
            assert not ({self.rows[i]['pixels'] for i in tr} & self.test_pixels)
        return tr,va,ext,sha(path)

    @property
    def test_groups(self):
        return {r['group'] for r in self.rows.values() if r['partition'] in TESTS}

    @property
    def test_pixels(self):
        return {r['pixels'] for r in self.rows.values() if r['partition'] in TESTS}

    def image(self, row):
        raw = (self.dataset/'images'/row['file']).read_bytes()
        with Image.open(BytesIO(raw)) as im:
            assert im.size==(row['width'],row['height']),row['id']
            rgb = im.convert('RGB')
        return rgb

"""Archive extraction for the exact published split rule and reviewed annotations."""
import csv
from contextlib import ExitStack
from hashlib import sha256
from types import SimpleNamespace
from zipfile import ZipFile


def write_json(path, obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8',newline='\r\n')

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


def count_boxes(row):
    counts = Counter(box['label'] for box in row['boxes'])
    return [counts[label] for label in LABELS]


def volume_sample(base, synthetic, added, real, seed):
    rng = np.random.default_rng(seed)
    candidates = [i for _,i in synthetic]
    order = rng.permutation(len(candidates))
    candidates = np.asarray(candidates)[order]
    counts = np.asarray([count_boxes(base.rows[i]) for i in candidates])
    available = np.ones(len(candidates),dtype=bool)
    is_augmentation = np.asarray([base.rows[i]['method']=='global_augmentation' for i in candidates])
    desired_aug = round(len(real)*float(is_augmentation.mean()))
    methods = np.asarray([True]*desired_aug + [False]*(len(real)-desired_aug))
    rng.shuffle(methods)
    picked = []
    for (_,index),augmentation in zip(real,methods):
        goal = np.asarray(count_boxes(added.rows[index]))
        distance = np.abs(counts-goal).sum(axis=1)*2 + (is_augmentation!=augmentation)
        distance[~available] = np.iinfo(distance.dtype).max
        selected = np.argmin(distance)
        available[selected] = False
        picked.append(('base',int(candidates[selected])))
    return picked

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
    assert [len(g) for g in [base,extra,H,U,E]] == [3000,853,73,950,120]
    assert len(S) + len(excluded) == 4805
    if len(archives) == 2:
        assert (len(S), len(excluded)) == (3821, 984)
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

def prepare_archives(first, full, reviewed_path, data_dir, splits):
    """Apply reviewed boxes before sampling the equal-size synthetic control."""
    started=perf_counter()
    first,full,reviewed_path,data_dir,splits=map(Path,(first,full,reviewed_path,data_dir,splits))
    archives=[sha(first),sha(full)]
    identity=dict(archives=archives, review=sha(reviewed_path))
    index=data_dir/'index.json'
    if index.exists():
        saved=read(index)
        assert saved['inputs']==identity, 'Use a fresh output directory for changed archives'
        dataset=Dataset(data_dir,splits)
        for arm in ARMS:
            for fold in range(5):
                dataset.split(arm,fold)
        return dataset
    (data_dir/'images').mkdir(parents=True,exist_ok=True)
    records,sources=[],[]
    seen=set()
    with ExitStack() as stack:
        z=stack.enter_context(ZipFile(first))
        extra=stack.enter_context(ZipFile(full))
        for name in ('road_base','road_real','road_full','road_synthetic','road_test'):
            archive=extra if name=='road_full' else z
            for line in archive.read(f'data/{name}.jsonl').splitlines():
                row=json.loads(line)
                if row['id'] in seen:
                    assert name=='road_full'
                    continue
                seen.add(row['id'])
                row['partition']=name
                records.append(row)
                sources.append(archive)
        revisions={row['id']:row for row in read(reviewed_path)}
        manual=[r for r in records if r['partition']=='road_real']
        assert set(revisions)=={row['id'] for row in manual}
        for row in manual:
            other=revisions[row['id']]
            assert row['sha256']==other['sha256']
            assert (row['width'],row['height'])==(other['width'],other['height'])
            row['boxes']=other['boxes']
        assign(records,splits,archives)
        for fold in (*range(5),'test'):
            for arm in ('real','combined'):
                path=splits/f'{arm}_{fold}.json'
                manifest=read(path)
                assert set(revisions)<=set(manifest['training_ids'])
                manifest['configuration']['review_sha256']=identity['review']
                path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf8',newline='\n')

        def unpack(task):
            row,raw=task
            tag = row['id']
            assert Path(tag).name==tag and tag.replace('-','').replace('_','').isalnum()
            with Image.open(BytesIO(raw)) as im:
                assert im.size==(row['width'],row['height'])
                rgb=im.convert('RGB')
                row['pixels']=sha256(f'{im.size}'.encode()+rgb.tobytes()).hexdigest()
                if im.format!='JPEG' or im.getexif().get(274,1)!=1:
                    row['file']=f'{tag}.png'
                    rgb.save(data_dir/'images'/row['file'])
                else:
                    row['file']=f'{tag}.jpg'
                    (data_dir/'images'/row['file']).write_bytes(raw)
            return row

        allowed=[(r,a) for r,a in zip(records,sources) if r['partition']!='excluded']
        output=[]
        with ThreadPoolExecutor(max_workers=6) as pool:
            for offset in range(0,len(allowed),128):
                pairs=[(row,archive.read(row['image'])) for row,archive in allowed[offset:offset+128]]
                output.extend(pool.map(unpack,pairs))
    save(index,dict(inputs=identity,rows=output,review=count(manual),design=read(splits/'design.json')))
    save(data_dir/'preparation.json',dict(images=len(output),wall_seconds=perf_counter()-started))
    return Dataset(data_dir,splits)

@dataclass(frozen=True)
class Geometry:
    size: int
    grid: int
    kernels: str = 'fixed'
    detail: bool = False

    def preprocess(self, im):
        w, h = im.size
        ratio = self.size / max(w, h)
        nw, nh = round(w * ratio), round(h * ratio)
        dx, dy = (self.size - nw) // 2, (self.size - nh) // 2
        img = Image.new('RGB', (self.size, self.size), (114, 114, 114))
        img.paste(im.convert('RGB').resize((nw, nh), Image.Resampling.BILINEAR), (dx, dy))
        return img, (nw / w, nh / h, dx, dy)

    def coordinates(self, row, transformed=False):
        w, h = row['width'], row['height']
        ratio = self.size / max(w, h)
        nw, nh = round(w * ratio), round(h * ratio)
        dx, dy = (self.size - nw) // 2, (self.size - nh) // 2
        out = []
        largest_error = 0.
        for box in row['boxes']:
            x, y, u, v = box['xyxy']
            assert 0 <= x < u <= w and 0 <= y < v <= h, row['id']
            t = ((dx + x * (nw / w))/self.size, (dy + y * (nh / h))/self.size,
                 (dx + u * (nw / w))/self.size, (dy + v * (nh / h))/self.size)
            orig = ((t[0]*self.size-dx)/(nw/w), (t[1]*self.size-dy)/(nh/h),
                    (t[2]*self.size-dx)/(nw/w), (t[3]*self.size-dy)/(nh/h))
            largest_error = max(largest_error,max(abs(a-b) for a,b in zip(orig,(x,y,u,v))))
            out.append((LABELS.index(box['label']),*t))
        if transformed:
            return out, largest_error
        return out

    def features(self, rgb):
        factor = self.size / 384 if self.kernels == 'scaled' else 1.
        odd = lambda n: max(1, round((n*factor-1)/2)*2+1)
        k3,k7,k13 = (np.ones((odd(n),odd(n)),np.uint8) for n in (3,7,13))
        r = max(1,round(3*factor))
        d = max(1,round(2*factor))
        x = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

        def reduce(a):
            return cv2.resize(a, (self.grid,self.grid), interpolation=cv2.INTER_AREA)

        bright = cv2.morphologyEx(x, cv2.MORPH_TOPHAT, k7)
        dark = cv2.morphologyEx(x, cv2.MORPH_BLACKHAT, k7)
        chroma = cv2.cvtColor(reduce(rgb), cv2.COLOR_RGB2YCrCb)
        out = [chroma[:,:,i] for i in range(3)]
        out += [reduce(bright),reduce(dark),reduce(cv2.dilate(dark,k3)),
                reduce(cv2.morphologyEx(x,cv2.MORPH_BLACKHAT,k13))]
        padded = cv2.copyMakeBorder(x,r,r,r,r,cv2.BORDER_REFLECT_101)
        for dy,dx in ((0,r),(r,0),(d,d),(d,-d)):
            a = padded[r+dy:r+dy+self.size,r+dx:r+dx+self.size]
            b = padded[r-dy:r-dy+self.size,r-dx:r-dx+self.size]
            out.append(reduce(cv2.dilate(cv2.subtract(cv2.min(a,b),x),k3)))
        for dx,dy in ((1,0),(0,1)):
            out.append(reduce(cv2.convertScaleAbs(cv2.Sobel(x,cv2.CV_16S,dx,dy),alpha=.5)))
        out += [reduce(cv2.dilate(x,k7)), reduce(cv2.erode(x,k7)), reduce(cv2.dilate(bright,k3))]
        if self.detail:
            detail=cv2.resize(x,(self.grid*2,self.grid*2),interpolation=cv2.INTER_AREA)
            out.extend(detail[dy::2,dx::2] for dy,dx in ((0,0),(0,1),(1,0),(1,1)))
        return np.stack(out,axis=-1)

class CellCache:
    """uint8 storage, with provenance and validation-only preparation during tuning."""
    def __init__(self, data, geometry, cache_dir, ids, modes=('clean',), workers=8, legacy_cache=None):
        self.geometry = geometry
        self.channels=16+4*geometry.detail
        ids = sorted(set(ids))
        self.ids = {r:i for i,r in enumerate(ids)}
        self.rows = [{**data.rows[i],'target':geometry.coordinates(data.rows[i])} for i in ids]
        self.modes = modes
        t0 = perf_counter()
        if legacy_cache and geometry == Geometry(384,32) and modes==('clean',):
            old = read(Path(legacy_cache)/'index.json')
            old_ids = {row['id']:i for i,row in enumerate(old['rows'])}
            assert old['archives']==data.index['inputs']['archives']
            assert old['review_sha256']==data.index['inputs']['review']
            assert all(old['rows'][old_ids[row['id']]]['target']==[list(t) for t in row['target']]
                       for row in self.rows)
            self.x = np.load(Path(legacy_cache)/'cells.npy',mmap_mode='r')
            self.offsets = np.array([old_ids[i] for i in ids])
            self.path = str(legacy_cache)
        else:
            from hashlib import sha256
            config={k:v for k,v in geometry.__dict__.items() if k!='detail' or v}
            key = dict(geometry=config, ids=ids, modes=list(modes),
                       provenance=data.index['inputs'], index_sha256=sha(data.dataset/'index.json'))
            digest=sha256(json.dumps(key,sort_keys=True).encode()).hexdigest()[:14]
            folder=Path(cache_dir)/f'{geometry.size}_{geometry.grid}_{geometry.kernels}_{digest}'
            folder.mkdir(exist_ok=True,parents=True)
            shape=(len(ids),geometry.grid,geometry.grid,self.channels)
            paths = [folder/f'{mode}.npy' for mode in modes]
            if not (folder/'complete.json').exists():
                tiles=[np.lib.format.open_memmap(path,mode='w+',dtype='uint8',shape=shape) for path in paths]

                def calc(row):
                    im,_=geometry.preprocess(data.image(row))
                    pictures={'clean':im}
                    if 'dark' in modes:
                        pictures['dark']=ImageEnhance.Brightness(im).enhance(.65)
                    if 'blur' in modes:
                        pictures['blur']=im.filter(ImageFilter.GaussianBlur(1.5))
                    return [geometry.features(np.asarray(pictures[m])) for m in modes]

                with ThreadPoolExecutor(max_workers=workers) as pool:
                    for i,arrs in enumerate(pool.map(calc,self.rows)):
                        for tile,img in zip(tiles,arrs):
                            tile[i] = img
                for tile in tiles:
                    tile.flush()
                save(folder/'complete.json', {'key':key,'seconds':perf_counter()-t0})
            self.x = np.load(paths[0],mmap_mode='r')
            self.other = {mode:np.load(path,mmap_mode='r') for mode,path in zip(modes[1:],paths[1:])}
            self.offsets = np.arange(len(ids))
            self.path = str(folder)
        self.seconds = perf_counter()-t0

    def lookup(self, ids):
        return np.array([self.ids[k] for k in ids],dtype=int)

    def features(self, indexes, mode='clean'):
        source = self.x if mode=='clean' else self.other[mode]
        return source[self.offsets[indexes]]


class Vram:
    """Read the process-specific WDDM dedicated-memory counter in bytes."""
    def __init__(self):
        self.query,self.counter=ctypes.c_void_p(),ctypes.c_void_p()
        self.api=ctypes.windll.pdh
        self.pid=f'pid_{os.getpid()}_'
        self.ok=self.api.PdhOpenQueryW(None,0,ctypes.byref(self.query))==0
        if self.ok:
            self.ok=self.api.PdhAddEnglishCounterW(self.query,
                        r'\GPU Process Memory(*)\Dedicated Usage',0,ctypes.byref(self.counter))==0

    def bytes(self):
        if not self.ok or self.api.PdhCollectQueryData(self.query)!=0:
            return None
        size,count=ctypes.c_ulong(),ctypes.c_ulong()
        fmt=0x400
        status=self.api.PdhGetFormattedCounterArrayW(self.counter,fmt,ctypes.byref(size),ctypes.byref(count),None)
        if (status & 0xFFFFFFFF)!=0x800007D2 or not size.value:
            return None
        buf=ctypes.create_string_buffer(size.value)
        if self.api.PdhGetFormattedCounterArrayW(self.counter,fmt,ctypes.byref(size),ctypes.byref(count),buf)!=0:
            return None

        class Item(ctypes.Structure):
            _fields_=[('name',ctypes.c_wchar_p),('status',ctypes.c_ulong),('value',ctypes.c_longlong)]

        values=[x.value for x in (Item*count.value).from_buffer(buf)
                if x.name and x.name.lower().startswith(self.pid) and x.status in (0,1)]
        return sum(values) if values else None


def prepare_coursework(inputs, runs, root, work, expected):
    first = inputs / 'data/Датасеты_итог_Македонский_Гурцев.zip'
    full = inputs / 'data/Полные_исходные_выборки.zip'
    reviewed = runs / 'eda/roads/road_reviewed.json'
    if not reviewed.is_file():
        reviewed = root / 'results/roads/annotation/road_reviewed.json'
    assert sha(reviewed) == expected['review'], 'Сначала повторите дорожный EDA с актуальной разметкой'
    dataset = prepare_archives(first, full, reviewed, work / 'dataset', work / 'splits')
    assert dataset.index['inputs'] == expected
    return dataset
