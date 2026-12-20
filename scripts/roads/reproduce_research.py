"""Run the road study directly from the training notebook's tagged code cells."""
import argparse
import json
import os
import sys
from pathlib import Path
from types import ModuleType


ROOT=Path(__file__).resolve().parents[2]


def notebook_scope():
    path=ROOT/'notebooks/roads/03_training.ipynb'
    book=json.loads(path.read_bytes())
    module=ModuleType('frame_road_notebook')
    sys.modules[module.__name__]=module
    if str(ROOT) not in sys.path:
        sys.path.insert(0,str(ROOT))
    scope=vars(module)
    scope['repeat']=True
    for i,cell in enumerate(book['cells'],1):
        if 'research-definitions' in cell.get('metadata',{}).get('tags',[]):
            definitions=''.join(cell['source']).split('\n\n# Вывод для защиты\n',1)[0]
            exec(compile(definitions,f'{path.name} cell {i}','exec'),scope)
    return scope


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','fold','cv','final'))
    parser.add_argument('--inputs',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--arm',default='base')
    parser.add_argument('--fold',type=int,choices=range(1,6),default=1)
    args=parser.parse_args()
    os.environ.setdefault('YOLO_CONFIG_DIR',str(args.out.resolve()/'ultralytics'))
    os.environ.setdefault('YOLO_AUTOINSTALL','false')
    if str(ROOT) not in sys.path:
        sys.path.insert(0,str(ROOT))
    from scripts.roads.research_data import ARMS, prepare_archives, read

    product=read(ROOT/'results/roads/research/model.json')
    data=prepare_archives(
        args.inputs/'data/Датасеты_итог_Македонский_Гурцев.zip',
        args.inputs/'data/Полные_исходные_выборки.zip',
        ROOT/'results/roads/annotation/road_reviewed.json',
        args.out/'dataset',args.out/'splits',
    )
    assert data.index['inputs']==product['data']
    for arm in ARMS:
        for fold in range(5):
            data.split(arm,fold)
    if args.stage=='prepare':
        print(f'{len(data.rows)} images, 30 verified CV manifests')
        return
    core=notebook_scope()
    settings=core['Settings'](**product['settings'])
    core['torch'].set_num_threads(2)
    device,name=core['hardware']()
    if args.stage=='cv':
        core['run_series'](data,settings,args.out/'results',args.out/'cache',device,name)
    elif args.stage=='final':
        core['run_final'](data,settings,args.out/'results',args.out/'cache',device,name)
    else:
        fold=args.fold-1
        tr,va,_,_=data.split(args.arm,fold)
        core_train=data.split('base',fold)[0]
        geometry=core['Geometry'](settings.size,settings.grid,settings.kernels,settings.detail)
        cache=core['CellCache'](data,geometry,args.out/'cache',tr+va+core_train)
        core['train'](data,cache,settings,args.arm,fold,device,name,args.out/'results')


if __name__=='__main__':
    main()
