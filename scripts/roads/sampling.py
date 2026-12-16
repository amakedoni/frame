from collections import Counter
import numpy as np
from road_features import LABELS as CLASSES

def count_boxes(row):
    counts = Counter(box['label'] for box in row['boxes'])
    return [counts[label] for label in CLASSES]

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
