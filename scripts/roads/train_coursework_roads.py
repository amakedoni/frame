"""AP calculation from the previous road experiment, kept unchanged."""
import numpy as np
import torch
from torchvision.ops import box_iou
from ultralytics.utils.metrics import ap_per_class
from road_features import LABELS as CLASSES

IOU = np.linspace(.50,.95,10)


def summarize_ap(rows, predictions):
    truth_labels = []
    confidence, predicted_class, matches = [], [], []
    for row,(boxes, scores, classes) in zip(rows,predictions):
        target = torch.tensor(row['target'],dtype=torch.float32).reshape(-1,5)
        truth = target[:,0].numpy().astype(int)
        truth_labels.extend(truth)
        scores_np, classes_np = scores.numpy(), classes.numpy()
        confidence.extend(scores_np)
        predicted_class.extend(classes_np)
        match = np.zeros((len(classes),len(IOU)),dtype=bool)
        if len(classes) and len(truth):
            overlaps = box_iou(boxes,target[:,1:]).numpy()
            overlaps *= (classes_np[:,None]==truth[None,:])
            candidates = np.flatnonzero(overlaps.max(axis=1)>=IOU[0])
            for column,threshold in enumerate(IOU):
                taken = set()
                for prediction in candidates:
                    options = np.flatnonzero(overlaps[prediction]>=threshold)
                    options = [idx for idx in options if idx not in taken]
                    if options:
                        best = max(options,key=lambda j:overlaps[prediction,j])
                        taken.add(best)
                        match[prediction,column]=True
        matches.extend(match)
    stats = ap_per_class(np.asarray(matches,dtype=bool).reshape(-1,len(IOU)),
                         np.asarray(confidence),np.asarray(predicted_class),np.asarray(truth_labels))
    ap, classes = stats[5:7]
    if not len(classes):
        raise ValueError('Validation split contains no target damage classes')
    return {'map50':float(ap[:,0].mean()),'map50_95':float(ap.mean()),
            'classes':{CLASSES[c]:{'ap50':float(a[0]),'ap50_95':float(a.mean()),
                                  'objects':truth_labels.count(c)}
                       for c,a in zip(classes,ap)},'images':len(rows)}
