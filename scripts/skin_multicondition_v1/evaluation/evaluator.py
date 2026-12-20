"""COCO AP plus score-ordered matching and validation-only operating points.

AP uses pycocotools accumulation directly at the requested cap, never its hardcoded
100-detection summary for a dense experiment. Canonical IDs 0..7 map to COCO 1..8.
One prediction record is mandatory per image, including empty predictions.
"""
import argparse
import contextlib
import copy
import io
from collections import defaultdict

import numpy as np

from ..common import DATA, LABELS, GROUPS, read_json, read_jsonl, write_json, sha

EVALUATOR_VERSION = 'skin_common_v1.0'


def iou(a, b):
    a, b = np.asarray(a,float).reshape(-1,4), np.asarray(b,float).reshape(-1,4)
    lo = np.maximum(a[:,None,:2], b[None,:,:2])
    hi = np.minimum(a[:,None,2:], b[None,:,2:])
    inter = np.maximum(hi-lo,0).prod(2)
    union = (a[:,2:]-a[:,:2]).prod(1)[:,None]+(b[:,2:]-b[:,:2]).prod(1)[None,:]-inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union>0)


def inverse_letterbox(boxes, scale, padding_xy, image_size):
    out = np.asarray(boxes,float).reshape(-1,4).copy()
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('positive scale required')
    out -= np.array([*padding_xy,*padding_xy])
    out /= scale
    w,h = image_size
    return np.clip(out,[0,0,0,0],[w,h,w,h])


def validate_predictions(coco, records, cap=500):
    expected = {i['id']:i for i in coco['images']}
    seen, out = set(), []
    for record in records:
        image_id = record['image_id']
        if image_id not in expected or image_id in seen:
            raise ValueError('unknown or repeated prediction image_id')
        seen.add(image_id)
        im = expected[image_id]
        if record.get('image_size') != [im['width'], im['height']]:
            raise ValueError('prediction image size mismatch')
        boxes = record['predictions']
        if len(boxes) > cap:
            raise ValueError('adapter exceeded frozen global image cap')
        for p in boxes:
            cid = p['class_id']
            if type(cid) is not int or cid not in range(8) or p['label'] != LABELS[cid]:
                raise ValueError('canonical class mapping mismatch')
            b = np.asarray(p['bbox_xyxy'], float)
            s = p['detector_score']
            if b.shape!=(4,) or not np.isfinite(b).all() or not np.isfinite(s) or not 0<=s<=1:
                raise ValueError('non-finite box or score')
            if not (0<=b[0]<b[2]<=im['width']+1e-3 and 0<=b[1]<b[3]<=im['height']+1e-3):
                raise ValueError(f'invalid original-image box image_id={image_id}: {b.tolist()} size={im["width"]}x{im["height"]}')
            out.append(dict(image_id=image_id,category_id=cid+1,bbox=[float(b[0]),float(b[1]),float(b[2]-b[0]),float(b[3]-b[1])],score=float(s)))
    if seen != set(expected):
        raise ValueError(f'missing image prediction records: {set(expected)-seen}')
    return out


def mean_valid(array):
    a = np.asarray(array)
    a = a[a>=0]
    return float(a.mean()) if a.size else None


def coco_metrics(coco, results, cap):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = copy.deepcopy(coco)
        gt.createIndex()
        if results:
            dt = gt.loadRes(copy.deepcopy(results))
        else:
            dt = COCO()
            dt.dataset = dict(images=copy.deepcopy(coco['images']),categories=copy.deepcopy(coco['categories']),annotations=[])
            dt.createIndex()
        ev = COCOeval(gt,dt,'bbox')
        ev.params.catIds = list(range(1,9))
        ev.params.imgIds = sorted(i['id'] for i in coco['images'])
        ev.params.maxDets = [1,10,cap]
        ev.evaluate()
        ev.accumulate()
    precision = ev.eval['precision'] # IoU, recall, class, area, maxDets
    per_class = {LABELS[k]:{'AP50_95':mean_valid(precision[:,:,k,0,2]),
                           'AP50':mean_valid(precision[0,:,k,0,2])} for k in range(8)}
    return dict(cap=cap, AP50_95=mean_valid(precision[:,:,:,0,2]), AP50=mean_valid(precision[0,:,:,0,2]),
                per_class=per_class, size_AP_original_pixels={name:mean_valid(precision[:,:,:,a,2])
                    for a,name in enumerate(['all','small_lt32sq','medium_32sq_96sq','large_ge96sq'])},
                engine='pycocotools.COCOeval; precision tensor at explicit maxDets index')


def matched_events(coco, records, class_id=None, thresholds=None):
    """Greedy descending-score one-to-one IoU .5. No ignored target regions."""
    gt_by_image = defaultdict(list)
    for a in coco['annotations']:
        if class_id is None or a['category_id']==class_id+1:
            x,y,w,h = a['bbox']
            gt_by_image[a['image_id']].append({'box':[x,y,x+w,y+h],'class_id':a['category_id']-1})
    events, confusion = [], np.zeros((9,9),int)
    for r in records:
        gt = gt_by_image[r['image_id']]
        pred = [p for p in r['predictions'] if (class_id is None or p['class_id']==class_id)
                and (thresholds is None or p['detector_score']>=thresholds[p['class_id']])]
        pred.sort(key=lambda p:p['detector_score'],reverse=True)
        overlaps = iou([p['bbox_xyxy'] for p in pred], [g['box'] for g in gt])
        used = set()
        for i,p in enumerate(pred):
            candidates = [j for j in range(len(gt)) if j not in used and overlaps[i,j]>=.5]
            j = max(candidates,key=lambda j:overlaps[i,j]) if candidates else None
            if j is not None:
                used.add(j)
                confusion[gt[j]['class_id'],p['class_id']] += 1
            else:
                confusion[8,p['class_id']] += 1
            events.append((float(p['detector_score']),int(j is not None)))
        for j,g in enumerate(gt):
            if j not in used:
                confusion[g['class_id'],8] += 1
    n_gt = sum(len(g) for g in gt_by_image.values())
    return events, n_gt, confusion


def fit_thresholds(coco, records, split):
    if split != 'val':
        raise ValueError('threshold selection is allowed on val only')
    thresholds = []
    for k in range(8):
        events,n,_ = matched_events(coco,records,k)
        events.sort(reverse=True)
        # No evidence: abstain with threshold=1, never borrow a class threshold.
        best, chosen, tp, count = -1., 1., 0, 0
        grouped = defaultdict(list)
        for score,hit in events:
            grouped[score].append(hit)
        for score in sorted(set(grouped)|{1.}, reverse=True):
            tp += sum(grouped[score])
            count += len(grouped[score])
            f1 = 2*tp/(n+count) if n+count else 0.
            if n and f1 > best:
                best,chosen = f1,score
        thresholds.append(chosen)
    return thresholds


def evaluate(coco, records, thresholds=None, cap=500):
    results = validate_predictions(coco,records,cap)
    dense = coco_metrics(coco,results,cap)
    standard = coco_metrics(coco,results,100)
    thresholds = [0.25]*8 if thresholds is None else thresholds
    if len(thresholds)!=8 or any(not np.isfinite(t) or not 0<=t<=1 for t in thresholds):
        raise ValueError('eight finite thresholds in [0,1] required')
    class_stats = {}
    total_fp = 0
    for k,name in enumerate(LABELS):
        events,n,_ = matched_events(coco,records,k,thresholds)
        tp = sum(t for _,t in events)
        fp,fn = len(events)-tp,n-tp
        total_fp += fp
        class_stats[name] = dict(dense['per_class'][name], gt=n,
            images_with_gt=len({a['image_id'] for a in coco['annotations'] if a['category_id']==k+1}),
            threshold=thresholds[k], TP=tp,FP=fp,FN=fn,
            precision=tp/(tp+fp) if tp+fp else (0. if n else None),
            recall=tp/n if n else None, F1=2*tp/(2*tp+fp+fn) if n else None)
    _,_,cm = matched_events(coco,records,None,thresholds)
    cm = cm.astype(object)
    cm[8,8] = None
    groups = {}
    for group,ids in GROUPS.items():
        group_stats = [class_stats[LABELS[k]] for k in ids]
        groups[group] = {metric:float(np.mean([c[metric] for c in group_stats if c[metric] is not None]))
                        if any(c[metric] is not None for c in group_stats) else None
                        for metric in ('AP50_95','recall','F1')}
    f1s=[s['F1'] for s in class_stats.values() if s['F1'] is not None]
    return dict(evaluator_version=EVALUATOR_VERSION, AP_primary=dense['AP50_95'], dense=dense,
                coco_maxDets100=standard, per_class=class_stats, groups=groups,
                FP_per_image=total_fp/len(coco['images']) if coco['images'] else None,
                confusion={'rows':'ground_truth','columns':'prediction','labels':LABELS+['background'],'matrix':cm.tolist(),
                           'matching':'class-agnostic score-ordered IoU>=0.5; not specificity'},
                macro_F1=float(np.mean(f1s)) if f1s else None)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split',choices=['train','val','test'],default='val')
    p.add_argument('--pred',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--fit-thresholds',action='store_true')
    p.add_argument('--thresholds')
    p.add_argument('--frozen-bundle',help='Required for historical test; must match pred and thresholds hashes')
    a=p.parse_args()
    coco=read_json(DATA/'coco'/f'{a.split}.json')
    records=read_jsonl(a.pred)
    if a.split=='test':
        if not a.frozen_bundle or not a.thresholds or a.fit_thresholds:
            raise ValueError('test requires frozen bundle and fixed thresholds')
        frozen=read_json(a.frozen_bundle)
        assert frozen['thresholds_sha256']==sha(a.thresholds)
        assert frozen['predictions_sha256']==sha(a.pred)
    if a.fit_thresholds and a.thresholds:
        raise ValueError('choose fit or fixed thresholds')
    validate_predictions(coco,records)
    thresholds=fit_thresholds(coco,records,a.split) if a.fit_thresholds else read_json(a.thresholds)['thresholds'] if a.thresholds else None
    report=evaluate(coco,records,thresholds)
    report.update(split=a.split,predictions_sha256=sha(a.pred),thresholds=thresholds)
    write_json(a.out,report)


if __name__=='__main__':
    main()
