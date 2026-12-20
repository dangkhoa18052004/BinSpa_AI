"""Predeclared tiny diagnostics; primary gate keeps the historical tiny recall.

Tiny=sqrt(bbox area)*1280/long_side<8. Precision uses tiny matched GT TPs
and unmatched predictions whose predicted normalized size is tiny. Tiny AP is
COCOeval with boxes scaled per image to1280 long-side and area range[0,64).
Neither diagnostic is used to fit thresholds or change the decision gates.
"""
import contextlib
import copy
import io
import numpy as np
from .common import *
from scripts.skin_multicondition_v1.error_analysis import size_bin
from scripts.skin_multicondition_v1.evaluation.evaluator import validate_predictions,mean_valid

def tiny_ap(coco,records):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    results=validate_predictions(coco,records,500);co=copy.deepcopy(coco)
    scales={im['id']:1280/max(im['width'],im['height']) for im in co['images']}
    for im in co['images']:im.update(width=im['width']*scales[im['id']],height=im['height']*scales[im['id']])
    for a in co['annotations']:
        s=scales[a['image_id']];a['bbox']=[x*s for x in a['bbox']];a['area']=a['bbox'][2]*a['bbox'][3]
    for p in results:p['bbox']=[x*scales[p['image_id']] for x in p['bbox']]
    with contextlib.redirect_stdout(io.StringIO()):
        gt=COCO();gt.dataset=co;gt.createIndex()
        if results:dt=gt.loadRes(results)
        else:
            dt=COCO();dt.dataset=dict(images=co['images'],categories=co['categories'],annotations=[]);dt.createIndex()
        ev=COCOeval(gt,dt,'bbox');ev.params.catIds=list(range(1,9));ev.params.imgIds=sorted(scales)
        ev.params.maxDets=[1,10,500];ev.params.areaRng=[[0.,float(np.nextafter(64.,0.))]];ev.params.areaRngLbl=['tiny1280_lt8']
        ev.evaluate();ev.accumulate()
    p=ev.eval['precision']
    return dict(AP50=mean_valid(p[0,:,:,0,2]),AP50_95=mean_valid(p[:,:,:,0,2]),GT=sum(a['area']<64 for a in co['annotations']),
        definition='custom normalized-area COCO AP:1280 long-side,sqrtbboxarea<8;not standard COCOsmall;pre-operating-threshold top500')

def operating_tiny(cache,thresholds,ids):
    ids=set(ids);tp=fp=0;records={r['image_id']:r for r in cache.records}
    for e in cache.events:
        iid=e['image_id']
        if iid not in ids or e['score']<thresholds[iid][e['cls']]:continue
        if e['TP'] and e['size']=='lt8px':tp+=1
        elif not e['TP']:
            pred=records[iid]['predictions'][e['prediction_index']]
            if size_bin(pred['bbox_xyxy'],cache.images[iid])=='lt8px':fp+=1
    gt=sum(g['image_id'] in ids and g['size']=='lt8px' for g in cache.ann.values())
    recall=tp/gt if gt else None
    assert recall==cache.metrics(thresholds,sorted(ids))['small_recall']
    return dict(TP=tp,FP_predicted_tiny=fp,FN=gt-tp,GT=gt,recall=recall,precision=tp/(tp+fp) if tp+fp else 0.,
        precision_definition='matched tiny-GT TP/(matched tiny-GT TP+unmatched predicted-tiny FP);diagnostic only')
