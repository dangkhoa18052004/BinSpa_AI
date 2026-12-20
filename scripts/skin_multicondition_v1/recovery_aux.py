"""RR05: evaluate at most the top two existing P19 classifiers on new fixed proposals."""
import gc
import time
import numpy as np
import torch

from .common import DATA, REPORT, RUNS, GROUPS, now, sha, read_json, read_jsonl, write_json, write_csv, jsonl, gpu_lock
from .pipeline_ablation import load_classifier, classify_boxes, fuse
from .recall_recovery import RR, CFG, Predictor, capped, read_bgr, choose_point
from .evaluation.evaluator import validate_predictions, coco_metrics
from .error_analysis import classify_errors


def keep_rr(point,ap500,base):
    return (point is not None and point['micro_recall']>=base['point']['micro_recall']+.02
            and ap500>=base['AP500']['AP50_95']-.005 and point['macro_F1']>=base['point']['macro_F1']-.01
            and all(point['group_recall'][g]>=base['point']['group_recall'][g]-.02 for g in GROUPS))


def main():
    decision=read_json(RR/'finetune_eligibility.json')
    assert decision['status'] in ['COMPLETE','SKIPPED_WITH_REASON'], 'RR04 must be completed or explicitly skipped before RR05'
    selection=read_json(RR/'detector_selection.json'); assert selection['status']=='COMPLETE'
    name=selection['run_id']; cap=selection['cap']; detector_profile=selection['profile']; predictions=selection['predictions']
    cfg=read_json(CFG); coco=read_json(DATA/'coco/val.json'); images={i['id']:i for i in coco['images']}
    records=capped(read_jsonl(predictions),cap)
    base=read_json(RR/'profiles/B0_cap500_metrics.json'); det=selection['metrics']
    shortlist=read_json(REPORT/'aux_selection.json')['ranking'][:2]
    (RR/'classifier').mkdir(exist_ok=True)
    details={}; table=[dict(classifier='detector_only',macro_F1=det['point']['macro_F1'],gain=0.,keep=False)]
    with gpu_lock('RR05_existing_classifiers'):
        for row in shortlist:
            rid=row['classifier_run_id']; model=load_classifier(rid); probs=[]
            for r in records:
                rgb=read_bgr(DATA/images[r['image_id']]['file_name'])[:,:,::-1].copy()
                probs.append(classify_boxes(model,rgb,[p['bbox_xyxy'] for p in r['predictions']]))
            probs=np.concatenate(probs)
            np.save(RR/'classifier'/f'{rid}_probs.npy',probs)
            fused=fuse(records,probs)
            jsonl(RR/'classifier'/f'{rid}_predictions.jsonl',fused)
            point,grid=choose_point(coco,fused,base['FP_budget'])
            ap=coco_metrics(coco,validate_predictions(coco,capped(fused,500),500),500)
            gain=point['macro_F1']-det['point']['macro_F1'] if point else None
            drop=max(det['point']['group_recall'][g]-point['group_recall'][g] for g in GROUPS) if point else None
            keep=point is not None and gain>=.01 and drop<=.02 and keep_rr(point,ap['AP50_95'],base)
            info=dict(point=point,grid=grid,AP500=ap,gain=gain,group_drop=drop,keep=keep,checkpoint_sha256=sha(RUNS/rid/'best.pt'),
                      proposals_sha256=sha(predictions),thresholds='D032 max-F1 then RR fixed FP-budget multiplier grid')
            # Same five warmups and 40 images x three repetitions; includes all detection passes, crop/fusion/filter.
            profile=dict(detector_profile)
            predictor=Predictor(selection['weights'],profile); times=[]
            if point:
                floor=min(point['thresholds'])**2
                for idx,im in enumerate(coco['images'][:5]+coco['images']*3):
                    torch.cuda.synchronize(); start=time.perf_counter()
                    rec,_=predictor.predict(im); rec=capped([rec],cap)[0]
                    rec['predictions']=[p for p in rec['predictions'] if p['detector_score']>=floor]
                    rgb=read_bgr(DATA/im['file_name'])[:,:,::-1].copy()
                    q=classify_boxes(model,rgb,[p['bbox_xyxy'] for p in rec['predictions']])
                    fp=fuse([rec],q)[0]['predictions']; kept=[p for p in fp if p['detector_score']>=point['thresholds'][p['class_id']]]
                    torch.cuda.synchronize()
                    if idx>=5: times.append((time.perf_counter()-start)*1000)
                info['latency_ms']=dict(p50=float(np.percentile(times,50)),p95=float(np.percentile(times,95)),measurements=120,warmup=5)
                gt,_=classify_errors(coco,fused,point['thresholds'])
                info['per_image']={str(im['id']):dict(GT=sum(g['image_id']==im['id'] for g in gt),TP=sum(g['image_id']==im['id'] and g['kind']=='TP' for g in gt)) for im in coco['images']}
            details[rid]=info
            write_json(RR/'classifier'/f'{rid}_metrics.json',info)
            table.append(dict(classifier=rid,macro_F1=point['macro_F1'] if point else None,gain=gain,group_drop=drop,keep=keep))
            predictor.model.model._forward_pre_hooks.clear(); del predictor,model
            gc.collect(); torch.cuda.empty_cache(); print(now(),table[-1],flush=True)
    good=[(rid,d) for rid,d in details.items() if d['keep']]
    selected=max(good,key=lambda pair:pair[1]['point']['macro_F1'])[0] if good else None
    write_json(RR/'aux_selection.json',dict(at=now(),status='COMPLETE',classifier_run_id=selected,profile=name,cap=cap,details=details,
               baseline_point=det['point'],test_read=False,new_classifier_training_runs=0,detector_selection_sha256=sha(RR/'detector_selection.json')))
    write_csv(RR/'pipeline_ablation.csv',table,list(dict.fromkeys(k for r in table for k in r)))


if __name__=='__main__': main()
