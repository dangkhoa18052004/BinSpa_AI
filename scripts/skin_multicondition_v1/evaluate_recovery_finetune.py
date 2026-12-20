"""RR04 evaluate a COMPLETE fine-tune checkpoint on the locked validation profile and FP budget."""
import argparse
import gc
import time
import numpy as np
import torch

from .common import DATA, RUNS, GROUPS, now, sha, read_json, write_json, jsonl, gpu_lock
from .train_recovery import FTCFG
from .recall_recovery import RR, Predictor, capped, choose_point, coverage
from .evaluation.evaluator import validate_predictions, coco_metrics
from .error_analysis import classify_errors


def main():
    p=argparse.ArgumentParser(); p.add_argument('--run-id',required=True); p.add_argument('--cap',type=int,choices=[500,1000,2000]); a=p.parse_args()
    run=RUNS/a.run_id; m=read_json(run/'run_manifest.json'); assert m['status']=='COMPLETE'
    cfg=read_json(FTCFG); assert m['config_sha256']==sha(FTCFG)
    weight=run/'weights/best.pt'; assert sha(weight)==m['checkpoints']['best.pt']
    out=RR/'finetune'/a.run_id; out.mkdir(parents=True,exist_ok=True)
    if (out/'metrics.json').exists():
        assert read_json(out/'metrics.json')['weights_sha256']==sha(weight)
        print(a.run_id,'verified evaluation cache'); return
    coco=read_json(DATA/'coco/val.json'); base=read_json(RR/'profiles/B0_cap500_metrics.json'); profile=cfg['validation_profile']
    with gpu_lock('RR04_evaluate_'+a.run_id):
        torch.cuda.reset_peak_memory_stats(); predictor=Predictor(weight,profile)
        times=[]; records=[]; traces=[]
        for im in coco['images'][:5]: predictor.predict(im)
        for rep in range(3):
            for im in coco['images']:
                torch.cuda.synchronize(); start=time.perf_counter()
                r,t=predictor.predict(im); torch.cuda.synchronize(); times.append((time.perf_counter()-start)*1000)
                if rep==0: records.append(r); traces.append(t)
            print(now(),a.run_id,'repeat',rep+1,flush=True)
        peak=torch.cuda.max_memory_reserved()/1024**3
        predictor.model.model._forward_pre_hooks.clear(); del predictor; gc.collect(); torch.cuda.empty_cache()
    jsonl(out/'predictions.jsonl',records); jsonl(out/'passes.jsonl',traces)
    ap500=coco_metrics(coco,validate_predictions(coco,capped(records,500),500),500)
    assert abs(ap500['AP50_95']-m['best_AP500'])<1e-6, 'Saved best checkpoint does not replay selection AP'
    options=[]
    for cap in ([a.cap] if a.cap else [500,1000,2000]):
        rs=capped(records,cap); point,grid=choose_point(coco,rs,base['FP_budget'])
        ap=ap500 if cap==500 else coco_metrics(coco,validate_predictions(coco,rs,cap),cap)
        detail=dict(run_id=a.run_id,recipe=m['recipe'],seed=m['seed'],cap=cap,profile=profile,point=point,grid=grid,
                    AP500=ap500,AP_deploy=ap,proposal=coverage(coco,rs),meets_keep_rule=False,
                    latency_ms=dict(p50=float(np.percentile(times,50)),p95=float(np.percentile(times,95))),
                    measurements=120,warmup=5,peak_reserved_gb=peak,mean_passes=float(np.mean([len(t['passes']) for t in traces])))
        if point:
            gain=point['micro_recall']-base['point']['micro_recall']
            drop=max(base['point']['group_recall'][g]-point['group_recall'][g] for g in GROUPS)
            good=gain>=.02 and ap500['AP50_95']>=base['AP500']['AP50_95']-.005 and point['macro_F1']>=base['point']['macro_F1']-.01 and drop<=.02
            gt,fp=classify_errors(coco,rs,point['thresholds'])
            detail.update(recall_gain=gain,max_group_recall_drop=drop,meets_keep_rule=good,
                per_image={str(im['id']):dict(GT=sum(g['image_id']==im['id'] for g in gt),TP=sum(g['image_id']==im['id'] and g['kind']=='TP' for g in gt)) for im in coco['images']},
                size_recall={s:sum(g['kind']=='TP' for g in gt if g['size']==s)/sum(g['size']==s for g in gt) for s in {g['size'] for g in gt}})
        options.append(detail); print(a.run_id,cap,'recall',point['micro_recall'] if point else None,'gain',detail.get('recall_gain'),'keep',detail['meets_keep_rule'],flush=True)
    write_json(out/'metrics.json',dict(at=now(),run_id=a.run_id,weights_sha256=sha(weight),config_sha256=sha(FTCFG),options=options,
               checkpoint_replay_AP_diff=ap500['AP50_95']-m['best_AP500'],test_read=False))


if __name__=='__main__': main()
