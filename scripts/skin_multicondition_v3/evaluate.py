"""Locked V3 operating-point calibration and paired gates; validation only."""
import argparse
from collections import Counter
import numpy as np
from .common import *
from scripts.skin_multicondition_v1.evaluation.evaluator import fit_thresholds,coco_metrics,validate_predictions
from scripts.skin_multicondition_v1.recall_recovery import operating,coverage,capped
from scripts.skin_multicondition_v1.error_analysis import classify_errors

GRID=[.25,.35,.5,.7,1.,1.4,2.,3.,4.]

def calibrate(coco,records):
    base=np.asarray(fit_thresholds(coco,records,'val'))
    grid=[dict(multiplier=m,**operating(coco,records,np.clip(base*m,.001,1).tolist())) for m in GRID]
    good=[r for r in grid if r['FP_per_image']<=63.95+1e-10 and r['precision']>=.40249]
    point=max(good,key=lambda r:(r['micro_recall'],r['precision'],r['multiplier'])) if good else None
    return point,grid

def summarize(coco,records,point):
    dense=coco_metrics(coco,validate_predictions(coco,records,500),500)
    if point is None:return dict(status='FAIL_GATE',point=None,dense=dense)
    gt,fp=classify_errors(coco,records,point['thresholds'])
    sizes={s:dict(GT=sum(r['size']==s for r in gt),TP=sum(r['size']==s and r['kind']=='TP' for r in gt)) for s in ['lt8px','8_16px','16_32px','ge32px']}
    for d in sizes.values():d['recall']=d['TP']/d['GT'] if d['GT'] else None
    kept=[dict(r,predictions=[p for p in r['predictions'] if p['detector_score']>=point['thresholds'][p['class_id']]]) for r in records]
    return dict(status='EVALUATED',point=point,dense=dense,size=sizes,GT_errors=dict(Counter(r['kind'] for r in gt)),FP_errors=dict(Counter(r['kind'] for r in fp)),FN=point['counts']['GT']-point['counts']['TP'],completely_missed=sum(r['kind']=='missed' for r in gt),proposal_coverage_floor_001=coverage(coco,records),localization_at_operating_point=coverage(coco,kept),gt_rows=gt,fp_rows=fp)

def gates(candidate,baseline,deployed):
    if candidate['point'] is None:return {'eligible_point':False}
    p=candidate['point'];b=baseline['point']
    return dict(FP_budget=p['FP_per_image']<=63.95+1e-10,precision=p['precision']>=.40249,
        recall_gain=p['micro_recall']>=b['micro_recall']+.02,recall_vs_deployed=p['micro_recall']>=deployed['point']['micro_recall'],
        small_gain=candidate['size']['lt8px']['recall']>=baseline['size']['lt8px']['recall']+.02,
        acne_gain=p['group_recall']['acne']>=b['group_recall']['acne']+.02,
        AP_protection=candidate['dense']['AP50_95']>=baseline['dense']['AP50_95']-.005,
        F1_protection=p['macro_F1']>=b['macro_F1']-.01,
        **{f'group_{g}':p['group_recall'][g]>=b['group_recall'][g]-.02 for g in GROUPS})

def baseline():
    task(1,'IN_PROGRESS','Recalculating frozen cached B0 predictions with common precision and FP constraints')
    frozen=read_json(V2/'baseline.json')
    for key,hashkey in [('weights','weights_sha256'),('predictions','predictions_sha256')]:assert sha(frozen[key])==frozen[hashkey]
    assert sha(DATA/'coco/val.json')==frozen['val_annotations_sha256']
    coco=read_json(DATA/'coco/val.json');records=capped(read_jsonl(frozen['predictions']),500)
    assert len(records)==40 and len(coco['annotations'])==4491
    deployed=summarize(coco,records,operating(coco,records,frozen['thresholds']))
    point,grid=calibrate(coco,records);assert point is not None
    recal=summarize(coco,records,point)
    assert abs(deployed['point']['micro_recall']-.399910933)<1e-8
    write_json(REPORT/'baseline.json',dict(at=now(),weights=str(WEIGHTS),weights_sha256=sha(WEIGHTS),predictions=frozen['predictions'],predictions_sha256=sha(frozen['predictions']),deployed=deployed,recalibrated=recal,grid=grid,profile=dict(head='one2one',imgsz=1280,tile=1920,cap=2000),output_cap=500,test_used=False,evaluator_hashes={str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'scripts/skin_multicondition_v1/evaluation/evaluator.py',ROOT/'scripts/skin_multicondition_v1/error_analysis.py',ROOT/'scripts/skin_multicondition_v2/inference.py',Path(__file__)]}))
    task(1,'DONE','baseline.json: deployed and same-policy recalibrated B0, cached prediction hash verified')
    print('B0',deployed['point']['micro_recall'],'recal',recal['point']['micro_recall'],flush=True)

def run(run_id):
    from scripts.skin_multicondition_v2.inference import Predictor
    run=RUNS/run_id;m=read_json(run/'run_manifest.json');assert m['status']=='COMPLETE' and m['stage']=='B'
    path=run/'weights/best.pt';out=REPORT/'evaluations'/run_id;out.mkdir(parents=True,exist_ok=True)
    coco=read_json(DATA/'coco/val.json');cfg=read_json(CONFIG/'protocol.json')
    with gpu_session('v3_eval_'+run_id) as deadline:
        predictor=Predictor(path,cfg['validation_profile']);records=[]
        for im in coco['images']:
            assert time.monotonic()<deadline-5
            records.append(predictor.predict(im)[0])
        jsonl(out/'predictions.jsonl',records)
    point,grid=calibrate(coco,records);result=summarize(coco,records,point);b=read_json(REPORT/'baseline.json')
    result.update(run_id=run_id,arm=m['arm'],seed=m['seed'],weights=str(path),weights_sha256=sha(path),predictions=str(out/'predictions.jsonl'),predictions_sha256=sha(out/'predictions.jsonl'),grid=grid)
    result['gates']=gates(result,b['recalibrated'],b['deployed']);result['passes']=all(result['gates'].values())
    write_json(out/'metrics.json',result);print('V3 EVALUATED',run_id,result['passes'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run');a=p.parse_args()
    run(a.run) if a.run else baseline()
