"""Validate completed pilot checkpoint integrity, resume state, losses and best replay."""
import argparse
import numpy as np
import torch
from .common import *
from .inference import Predictor
from scripts.skin_multicondition_v1.evaluation.evaluator import coco_metrics,validate_predictions


def main():
    p=argparse.ArgumentParser();p.add_argument('--run-id',required=True);a=p.parse_args();run=RUNS/a.run_id
    m=read_json(run/'run_manifest.json');assert m['status']=='COMPLETE' and m['mode']=='pilot' and m['actual_epochs']==2
    progress=read_json(run/'progress.json');assert progress['amp'] and progress['effective_batch']==8
    assert all(np.isfinite(v) for v in progress['loss'].values());assert m['peak_reserved_gb']<7.7
    assert {p.name for p in (run/'weights').glob('*.pt')}=={'best.pt','last.pt'}
    for name,digest in m['checkpoints'].items():assert sha(run/'weights'/name)==digest
    last=torch.load(run/'weights/last.pt',map_location='cpu',weights_only=False)
    assert last['resume_kind']=='live_model_optimizer_scheduler_scaler_rng_epoch_boundary'
    assert all(k in last for k in ['optimizer','scheduler','scaler','rng']) and last['optimizer']['state']
    if m['recipe']!='CAP':assert read_json(run/'resume_evidence.json')['live_model_restored'] and m['resume_history']
    cfg=read_json(CONFIG/'protocol.yaml');coco=read_json(DATA/'coco/val.json')
    with gpu_lock('v2_pilot_gate_'+m['recipe']):
        predictor=Predictor(run/'weights/best.pt',cfg['validation_profile'])
        records=[predictor.predict(im)[0] for im in coco['images']]
    expected={r['image_id']:r for r in read_jsonl(run/f"val_epoch_{m['best_epoch']}.jsonl")}
    for r in records:
        ref=expected[r['image_id']]['predictions'];actual=r['predictions'];assert len(ref)==len(actual)
        for x,y in zip(actual,ref):
            assert x['class_id']==y['class_id'] and abs(x['detector_score']-y['detector_score'])<1e-6
            assert np.allclose(x['bbox_xyxy'],y['bbox_xyxy'],atol=.001,rtol=0)
    ap=coco_metrics(coco,validate_predictions(coco,records,500),500)['AP50_95'];assert abs(ap-m['best_AP500'])<1e-6
    output='capacity_pilot.json' if m['recipe']=='CAP' else 'pilot.json'
    write_json(REPORT/output,dict(at=now(),status='PASS',run_id=a.run_id,epochs=2,checkpoint_replay_AP500=ap,
        peak_reserved_gb=m['peak_reserved_gb'],effective_batch=8,finite_losses=True,AMP=True,resume_verified=m['recipe']!='CAP',
        retention='best/last only',full_validation_replay=True,tests='virtual_data_checks.json; core_tests.log',
        epoch_seconds_estimate=m['wall_seconds']/(1 if m['resume_history'] else 2),
        note='Resume restores epoch-boundary optimizer/scheduler/scaler/RNG; not a bitwise uninterrupted-equivalence claim'))
    if m['recipe']!='CAP':task('V06','DONE','pilot.json; virtual_data_checks.json; core_tests.log','FT-S full then FT-M within locked budget')
    print('Pilot gate PASS',m['recipe'],flush=True)


if __name__=='__main__':main()
