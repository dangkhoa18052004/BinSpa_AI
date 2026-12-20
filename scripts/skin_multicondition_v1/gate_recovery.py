"""RR04 pilot acceptance, including real checkpoint reload and epoch-boundary resume."""
import argparse
import numpy as np
import torch
from .common import RUNS, DATA, now, sha, read_json, write_json, gpu_lock
from .recall_recovery import RR, Predictor
from .train_recovery import FTCFG


def main():
    p=argparse.ArgumentParser(); p.add_argument('--run-id',required=True); a=p.parse_args()
    run=RUNS/a.run_id; m=read_json(run/'run_manifest.json'); cfg=read_json(FTCFG)
    ck=torch.load(run/'weights/resume.pt',map_location='cpu',weights_only=False)
    checks=dict(complete=m['status']=='COMPLETE',two_epochs=m.get('actual_epochs')==2,
        saved_optimizer=bool(ck.get('optimizer',{}).get('state')),saved_scheduler='scheduler' in ck,
        saved_rng='rng' in ck,saved_scaler='scaler' in ck,resumed=bool(m['resume_history']),
        peak_vram=m.get('peak_reserved_gb',99)<=7.5,
        finite_losses=all(np.isfinite(v) for v in read_json(run/'progress.json')['loss'].values()),
        unchanged_config=m['config_sha256']==sha(FTCFG),
        immutable_checkpoints=all(sha(run/'weights'/n)==v for n,v in m['checkpoints'].items()))
    del ck
    images=read_json(DATA/'coco/val.json')['images'][:3]
    with gpu_lock('RR04_pilot_reload_check'):
        results=[]
        for _ in range(2):
            model=Predictor(run/'weights/best.pt',cfg['validation_profile'])
            results.append([model.predict(im)[0] for im in images])
            model.model.model._forward_pre_hooks.clear(); del model
            import gc
            gc.collect(); torch.cuda.empty_cache()
    checks['exact_reload_parity']=results[0]==results[1]
    output=dict(at=now(),status='PASS' if all(checks.values()) else 'NEEDS_FIX',run_id=a.run_id,checks=checks,
                peak_reserved_gb=m.get('peak_reserved_gb'),wall_seconds=m.get('wall_seconds'),
                note='Full-state epoch-boundary continuation demonstrated. Pending microbatch gradients/loader prefetch do not imply bitwise equivalence to uninterrupted training.')
    write_json(RR/'G2_finetune.json',output); print(output,flush=True)
    if output['status']!='PASS': raise SystemExit(1)


if __name__=='__main__': main()
