"""Two-epoch technical pilot in TWO processes, with an intentional epoch-boundary pause.

python -m scripts.skin_multicondition_v1.pilot --phase first --run-id <unique_id>
python -m scripts.skin_multicondition_v1.pilot --phase resume --run-id <same_id>
No full training entrypoint is authorized by this pilot command.
"""
import argparse
import csv
import os
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import ultralytics
import yaml
from ultralytics import YOLO

from .common import ROOT, DATA, CONFIG, REPORT, RUNS, LABELS, now, sha, read_json, write_json, jsonl, code_snapshot, gpu_lock
from .adapters.yolo import CommonTrainer, YoloAdapter
from .evaluation.evaluator import evaluate, EVALUATOR_VERSION


class PilotPause(Exception):
    pass


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',choices=['first','resume'],required=True)
    p.add_argument('--run-id',required=True)
    args=p.parse_args()
    if Path(args.run_id).name!=args.run_id or not args.run_id.startswith('skin_multicondition_v1_yolo26s_A_s42_pilot_'):
        raise ValueError('run_id must encode dataset/model/recipe/seed and be a single path name')
    run=RUNS/args.run_id
    manifest_path=run/'run_manifest.json'
    config=yaml.safe_load((CONFIG/'benchmark.yaml').read_text(encoding='utf-8'))
    gate=read_json(REPORT/'gates/G1.json')
    if gate['status']!='PASS':raise RuntimeError('G1 must pass before pilot')
    assert gate['benchmark_sha256']==sha(CONFIG/'benchmark.yaml')
    assert gate['manifest_sha256']==sha(DATA/'manifest.jsonl')
    build=read_json(DATA/'build.json')
    pretrained=ROOT/'models/phase1/pretrained/yolo26s.pt'
    cfg=dict(config['yolo_recipe_A'],epochs=2,device='0',data=str(DATA/'data.yaml'),
             project=str(RUNS),name=args.run_id,exist_ok=True)
    if args.phase=='first':
        if run.exists():raise RuntimeError('Run exists; never overwrite. Use resume or a fresh recorded attempt.')
        run.mkdir(parents=True)
        manifest=dict(run_id=args.run_id,status='INITIALIZING',task='P07_technical_pilot',at=now(),
            dataset_sha256=build['dataset_sha256'],split_sha256=build['master_split_sha256'],labels_sha256=build['labels_sha256'],
            manifest_sha256=build['manifest_sha256'],benchmark_sha256=sha(CONFIG/'benchmark.yaml'),
            code_snapshot=code_snapshot(),framework=ultralytics.__version__,torch=torch.__version__,
            pretrained={'path':str(pretrained),'sha256':sha(pretrained),'source':'official Ultralytics COCO YOLO26s',
                        'url':'https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s.pt'},
            settings=cfg,evaluator_version=EVALUATOR_VERSION,seed=42,training_images=190,validation_images=40,
            detection_caps={'head_topk':500,'output_global':500,'AP_primary':500,'supplementary_COCO':100},
            resume_history=[],timings=[],exceptions=[],best_epoch=None)
    else:
        manifest=read_json(manifest_path)
        if manifest['status'] not in ('PAUSED_FOR_RESUME_CHECK','FAILED'):
            raise RuntimeError('Run is not resumable')
        if manifest['benchmark_sha256']!=sha(CONFIG/'benchmark.yaml') or manifest['manifest_sha256']!=sha(DATA/'manifest.jsonl'):
            raise RuntimeError('Dataset/protocol changed: new run required')
        if not (run/'weights/resume.pt').exists():raise RuntimeError('No full-state resume checkpoint')
        manifest['resume_history'].append(dict(at=now(),pid=os.getpid(),checkpoint_sha256=sha(run/'weights/resume.pt'),code_snapshot=code_snapshot()))
    manifest.update(status='RUNNING',pid=os.getpid(),command=f'python -m scripts.skin_multicondition_v1.pilot --phase {args.phase} --run-id {args.run_id}')
    write_json(manifest_path,manifest)
    batch_times=[]
    epoch_start=[]

    def batch_end(t):
        if not torch.isfinite(t.loss).all() or any(not torch.isfinite(v).all() for v in t.loss_items.values()):
            raise RuntimeError('non-finite pilot loss')
        torch.cuda.synchronize()
        batch_times.append(time.perf_counter())

    def pause(t):
        if args.phase=='first' and t.epoch==0:
            raise PilotPause('Intentional pause after saved epoch 1; resume in a new process')

    t0=time.perf_counter()
    try:
        with gpu_lock(args.run_id):
            torch.cuda.reset_peak_memory_stats()
            model=YOLO(str(pretrained if args.phase=='first' else run/'weights/resume.pt'))
            model.add_callback('on_train_epoch_start',lambda t:epoch_start.append(time.perf_counter()))
            model.add_callback('on_train_batch_end',batch_end)
            model.add_callback('on_fit_epoch_end',pause)
            try:
                if args.phase=='first':model.train(trainer=CommonTrainer,**cfg)
                else:model.train(trainer=CommonTrainer,resume=str(run/'weights/resume.pt'))
            except PilotPause as e:
                print(str(e),flush=True)
                manifest['status']='PAUSED_FOR_RESUME_CHECK'
            else:
                manifest['status']='TRAINED'
            progress=read_json(run/'progress.json')
            manifest['timings'].append(dict(phase=args.phase,wall_seconds=time.perf_counter()-t0,
                steady_train_seconds_per_batch=float(np.median(np.diff(batch_times[5:]))) if len(batch_times)>7 else None,
                batches=len(batch_times),epoch=progress['epoch'],validation_seconds=progress['validation_seconds'],
                peak_allocated_gb=torch.cuda.max_memory_allocated()/1024**3,peak_reserved_gb=torch.cuda.max_memory_reserved()/1024**3))
            manifest['actual_batch']=model.trainer.batch_size
            manifest['effective_batch']=model.trainer.batch_size*model.trainer.accumulate
            manifest['amp']=bool(model.trainer.amp)
            manifest['parameters']=sum(v.numel() for v in model.trainer.model.parameters())
            manifest['actual_names']=model.trainer.model.names
            if list(model.trainer.model.names.values())!=LABELS:raise ValueError('wrong label mapping')
            if manifest['actual_batch']!=cfg['batch']:raise RuntimeError('automatic batch change; record decision and rerun with explicit config')
            if args.phase=='resume':
                evidence=read_json(run/'resume_evidence.json')
                if evidence['start_epoch_zero_based']!=1 or evidence['optimizer_state_entries']==0:
                    raise RuntimeError('did not restore optimizer and continue epoch 2')
                best=run/'weights/best.pt'
                checkpoint=torch.load(best,map_location='cpu',weights_only=False)
                manifest['best_epoch']=checkpoint['epoch']+1
                manifest['checkpoint_selection']='shared evaluator AP_primary at cap500; pilot only'
                adapter=YoloAdapter(best)
                coco=read_json(DATA/'coco/val.json')
                records=adapter.predict([(i['id'],DATA/i['file_name']) for i in coco['images']])
                jsonl(run/'val_predictions.jsonl',records)
                metrics=evaluate(coco,records,cap=500)
                write_json(run/'val_metrics.json',metrics)
                manifest['val_metrics']=dict(AP_primary=metrics['AP_primary'],AP50=metrics['dense']['AP50'])
                manifest['status']='COMPLETE'
                manifest['actual_epochs']=2
                manifest['checkpoints']={p.name:sha(p) for p in (run/'weights').glob('*.pt')}
                steady=manifest['timings'][-1]['steady_train_seconds_per_batch']
                val=manifest['timings'][-1]['validation_seconds']
                estimate=steady*95+val
                manifest['eta']=dict(method='95 batches x median batch time after first five + validation; excludes init, checkpoint I/O and thermal drift',
                                     estimated_epoch_seconds=estimate,ceiling100_epochs_hours=100*estimate/3600,
                                     two_yolo_recipes_hours=200*estimate/3600,
                                     full_roster_eta=None,reason='other architecture pilots not run; do not extrapolate YOLO speed')
    except Exception:
        manifest['status']='FAILED'
        manifest['exceptions'].append(dict(at=now(),traceback=traceback.format_exc()))
        raise
    finally:
        manifest['updated_at']=now()
        write_json(manifest_path,manifest)
        if manifest['status']=='COMPLETE':write_json(REPORT/'pilot/yolo26s.json',manifest)
        print('Pilot state:',manifest['status'],flush=True)


if __name__=='__main__':main()
