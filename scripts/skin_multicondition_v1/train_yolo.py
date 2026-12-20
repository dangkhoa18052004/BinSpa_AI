"""Full YOLO26s benchmark run (P12/P13) with the G2-validated CommonTrainer.

python -m scripts.skin_multicondition_v1.train_yolo --recipe A --seed 42 --phase first --run-id skin_multicondition_v1_yolo26s_A_s42_full_<id>
python -m scripts.skin_multicondition_v1.train_yolo ... --phase resume --run-id <same>   (after an interruption)
Recipe A = benchmark.yaml yolo_recipe_A (100 epochs, patience 20 on shared AP500); recipe B = lr0 x 0.5.
Checkpoint selection and AP_primary use the native rectangular validation profile (D009). The predict-profile
AP of best.pt is stored separately and never substituted. Test split is never read.
"""
import argparse
import os
import time
import traceback
from pathlib import Path

import torch
import ultralytics
import yaml
from ultralytics import YOLO

from .common import ROOT, DATA, CONFIG, REPORT, RUNS, LABELS, now, sha, read_json, write_json, jsonl, code_snapshot, gpu_lock
from .adapters.yolo import CommonTrainer, YoloAdapter
from .evaluation.evaluator import evaluate, EVALUATOR_VERSION

PRETRAINED=ROOT/'models/phase1/pretrained/yolo26s.pt'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--recipe',choices=['A','B'],required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--phase',choices=['first','resume'],required=True)
    p.add_argument('--run-id',required=True)
    a=p.parse_args()
    prefix=f'skin_multicondition_v1_yolo26s_{a.recipe}_s{a.seed}_full_'
    if Path(a.run_id).name!=a.run_id or not a.run_id.startswith(prefix):
        raise ValueError(f'run_id must start with {prefix}')
    config=yaml.safe_load((CONFIG/'benchmark.yaml').read_text(encoding='utf-8'))
    budget=config['budget']
    if a.seed not in [budget['search_seed'],*budget['finalist_seeds']]:
        raise ValueError('seed outside locked budget')
    g1=read_json(REPORT/'gates/G1.json')
    if g1['status']!='PASS' or g1['manifest_sha256']!=sha(DATA/'manifest.jsonl') or g1['benchmark_sha256']!=sha(CONFIG/'benchmark.yaml'):
        raise RuntimeError('G1 must pass with unchanged manifest/benchmark')
    if read_json(REPORT/'gates/G2.json')['status']!='PASS':
        raise RuntimeError('YOLO G2 must pass')
    run=RUNS/a.run_id
    mpath=run/'run_manifest.json'
    cfg=dict(config['yolo_recipe_A'],seed=a.seed,device='0',data=str(DATA/'data.yaml'),project=str(RUNS),name=a.run_id,exist_ok=True)
    if a.recipe=='B':
        cfg['lr0']=cfg['lr0']*budget['recipe_B_lr_multiplier']
    build=read_json(DATA/'build.json')
    if a.phase=='first':
        if run.exists():
            raise RuntimeError('Run exists; never overwrite')
        run.mkdir(parents=True)
        manifest=dict(run_id=a.run_id,status='INITIALIZING',task='P12_yolo_baseline' if a.recipe=='A' and a.seed==42 else 'P13_benchmark',
            model='yolo26s',recipe=a.recipe,mode='full',seed=a.seed,at=now(),dataset_sha256=build['dataset_sha256'],
            split_sha256=build['master_split_sha256'],labels_sha256=build['labels_sha256'],manifest_sha256=build['manifest_sha256'],
            benchmark_sha256=sha(CONFIG/'benchmark.yaml'),code_snapshot=code_snapshot(),framework=ultralytics.__version__,
            torch=torch.__version__,pretrained=dict(path=str(PRETRAINED),sha256=sha(PRETRAINED),source='official Ultralytics YOLO26s'),
            settings=cfg,evaluator_version=EVALUATOR_VERSION,training_images=190,validation_images=40,
            detection_caps={'head_topk':500,'output_global':500,'AP_primary':500,'supplementary_COCO':100},
            resume_history=[],exceptions=[],best_epoch=None)
    else:
        manifest=read_json(mpath)
        if manifest['status']=='RUNNING':
            import psutil
            if psutil.pid_exists(manifest.get('pid',-1)) and psutil.Process(manifest['pid']).is_running():
                raise RuntimeError('run owner process is still alive')
        if manifest['status'] not in ('FAILED','INTERRUPTED','RUNNING'):
            raise RuntimeError(f"not resumable from {manifest['status']}")
        if not (run/'weights/resume.pt').exists():
            raise RuntimeError('no full-state resume.pt')
        manifest['resume_history'].append(dict(at=now(),pid=os.getpid(),checkpoint_sha256=sha(run/'weights/resume.pt'),code_snapshot=code_snapshot()))
    manifest.update(status='RUNNING',pid=os.getpid(),
                    command=f'python -m scripts.skin_multicondition_v1.train_yolo --recipe {a.recipe} --seed {a.seed} --phase {a.phase} --run-id {a.run_id}')
    write_json(mpath,manifest)
    t0=time.perf_counter()
    try:
        with gpu_lock(a.run_id):
            torch.cuda.reset_peak_memory_stats()
            if a.phase=='first':
                model=YOLO(str(PRETRAINED))
                model.train(trainer=CommonTrainer,**cfg)
            else:
                model=YOLO(str(run/'weights/resume.pt'))
                model.train(trainer=CommonTrainer,resume=str(run/'weights/resume.pt'))
            if list(model.trainer.model.names.values())!=LABELS:
                raise ValueError('wrong label mapping')
            history=[]
            for f in sorted(run.glob('val_epoch_*.json'),key=lambda q:int(q.stem.split('_')[-1])):
                history.append(dict(epoch=int(f.stem.split('_')[-1]),AP_primary=read_json(f)['AP50_95'],AP50=read_json(f)['AP50']))
            best=max(history,key=lambda h:(h['AP_primary'],-h['epoch']))
            epochs_run=len(history)
            coco=read_json(DATA/'coco/val.json')
            adapter=YoloAdapter(run/'weights/best.pt')
            records=adapter.predict([(i['id'],DATA/i['file_name']) for i in coco['images']])
            jsonl(run/'val_predictions_predict_profile.jsonl',records)
            metrics=evaluate(coco,records,cap=500)
            write_json(run/'val_metrics_predict_profile.json',metrics)
            manifest.update(status='COMPLETE',history=history,actual_epochs=epochs_run,best_epoch=best['epoch'],
                AP_primary_native_val=best['AP_primary'],AP50_native_val=best['AP50'],
                AP_primary_predict_profile=metrics['AP_primary'],
                stopped='patience' if epochs_run<cfg['epochs'] else 'epoch_ceiling',
                convergence_warning=best['epoch']>=epochs_run-1,wall_seconds=time.perf_counter()-t0,
                peak_allocated_gb=torch.cuda.max_memory_allocated()/1024**3,peak_reserved_gb=torch.cuda.max_memory_reserved()/1024**3,
                checkpoints={q.name:sha(q) for q in (run/'weights').glob('*.pt')},
                checkpoint_selection='shared evaluator AP_primary cap500, native rectangular val profile (D009)')
    except KeyboardInterrupt:
        manifest['status']='INTERRUPTED'
        raise
    except Exception:
        manifest['status']='FAILED'
        manifest['exceptions'].append(dict(at=now(),traceback=traceback.format_exc()))
        raise
    finally:
        manifest['updated_at']=now()
        write_json(mpath,manifest)
        print('Run state:',manifest['status'],flush=True)


if __name__=='__main__':
    main()
