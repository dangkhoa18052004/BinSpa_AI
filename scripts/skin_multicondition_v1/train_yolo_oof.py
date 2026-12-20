"""P17 out-of-fold YOLO26s detectors (classifier_branch.yaml `oof`).

python -m scripts.skin_multicondition_v1.train_yolo_oof --make-folds
python -m scripts.skin_multicondition_v1.train_yolo_oof --fold 0 --phase first --run-id skin_multicondition_v1_yolo26s_A_s42_oof0_<id>
Each fold model trains on the other two train folds with the locked yolo_recipe_A; checkpoint selection uses the
official val split exactly like the main detector. Its best.pt then predicts only the held-out train fold.
Val/test images never enter training; test is never read.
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

from .common import ROOT, DATA, CONFIG, REPORT, RUNS, LABELS, now, sha, read_json, read_jsonl, write_json, jsonl, code_snapshot, gpu_lock
from .adapters.yolo import CommonTrainer, YoloAdapter
from .evaluation.evaluator import EVALUATOR_VERSION

PRETRAINED=ROOT/'models/phase1/pretrained/yolo26s.pt'
OOF=DATA/'oof'


def make_folds(k=3):
    rows=[r for r in read_jsonl(DATA/'manifest.jsonl') if r['split']=='train']
    groups={}
    for r in rows:
        g=groups.setdefault(r['group_id'],dict(images=[],gt=0))
        g['images'].append(r['image_id']); g['gt']+=len(r['annotations'])
    folds=[dict(groups=[],images=[],gt=0) for _ in range(k)]
    for gid,g in sorted(groups.items(),key=lambda x:(-x[1]['gt'],x[0])):
        f=min(folds,key=lambda f:(f['gt'],len(f['images'])))
        f['groups'].append(gid); f['images']+=sorted(g['images']); f['gt']+=g['gt']
    OOF.mkdir(exist_ok=True)
    names=yaml.safe_load((DATA/'data.yaml').read_text(encoding='utf-8'))['names']
    for i in range(k):
        train=[im for j,f in enumerate(folds) if j!=i for im in f['images']]
        (OOF/f'fold{i}_train.txt').write_text(''.join(f"{(DATA/'yolo/images/train'/f'{im}.jpg').as_posix()}\n" for im in sorted(train)),encoding='utf-8')
        (OOF/f'fold{i}.yaml').write_text(yaml.safe_dump(dict(path=DATA.as_posix(),train=f'oof/fold{i}_train.txt',
                                          val='yolo/images/val',names=names),sort_keys=False),encoding='utf-8')
    for f in folds:
        missing=[im for im in f['images'] if not (DATA/'yolo/images/train'/f'{im}.jpg').exists()]
        if missing:
            raise FileNotFoundError(missing[:5])
    allimg=[im for f in folds for im in f['images']]
    assert len(allimg)==len(set(allimg))==len(rows)
    out=dict(at=now(),manifest_sha256=sha(DATA/'manifest.jsonl'),k=k,folds=folds,
             group_overlap=False,files={p.name:sha(p) for p in sorted(OOF.glob('fold*'))})
    write_json(OOF/'folds.json',out)
    for i,f in enumerate(folds):
        print(f'fold{i}: {len(f["groups"])} groups {len(f["images"])} images {f["gt"]} GT')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--make-folds',action='store_true')
    p.add_argument('--fold',type=int,choices=[0,1,2])
    p.add_argument('--phase',choices=['first','resume'])
    p.add_argument('--run-id')
    a=p.parse_args()
    if a.make_folds:
        if (OOF/'folds.json').exists():
            raise RuntimeError('folds already exist; never overwrite')
        return make_folds()
    prefix=f'skin_multicondition_v1_yolo26s_A_s42_oof{a.fold}_'
    if Path(a.run_id).name!=a.run_id or not a.run_id.startswith(prefix):
        raise ValueError(f'run_id must start with {prefix}')
    folds=read_json(OOF/'folds.json')
    for name,digest in folds['files'].items():
        if sha(OOF/name)!=digest:
            raise RuntimeError(f'fold file changed: {name}')
    config=yaml.safe_load((CONFIG/'benchmark.yaml').read_text(encoding='utf-8'))
    run=RUNS/a.run_id
    mpath=run/'run_manifest.json'
    cfg=dict(config['yolo_recipe_A'],seed=42,device='0',data=str(OOF/f'fold{a.fold}.yaml'),project=str(RUNS),name=a.run_id,exist_ok=True)
    held=folds['folds'][a.fold]['images']
    if a.phase=='first':
        if run.exists():
            raise RuntimeError('Run exists; never overwrite')
        run.mkdir(parents=True)
        manifest=dict(run_id=a.run_id,status='INITIALIZING',task='P17_oof_detector',model='yolo26s',recipe='A',mode='oof',
            fold=a.fold,held_out_images=held,seed=42,at=now(),folds_sha256=sha(OOF/'folds.json'),
            manifest_sha256=sha(DATA/'manifest.jsonl'),benchmark_sha256=sha(CONFIG/'benchmark.yaml'),
            classifier_branch_sha256=sha(CONFIG/'classifier_branch.yaml'),code_snapshot=code_snapshot(),
            framework=ultralytics.__version__,torch=torch.__version__,pretrained=dict(path=str(PRETRAINED),sha256=sha(PRETRAINED)),
            settings=cfg,evaluator_version=EVALUATOR_VERSION,training_images=190-len(held),validation_images=40,
            resume_history=[],exceptions=[],best_epoch=None)
    else:
        manifest=read_json(mpath)
        if manifest['status']=='RUNNING':
            import psutil
            if psutil.pid_exists(manifest.get('pid',-1)) and psutil.Process(manifest['pid']).is_running():
                raise RuntimeError('run owner process is still alive')
        if manifest['status'] not in ('FAILED','INTERRUPTED','RUNNING'):
            raise RuntimeError(f"not resumable from {manifest['status']}")
        manifest['resume_history'].append(dict(at=now(),pid=os.getpid(),checkpoint_sha256=sha(run/'weights/resume.pt')))
    manifest.update(status='RUNNING',pid=os.getpid(),
                    command=f'python -m scripts.skin_multicondition_v1.train_yolo_oof --fold {a.fold} --phase {a.phase} --run-id {a.run_id}')
    write_json(mpath,manifest)
    t0=time.perf_counter()
    try:
        with gpu_lock(a.run_id):
            torch.cuda.reset_peak_memory_stats()
            if a.phase=='first':
                model=YOLO(str(PRETRAINED)); model.train(trainer=CommonTrainer,**cfg)
            else:
                model=YOLO(str(run/'weights/resume.pt')); model.train(trainer=CommonTrainer,resume=str(run/'weights/resume.pt'))
            if list(model.trainer.model.names.values())!=LABELS:
                raise ValueError('wrong label mapping')
            history=[dict(epoch=int(f.stem.split('_')[-1]),AP_primary=read_json(f)['AP50_95'])
                     for f in sorted(run.glob('val_epoch_*.json'),key=lambda q:int(q.stem.split('_')[-1]))]
            best=max(history,key=lambda h:(h['AP_primary'],-h['epoch']))
            adapter=YoloAdapter(run/'weights/best.pt')
            records=adapter.predict([(im,DATA/'yolo/images/train'/f'{im}.jpg') for im in held])
            jsonl(run/'oof_predictions.jsonl',records)
            manifest.update(status='COMPLETE',history=history,actual_epochs=len(history),best_epoch=best['epoch'],
                AP_primary_native_val=best['AP_primary'],stopped='patience' if len(history)<cfg['epochs'] else 'epoch_ceiling',
                oof_predictions_sha256=sha(run/'oof_predictions.jsonl'),oof_images=len(records),wall_seconds=time.perf_counter()-t0,
                peak_reserved_gb=torch.cuda.max_memory_reserved()/1024**3,
                checkpoints={q.name:sha(q) for q in (run/'weights').glob('*.pt')})
    except KeyboardInterrupt:
        manifest['status']='INTERRUPTED'; raise
    except Exception:
        manifest['status']='FAILED'; manifest['exceptions'].append(dict(at=now(),traceback=traceback.format_exc())); raise
    finally:
        manifest['updated_at']=now(); write_json(mpath,manifest); print('Run state:',manifest['status'],flush=True)


if __name__=='__main__':
    main()
