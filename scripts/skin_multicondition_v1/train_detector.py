"""Pilot or full training for non-Ultralytics detectors through the shared harness.

Pilot (two processes, intentional pause after epoch 1):
  python -m scripts.skin_multicondition_v1.train_detector --model frcnn_v2 --recipe A --seed 42 --mode pilot --phase first --run-id skin_multicondition_v1_frcnn_v2_A_s42_pilot_<id>
  python -m scripts.skin_multicondition_v1.train_detector ... --phase resume --run-id <same>
Full runs require gates/G2_<model>.json PASS. Test split is never read here.
"""
import argparse
import os
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import yaml

from .common import ROOT, DATA, CONFIG, REPORT, RUNS, LABELS, now, sha, read_json, write_json, jsonl, code_snapshot, gpu_lock
from .evaluation.evaluator import evaluate, EVALUATOR_VERSION
from .adapters.torch_harness import Harness, PilotPause, predict_records, predict_files, latency

ADAPTERS={'frcnn_v2':('scripts.skin_multicondition_v1.adapters.frcnn_v2','FrcnnV2Adapter'),
          'rtdetrv2_s':('scripts.skin_multicondition_v1.adapters.rtdetrv2','RtdetrV2Adapter'),
          'rfdetr_s':('scripts.skin_multicondition_v1.adapters.rfdetr','RfdetrSmallAdapter'),  # run with envs/rfdetr python
          'dsdh':('scripts.skin_multicondition_v1.adapters.dsdh','DsdhAdapter')}  # run with envs/dsdh python
PILOT_TASK={'frcnn_v2':'P10','rtdetrv2_s':'P08','rfdetr_s':'P09','dsdh':'P11'}


def load_adapter(model, recipe_cfg):
    import importlib
    module,cls=ADAPTERS[model]
    return getattr(importlib.import_module(module),cls)(recipe_cfg)


def recipe_for(cfg, recipe):
    r=dict(cfg['recipe_A'])
    if recipe=='B':
        for key in cfg['recipe_B'].get('applies_to',['lr']):
            r[key]=r[key]*cfg['recipe_B']['lr_multiplier']
    return r


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',choices=sorted(ADAPTERS),required=True)
    p.add_argument('--recipe',choices=['A','B'],required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--mode',choices=['pilot','full','diag'],required=True)
    p.add_argument('--diag-epochs',type=int,default=5,help='diag mode: first N epochs of the full-length LR schedule')
    p.add_argument('--phase',choices=['first','resume'],required=True)
    p.add_argument('--run-id',required=True)
    a=p.parse_args()
    prefix=f'skin_multicondition_v1_{a.model}_{a.recipe}_s{a.seed}_{a.mode}_'
    if Path(a.run_id).name!=a.run_id or not a.run_id.startswith(prefix):
        raise ValueError(f'run_id must be a single path name starting with {prefix}')
    cfg_path=CONFIG/'detectors'/f'{a.model}.yaml'
    cfg=yaml.safe_load(cfg_path.read_text(encoding='utf-8'))
    gate=read_json(REPORT/'gates/G1.json')
    if gate['status']!='PASS' or gate['manifest_sha256']!=sha(DATA/'manifest.jsonl') or gate['benchmark_sha256']!=sha(CONFIG/'benchmark.yaml'):
        raise RuntimeError('G1 must pass with unchanged manifest/benchmark')
    if a.mode=='full':
        g2=REPORT/'gates'/f'G2_{a.model}.json'
        if not g2.exists() or read_json(g2)['status']!='PASS' or read_json(g2)['recipe_sha256']!=sha(cfg_path):
            raise RuntimeError('full run requires G2 PASS for this model with the same locked recipe file')
    epochs={'pilot':cfg['budget']['pilot_epochs'],'full':cfg['budget']['epochs'],'diag':a.diag_epochs}[a.mode]
    horizon=cfg['budget']['epochs'] if a.mode=='diag' else None
    patience=cfg['budget']['patience']
    if a.seed not in [cfg['budget']['search_seed'],*cfg['budget']['finalist_seeds']]:
        raise ValueError('seed outside locked budget')
    recipe=recipe_for(cfg,a.recipe)
    adapter=load_adapter(a.model,recipe)
    run=RUNS/a.run_id
    manifest_path=run/'run_manifest.json'
    build=read_json(DATA/'build.json')
    if a.phase=='first':
        if run.exists():
            raise RuntimeError('Run exists; never overwrite. Use --phase resume or a new run id.')
        run.mkdir(parents=True)
        manifest=dict(run_id=a.run_id,status='INITIALIZING',
            task={'pilot':f'{PILOT_TASK[a.model]}_technical_pilot','diag':f'{PILOT_TASK[a.model]}_diagnostic_not_for_selection'}.get(a.mode,'P13_benchmark'),
            lr_horizon_epochs=horizon or epochs,
            model=a.model,recipe=a.recipe,mode=a.mode,at=now(),dataset_sha256=build['dataset_sha256'],
            split_sha256=build['master_split_sha256'],labels_sha256=build['labels_sha256'],manifest_sha256=build['manifest_sha256'],
            benchmark_sha256=sha(CONFIG/'benchmark.yaml'),recipe_file=str(cfg_path.relative_to(ROOT)),recipe_sha256=sha(cfg_path),
            code_snapshot=code_snapshot(),torch=torch.__version__,provenance=adapter.provenance(),settings=dict(recipe=recipe,
            epochs=epochs,patience=patience,micro_batch=cfg['batch']['micro_batch'],accumulate=cfg['batch']['accumulate'],
            effective_batch=cfg['batch']['effective_batch'],amp=cfg['batch']['amp'],input=cfg['input']),
            evaluator_version=EVALUATOR_VERSION,seed=a.seed,training_images=190,validation_images=40,
            detection_caps=dict(cfg['caps'],AP_primary=500,supplementary_COCO=100),
            resume_history=[],timings=[],exceptions=[],best_epoch=None)
    else:
        manifest=read_json(manifest_path)
        if manifest['status']=='RUNNING' and not owner_alive(manifest):
            manifest['status']='INTERRUPTED'  # process died without writing a terminal state
        if manifest['status'] not in ('PAUSED_FOR_RESUME_CHECK','FAILED','INTERRUPTED'):
            raise RuntimeError(f"Run is not resumable from status {manifest['status']}")
        if manifest['recipe_sha256']!=sha(cfg_path) or manifest['manifest_sha256']!=sha(DATA/'manifest.jsonl'):
            raise RuntimeError('Dataset/recipe changed: new run required')
        if not (run/'weights/last.pt').exists():
            raise RuntimeError('No full-state resume checkpoint (weights/last.pt)')
        manifest['resume_history'].append(dict(at=now(),pid=os.getpid(),checkpoint_sha256=sha(run/'weights/last.pt'),code_snapshot=code_snapshot()))
    manifest.update(status='RUNNING',pid=os.getpid(),
                    command=f'python -m scripts.skin_multicondition_v1.train_detector --model {a.model} --recipe {a.recipe} --seed {a.seed} --mode {a.mode} --phase {a.phase} --run-id {a.run_id}')
    write_json(manifest_path,manifest)
    t0=time.perf_counter()
    try:
        with gpu_lock(a.run_id):
            torch.cuda.reset_peak_memory_stats()
            h=Harness(adapter,run,recipe['lr'],epochs,patience,a.seed,cfg['batch']['micro_batch'],cfg['batch']['accumulate'],
                      cfg['batch']['amp'],pause_after_first_epoch=(a.mode=='pilot' and a.phase=='first'),horizon_epochs=horizon)
            h.setup(resume=a.phase=='resume')
            if a.phase=='first':
                manifest['provenance']=adapter.provenance()  # after build: includes the pretrained load report
            manifest['numerics']=dict(cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
                                      matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,train_autocast='float16',eval='float32')
            manifest['parameters']=sum(p.numel() for p in h.model.parameters())
            manifest['trainable_parameters']=sum(p.numel() for p in h.model.parameters() if p.requires_grad)
            try:
                status=h.fit()
            except PilotPause as e:
                print(str(e),flush=True)
                status='PAUSED_FOR_RESUME_CHECK'
            manifest['status']=status
            manifest['history']=h.state['history']
            manifest['best_epoch']=h.state['best_epoch']
            steady=float(np.median(np.diff(h.batch_times[5:]))) if len(h.batch_times)>7 else None
            manifest['timings'].append(dict(phase=a.phase,wall_seconds=time.perf_counter()-t0,cache_seconds=h.cache_seconds,
                steady_train_seconds_per_microbatch=steady,microbatches=len(h.batch_times),epoch=h.state['epoch'],
                validation_seconds=h.state['history'][-1]['validation_seconds'] if h.state['history'] else None,
                peak_allocated_gb=torch.cuda.max_memory_allocated()/1024**3,peak_reserved_gb=torch.cuda.max_memory_reserved()/1024**3))
            if a.phase=='resume' and a.mode=='pilot':
                ev=h.resume_evidence
                if ev['start_epoch_zero_based']!=1 or ev['optimizer_state_entries']==0:
                    raise RuntimeError('did not restore optimizer and continue epoch 2')
                manifest['resume_evidence']=ev
            if status in ('TRAINED','EARLY_STOPPED'):
                finish(a,adapter,h,run,manifest,steady)
    except Exception:
        manifest['status']='FAILED'
        manifest['exceptions'].append(dict(at=now(),traceback=traceback.format_exc()))
        raise
    finally:
        manifest['updated_at']=now()
        write_json(manifest_path,manifest)
        if manifest['status']=='COMPLETE' and a.mode=='pilot':
            write_json(REPORT/'pilot'/f'{a.model}.json',manifest)
        print('Run state:',manifest['status'],flush=True)


def finish(a, adapter, h, run, manifest, steady):
    best=torch.load(run/'weights/best.pt',map_location='cpu',weights_only=True)
    model=adapter.build(pretrained=False).to(h.device)
    model.load_state_dict(best['model'],strict=True)
    records,shapes=predict_records(adapter,model,h.val_cache,h.device)
    jsonl(run/'val_predictions.jsonl',records)
    metrics=evaluate(h.val_coco,records,cap=500)
    write_json(run/'val_metrics.json',metrics)
    # Reload check: fresh model from serialized best vs. the in-training evaluation of that epoch.
    # Strict rank/class equality is reported but not required: with thousands of near-tied
    # (query, class) scores, top-k order can swap at ties. Required: identical image set and counts,
    # rank-aligned score agreement and equal AP on all 40 val images.
    trained=read_json_lines(run/f"val_epoch_{best['epoch']}.jsonl")
    diff=max_record_diff(trained[:3],records[:3])
    score_diff=rank_aligned_score_diff(trained,records)
    trained_ap=read_json(run/f"val_epoch_{best['epoch']}.json")['AP50_95']
    ap_diff=abs(trained_ap-metrics['AP_primary'])
    # File path (decode->resize->predict) must equal the cached path.
    coco=h.val_coco
    files=[(i['id'],DATA/i['file_name']) for i in coco['images'][:3]]
    file_diff=max_record_diff(predict_files(adapter,model,files,h.device),records[:3])
    lat=latency(adapter,model,[(i['id'],DATA/i['file_name']) for i in coco['images']],h.device)
    write_json(run/'latency.json',lat)
    manifest.update(status='COMPLETE',actual_epochs=h.state['epoch'],best_epoch=best['epoch'],best_weights_kind=best['weights_kind'],
        checkpoint_selection='shared evaluator AP_primary at cap500 on val',
        val_metrics=dict(AP_primary=metrics['AP_primary'],AP50=metrics['dense']['AP50'],COCO_maxDets100=metrics['coco_maxDets100']['AP50_95'],
                         per_class={k:v['AP50_95'] for k,v in metrics['per_class'].items()},groups=metrics['groups']),
        val_input_shapes=[list(s) for s in shapes],
        reload_check=dict(images=3,strict_max_abs_diff_vs_training_eval=diff,max_abs_diff_file_path_vs_cached=file_diff,
                          rank_aligned_score_max_diff_all_val=score_diff,AP_training_eval=trained_ap,AP_reloaded=metrics['AP_primary'],
                          AP_abs_diff=ap_diff,
                          passed=score_diff is not None and score_diff<1e-3 and ap_diff<1e-4
                                 and file_diff is not None and file_diff<1e-3),
        rejected_predictions=sum(len(r['rejected_predictions']) for r in records),
        max_predictions_per_image=max(len(r['predictions']) for r in records),
        latency=lat,checkpoints={p.name:sha(p) for p in (run/'weights').glob('*.pt')},
        convergence_warning=best['epoch']>=h.state['epoch']-1 if a.mode=='full' else None)
    if a.mode=='pilot' and steady:
        val=manifest['timings'][-1]['validation_seconds']
        microbatches=int(np.ceil(190/h.micro))
        est=steady*microbatches+val
        manifest['eta']=dict(method=f'{microbatches} microbatches x median microbatch time after first five + validation; excludes init/cache, checkpoint I/O, thermal drift',
                             estimated_epoch_seconds=est,ceiling100_epochs_hours=100*est/3600,two_recipes_hours=200*est/3600)


def owner_alive(manifest):
    import psutil
    try:
        return psutil.Process(manifest['pid']).is_running()
    except (psutil.NoSuchProcess,KeyError):
        return False


def read_json_lines(path):
    import json
    return [json.loads(l) for l in Path(path).read_text(encoding='utf-8').splitlines() if l.strip()]


def rank_aligned_score_diff(a, b):
    """Per image, compare descending score lists independent of class/box order at ties."""
    if [r['image_id'] for r in a]!=[r['image_id'] for r in b]:
        return None
    worst=0.
    for x,y in zip(a,b):
        sx=sorted((p['detector_score'] for p in x['predictions']),reverse=True)
        sy=sorted((p['detector_score'] for p in y['predictions']),reverse=True)
        if len(sx)!=len(sy):
            return None
        worst=max([worst,*(abs(u-v) for u,v in zip(sx,sy))])
    return worst


def max_record_diff(a, b):
    if len(a)!=len(b):
        return None
    worst=0.
    for x,y in zip(a,b):
        if x['image_id']!=y['image_id'] or len(x['predictions'])!=len(y['predictions']):
            return None
        for p,q in zip(x['predictions'],y['predictions']):
            if p['class_id']!=q['class_id']:
                return None
            worst=max(worst,abs(p['detector_score']-q['detector_score']),*(abs(u-v) for u,v in zip(p['bbox_xyxy'],q['bbox_xyxy'])))
    return worst


if __name__=='__main__':
    main()
