"""V00/V01 and inference protocol lock, CPU only, no cache removal."""
import shutil
from collections import Counter
from .common import *
from scripts.skin_multicondition_v1.recall_recovery import capped, operating, coverage
from scripts.skin_multicondition_v1.error_analysis import classify_errors
from scripts.skin_multicondition_v1.evaluation.evaluator import coco_metrics,validate_predictions


def main():
    REPORT.mkdir(exist_ok=True);CONFIG.mkdir(exist_ok=True)
    processes=command(['powershell','-NoProfile','-Command',"Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' } | Select-Object ProcessId,ParentProcessId,CommandLine | ConvertTo-Json -Depth 2"])
    drives={drive:dict(zip(['total','used','free'],shutil.disk_usage(drive+':/'))) for drive in ['C','E']}
    pool=DATA/'recall_recovery_v1'
    ready=drives['E']['free']>=20*1024**3
    preflight=dict(at=now(),plan_sha256=sha(PLAN),status='READY' if ready else 'CPU_ONLY_STORAGE_GATE',drives=drives,
                   processes=processes,gpu=command(['nvidia-smi','--query-gpu=name,memory.total,memory.used,utilization.gpu,temperature.gpu','--format=csv']),
                   junction=dict(path=str(pool),target=str(pool.resolve()),is_junction=pool.is_junction()),
                   cleanup_execution_reports=[str(p) for p in (ROOT/'reports').glob('storage_cleanup_execution*')],
                   cleanup_authorized=False,new_artifact_budget_GiB=10,reserve_GiB=10,preferred_E_free_GiB=25,
                   projected=dict(checkpoints_GiB=4,predictions_logs_GiB=2,metadata_virtual_crops_GiB=.2,contingency_GiB=3.8),
                   source_images_copied=False,new_pixel_cache=False)
    write_json(REPORT/'preflight.json',preflight)
    (REPORT/'preflight.md').write_text(f"# V2 preflight\n\nE free: {drives['E']['free']/1024**3:.3f} GiB; C free: {drives['C']['free']/1024**3:.3f} GiB.\n\nStatus: {preflight['status']}. No deletion or GPU job initiated. Existing RR junction resolves to {pool.resolve()}. V2 will use virtual crops, at most 10 GiB new artifacts plus 10 GiB reserve. Explicit cleanup authorization is pending.\n",encoding='utf-8')
    task('V00','DONE' if ready else 'IN_PROGRESS','preflight.json; preflight.md','CPU baseline/head/data audit; wait for storage','Insufficient E space; cleanup authorization pending' if not ready else '')
    protected=REPORT/'protected_files.json'
    if not protected.exists():
        b=read_json(BUNDLE)
        files=[BUNDLE,Path(b['weights']),ROOT/'models/candidates/skin_multicondition_v1_rr1/detector.pt',
               ROOT/'models/candidates/skin_multicondition_v1_rr1/thresholds.json',DATA/'manifest.jsonl',
               *(DATA/'coco').glob('*.json'),*(ROOT/'configs/skin_multicondition_v1').rglob('*'),
               *(ROOT/'scripts/skin_multicondition_v1').rglob('*.py'),*(ROOT/'api/candidates/skin_multicondition_v1').glob('*')]
        files += [ROOT/p for p in read_json(V1/'environment.json')['protected_hashes']]
        files += [p for p in V1.rglob('*') if p.is_file() and p.suffix in ['.json','.csv','.md','.jsonl']]
        hashes={str(p):sha(p) for p in dict.fromkeys(files) if p.is_file()}
        weights_inventory=[dict(path=str(p),bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in (ROOT/'runs/skin_multicondition_v1').rglob('*.pt')]
        write_json(protected,dict(at=now(),hashes=hashes,other_v1_checkpoints_inventory=weights_inventory,
                                 note='Critical weights and metadata SHA256; remaining v1 checkpoints recorded by size/mtime; none modified'))
    protected_check()
    b=read_json(BUNDLE);sel=read_json(V1/'recall_recovery_v1/detector_selection.json')
    assert b['classifier_run_id'] is None and b['weights_sha256']==sha(b['weights'])==sel['weights_sha256']
    coco=read_json(DATA/'coco/val.json'); records=capped(read_jsonl(sel['predictions']),500)
    point=operating(coco,records,b['thresholds']);ap=coco_metrics(coco,validate_predictions(coco,records,500),500)
    gt,fp=classify_errors(coco,records,b['thresholds'])
    for key in ['micro_recall','precision','macro_F1','FP_per_image']:
        assert abs(point[key]-sel['metrics']['point'][key])<1e-10,(key,point[key])
    assert abs(ap['AP50_95']-sel['metrics']['AP500']['AP50_95'])<1e-10
    size={s:sum(g['kind']=='TP' for g in gt if g['size']==s)/sum(g['size']==s for g in gt) for s in sorted({g['size'] for g in gt})}
    write_json(REPORT/'baseline.json',dict(at=now(),status='PASS',profile=b['profile'],output_cap=500,head='one2one',
        weights=b['weights'],weights_sha256=b['weights_sha256'],bundle_sha256=sha(BUNDLE),predictions=sel['predictions'],predictions_sha256=sha(sel['predictions']),
        dataset_manifest_sha256=sha(DATA/'manifest.jsonl'),val_annotations_sha256=sha(DATA/'coco/val.json'),thresholds=b['thresholds'],
        point=point,AP500=ap,FP_budget=point['FP_per_image'],size_recall=size,GT_errors=dict(Counter(g['kind'] for g in gt)),
        FP_errors=dict(Counter(p['kind'] for p in fp)),proposal=coverage(coco,records),test_read=False,
        per_image={str(im['id']):dict(GT=sum(g['image_id']==im['id'] for g in gt),TP=sum(g['image_id']==im['id'] and g['kind']=='TP' for g in gt)) for im in coco['images']}))
    task('V01','DONE','baseline.json; protected_files.json','Audit dual heads and train-only crop data')
    protocol=CONFIG/'inference_protocol.json'
    if not protocol.exists():
        write_json(protocol,dict(at=now(),plan_sha256=sha(PLAN),baseline_sha256=sha(REPORT/'baseline.json'),
            weights=b['weights'],weights_sha256=b['weights_sha256'],profiles={
                'I0':dict(head='one2one',imgsz=1280,tile=1920,cap=2000),
                'I1':dict(head='one2one',imgsz=1280,tile=None,cap=2000),
                'I2':dict(head='one2many',imgsz=1280,tile=None,cap=2000),
                'I3':dict(head='one2many',imgsz=1280,tile=1920,cap=2000)},
            output_cap=500,overlap=.25,score_floor=.001,FP_budget=63.95,intra_pass_NMS_IoU=.7,cross_pass_NMS_IoU=.7,
            class_aware=True,pre_NMS_max_candidates=100000,max_nms_time_seconds=60,
            threshold_grid=[.25,.35,.5,.7,1.,1.4,2.,3.,4.],threshold_clip=[.001,1.],threshold_fit='per-class validation max-F1',
            keep=dict(recall_gain=.02,AP500_drop=.005,macro_F1_drop=.01,group_recall_drop=.02),
            aspiration=dict(recall_gain=.05,small_recall_gain=.10),tie=dict(recall_band=.01,then=['p95','passes','params']),
            seed_confirmation='freeze seed42 choice first; all confirmation paired gains must pass, else fallback v1',
            latency=dict(warmup=5,repeats=3,images=40,device=0,batch=1,FP16=True,rect=True,sync=True),
            bootstrap=dict(repeats=1000,seed=2026,unit='inferred group'),max_new_classifiers=0,historical_test='already viewed; not used in v2 development'))
    write_json(REPORT/'inference_protocol_lock.json',dict(at=now(),config_sha256=sha(protocol),baseline_sha256=sha(REPORT/'baseline.json'),before_new_inference=True))
    print('CPU preflight and v1 baseline verified; inference protocol locked',flush=True)


if __name__=='__main__':main()
