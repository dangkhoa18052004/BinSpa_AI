"""Read-only source audit and precomputed paired sample schedules."""
from collections import Counter,defaultdict
import inspect
import numpy as np
from .common import *
from .cache import Cache
from scripts.skin_multicondition_v1.recall_recovery import capped

def main():
    import psutil,torch,ultralytics
    from ultralytics import YOLO
    from ultralytics.utils.loss import E2ELoss,v8DetectionLoss
    for p in [REPORT,CONFIG,RUNS]:p.mkdir(parents=True,exist_ok=True)
    assert not (CONFIG/'protocol.json').exists(),'Already locked; do not overwrite'
    protected={}
    for version in ['v1','v2','v3','v3_1']:
        for base in ['reports','configs','scripts','models/candidates']:
            root=ROOT/base/f'skin_multicondition_{version}'
            if root.exists():
                for f in root.rglob('*'):
                    if f.is_file() and '__pycache__' not in str(f) and f.suffix not in ['.pyc','.tmp']:protected[str(f)]=sha(f)
    for f in (ROOT/'models/candidates/skin_multicondition_v1_rr1').rglob('*'):
        if f.is_file():protected[str(f)]=sha(f)
    write_json(REPORT/'protected_files.json',dict(at=now(),hashes=protected))
    processes=[]
    for p in psutil.process_iter(['pid','name','cmdline','create_time']):
        if any(x in (p.info['name'] or '').lower() for x in ['python','uvicorn']):processes.append(p.info)
    write_json(REPORT/'preflight.json',dict(at=now(),plan_sha256=sha(PLAN),storage=storage(),processes=processes,gpu=command(['nvidia-smi']),python=command([str(ROOT/'venv/Scripts/python.exe'),'--version']),torch=torch.__version__,ultralytics=ultralytics.__version__,cuda=torch.version.cuda,protected_files=len(protected),prior_conclusions=dict(V1='IMPROVED RR B0',V2='NOT_IMPROVED',V3='NOT_IMPROVED',V3_1='NO_FEASIBLE_POINT_IN_SEARCH'),subagents=False))
    task(0,'DONE','preflight.json; protected_files.json; prior reports reviewed')
    old=read_json(ROOT/'reports/skin_multicondition_v3/baseline.json')
    assert sha(WEIGHTS)==old['weights_sha256']=='fcf6a55130ff32db9ec92594f87f5eba4e6ced9725d7619e9b749add7c00709d'
    assert sha(old['predictions'])==old['predictions_sha256']
    coco=read_json(DATA/'coco/val.json');records=capped(read_jsonl(old['predictions']),500)
    cache=Cache(coco,records);m=cache.metrics(THRESHOLDS)
    assert (m['TP'],m['FP'],m['FN'])==(1796,2558,2695)
    ap=.11379541560661177
    baseline=dict(at=now(),weights=str(WEIGHTS),weights_sha256=sha(WEIGHTS),predictions=old['predictions'],predictions_sha256=sha(old['predictions']),thresholds=THRESHOLDS,metrics=m,AP500=ap,AP_source='Verified frozen V3/V3.1 B0 raw AP',profile=old['profile'],output_cap=500)
    write_json(REPORT/'baseline.json',baseline)
    inputs={str(DATA/'coco'/f'{s}.json'):sha(DATA/'coco'/f'{s}.json') for s in ['train','val','test']}
    for f in [ROOT/'scripts/skin_multicondition_v1/evaluation/evaluator.py',ROOT/'scripts/skin_multicondition_v1/error_analysis.py',ROOT/'scripts/skin_multicondition_v2/inference.py',ROOT/'scripts/skin_multicondition_v3_1/search.py',ROOT/'scripts/skin_multicondition_v3_1/cache.py',ROOT/'scripts/skin_multicondition_v3_1/finalize.py']:
        inputs[str(f)]=sha(f)
    write_json(REPORT/'input_manifest.json',dict(at=now(),hashes=inputs,classes=LABELS,test_labels_used=False,test_file_hash_only=True,baseline_sha256=sha(REPORT/'baseline.json')))
    task(1,'DONE','baseline.json: TP1796 FP2558 FN2695 reproduced; input_manifest.json')
    train=read_json(DATA/'coco/train.json');assert len(train['images'])==190
    counts=Counter(a['category_id']-1 for a in train['annotations']);images=defaultdict(set)
    for a in train['annotations']:images[a['category_id']-1].add(a['image_id'])
    assert [(counts[k],len(images[k])) for k in PROTECTED]==[(143,56),(6228,189),(520,110)]
    rows=read_jsonl(ROOT/'reports/skin_multicondition_v3/stageB.jsonl');assert len(rows)==1118
    full=[i for i,r in enumerate(rows) if r['kind']=='full'];pools=defaultdict(list)
    train_ids={im['id'] for im in train['images']}
    for i,r in enumerate(rows):
        assert r['split']=='train' and r['parent_image_id'] in train_ids
        assert all(a['retained_fraction']>=.5 for a in r['annotations'])
        if r['kind']=='tile':pools[r['parent_image_id']].append(i)
    assert len(full)==190 and sum(map(len,pools.values()))==928
    for source,h in {r['source']:r['source_sha256'] for r in rows}.items():assert sha(source)==h
    jsonl(REPORT/'virtual_pool.jsonl',rows)
    schedules=[];exposure=[];gt_exposure=[]
    for seed in [42,43,44]:
        rng=np.random.default_rng(seed);parents=sorted(pools);pc=Counter();ac=Counter()
        for epoch in range(30):
            indices=list(full)
            for _ in range(190):indices.append(int(rng.choice(pools[int(rng.choice(parents))])))
            rng.shuffle(indices)
            for pos,index in enumerate(indices):
                r=rows[index];aug=int(rng.integers(0,2**31-1));pc[r['parent_image_id']]+=1
                ac.update(a['annotation_id'] for a in r['annotations'])
                schedules.append(dict(seed=seed,epoch=epoch+1,position=pos,pool_index=index,sample_id=r['id'],parent_image_id=r['parent_image_id'],augmentation_seed=aug))
        exposure.extend(dict(seed=seed,parent_image_id=k,samples=v) for k,v in sorted(pc.items()))
        gt_exposure.extend(dict(seed=seed,annotation_id=k,preaugmentation_exposures=v) for k,v in sorted(ac.items()))
    jsonl(REPORT/'sample_manifest.jsonl',schedules);jsonl(REPORT/'parent_exposure.jsonl',exposure);jsonl(REPORT/'gt_exposure.jsonl',gt_exposure)
    subset=sorted(set(sorted(images[4])[:16]+sorted(images[7])[:12]+sorted(train_ids)[:12]))
    write_json(CONFIG/'teacher_subset.json',dict(ids=subset,selection='Before inference: first16 nodule parents +first12 hypertrophic parents +first12 all parents, ascending ID; full input only; no val',augmentation=False))
    write_json(REPORT/'train_audit.json',dict(images=190,annotations=len(train['annotations']),classes={LABELS[k]:dict(GT=counts[k],images=len(images[k])) for k in range(8)},full=190,valid_tile1920=928,excluded_tile_source='reports/skin_multicondition_v1/recall_recovery_v1; 869 truncated and3 empty excluded previously; pool unchanged',lineage='annotation_id carried through same geometry as class label; restored canonical class after augmentation',small_targets='wh_thr0, retain area/aspect validity; tile no RandomPerspective',schedule_sha256=sha(REPORT/'sample_manifest.jsonl'),pool_sha256=sha(REPORT/'virtual_pool.jsonl'),seeds=[42,43,44],epochs=30,samples_per_epoch=380,exposure='preaugmentation; actual transformed targets logged separately'))
    task(2,'DONE','train_audit.json; sample_manifest.jsonl; parent/GT exposures; original sources hashed')
    model=YOLO(str(WEIGHTS)).model.float();head=model.model[-1];model.args=__import__('ultralytics.cfg',fromlist=['get_cfg']).get_cfg();model.args.epochs=30
    criterion=model.init_criterion()
    write_json(REPORT/'architecture_loss_audit.json',dict(at=now(),package=ultralytics.__version__,torch=torch.__version__,graph=[dict(index=i,type=type(x).__name__,from_modules=x.f) for i,x in enumerate(model.model)],detect_index=len(model.model)-1,detect_from=head.f,strides=head.stride.tolist(),nc=head.nc,reg_max=head.reg_max,use_dfl=criterion.one2many.use_dfl,loss_names=criterion.one2many.loss_names,criterion=type(criterion).__name__,native_o2m=.8,native_o2o=.2,final_o2m=.1,update='once per completed epoch; persist updates/o2m/o2o on resume',scaling='native loss vector batch-scaled; sum vector then add B*lambda*KD once',one2one_neck_gradient='head detaches neck in training; KD adds gradient at original pre-Detect neck tensors',source_hashes={str(Path(inspect.getfile(t))):sha(inspect.getfile(t)) for t in [E2ELoss,v8DetectionLoss,type(head)]},runtime_gradient_checks='pending V4-07'))
    task(3,'IN_PROGRESS','architecture_loss_audit.json; actual forward/gradient verification pending')
    print('PREPARED',len(protected),'protected',storage(),flush=True)

if __name__=='__main__':main()
