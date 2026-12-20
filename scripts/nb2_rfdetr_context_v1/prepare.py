"""Read-only lineage audit and freeze the proposed recipe before technical runs."""
import importlib.metadata as md
import os
import subprocess
import sys
from collections import Counter
import yaml
from .common import *

def main():
    for d in (CF, RF, UF, CODE): d.mkdir(parents=True, exist_ok=True)
    assert not (RF/'protocol_lock.json').exists(), 'already locked'
    request = (Path.home()/'.codex'/'attachments'/'f84d8edc-67f1-4c4a-9bc3-e3e17ad5d33a'/'Pasted text.txt')
    (CF/'user_request.txt').write_bytes(request.read_bytes())
    old = yaml.safe_load((ROOT/'configs/skin_multicondition_v1/detectors/rfdetr_s.yaml').read_text('utf8'))
    recipe = old['recipe_A']
    cfg = dict(seed=2026, epochs=60, resolution=1280, positional_encoding_size=80,
        micro_batch=2, accumulation=4, effective_batch=8, inputs=45600, inputs_per_epoch=760,
        optimizer_calls=5700, recipe=recipe, AMP='float16', scaler='torch default 65536, growth_interval2000',
        normalization='ImageNet mean/std; padding114, zero padding mask (historical RF-DETR)',
        loss='official SetCriterion normalized by each microbatch GT and training group_detr13; weighted sum divided by accumulation4 exactly once, then backward; average of microbatch-normalized losses, not concatenated GT-weighted batch',
        EMA='historical ModelEMA decay .993 tau100, after each optimizer call including AMP skip; successful updates and skips logged separately',
        scheduler='historical constant LambdaLR 1.0, stepped each call; official step lr_drop100 not reached',
        checkpoint='only EMA at completed epoch60 scored; atomic latest for recovery',
        augmentation='exact Inputs/ViewCache/augment from NB1 as FT2 uses: full affine fallback; context no affine; same seeds/order; all 8 classes retained',
        init='COCO load followed by new canonical class heads (constructor initialization), box heads retained; never project-selected weights',
        query=dict(inference=300, training=3900, group_detr=13, native_topk=500, semantics='500 query/class pairs from 300 boxes x8; not YOLO cap2000'),
        inference=dict(full=True, tile=1920, overlap=.25, resolution=1280, precision='FP32 no TF32',
            padding='bottom/right114 to /32, zero mask as historical RF-DETR',score_floor=.001,
            native='sigmoid, discard unused logit8, top500 query/class pairs; no native NMS',
            system='route raw primary classes0,1,2,3,5,6 + unchanged B0 classes4,7; class NMS .70, cap2000 then stable global top500 before thresholds'),
        threshold=dict(folds='reports/skin_multicondition_v3_1/fold_manifest.json', fit=35, held=5, nfolds=8,
            system='freeze C2 historical classes4/7 thresholds per fold; fit six only for BOTH C2 refit and NB2',
            detector='fit eight for RF-DETR with unchanged historical search; reuse historical B0/FT2',
            objective='historical V4 Objective against B0 historical fit metrics', grid='65 fit-score quantiles + .001,1,F1 and starts up to70/class',
            budget='6 starts x6 coordinate rounds, <=21000 vectors/fold',
            ties='feasible, least violation, J, tiny, precision, lower FP/image, lower thresholds in canonical order',
            S0='40 held images merged', S3='remove image155/86 from held results without refit'),
        decision=dict(order=['TECHNICAL_NOT_READY','RESOURCE_NOT_READY','PROMISING_ONE_SEED','TRADEOFF','NO_IMPROVEMENT'],
            promising='all criteria vs C2 six-threshold refit, AND same criteria vs historical C2 (conservative replacement veto)',
            conditions=dict(recall_delta_min=.01,tiny_delta_min=.02,precision_delta_min=0,FP_per_image_delta_max=0,AP50_95_delta_min=0,
                B0_TP_delta_min=0,B0_per_class_precision_delta_min=-.02,other_per_class_recall_delta_min=-.02,S3_recall_and_tiny_delta='both>0'),
            tradeoff='not promising and any strict improvement in recall, tiny, precision, FP/image(lower), AP50-95 vs C2 refit',
            no_improvement='otherwise after valid complete run',epsilon=1e-12,
            note='ordered exclusive states; practical one-seed development criteria, no statistical/clinical claim'),
        budget=LIMITS, interruption='resume same run only from full atomic state at optimizer boundary; never score partial EMA; stop at budget; no recipe rescue or extra run')
    write_json(CF/'effective_config.json', cfg)
    write_json(RF/'effective_config.json', cfg)
    hashes=snapshot()
    for f in ('pool_manifest.jsonl','sample_order.jsonl'):
        assert sha(FT2C/f) == {'pool_manifest.jsonl':'36dd87d34712336e759a9f749d074502e9fc3151a5bc98115cbd4f9e451903d9','sample_order.jsonl':'92d7b0a488b6206294c3767b538d0d9acc32749317e2000ba0ae95b7d958cc39'}[f]
        (CF/f).write_bytes((FT2C/f).read_bytes())
    pool, order=read_jsonl(CF/'pool_manifest.jsonl'),read_jsonl(CF/'sample_order.jsonl')
    assert len(pool)==1585 and len(order)==45600
    pp={p['id']:p for p in pool}; slots=Counter((o['epoch'],o['parent_id']) for o in order)
    assert len(slots)==60*190 and set(slots.values())=={4}
    assert all(Counter(o['slot'] for o in order if o['epoch']==e)=={0:190,1:190,2:190,3:190} for e in range(1,61))
    sources={p['source']:p['source_sha256'] for p in pool}
    for p,h in sources.items():
        assert sha(p)==h
        hashes[Path(p).relative_to(ROOT).as_posix()]=h
    paths=['datasets/skin_multicondition_v1/coco/train.json','datasets/skin_multicondition_v1/coco/val.json',
        'reports/skin_multicondition_v3_1/fold_manifest.json', 'models/skin_multicondition_v1/pretrained/rf-detr-small.pth']
    for name in ['c2_operating_point_audit_v1','c2_b0_context_ab_v1','c2_seed_stability_v1','c2_ft2_b0_routing_v1','ft2_shifted_context_v1']:
        paths.extend(p.relative_to(ROOT).as_posix() for p in (ROOT/'reports'/name).rglob('*') if p.suffix in ('.md','.json','.csv','.jsonl'))
    paths.extend(p.relative_to(ROOT).as_posix() for base in ['scripts/nb1_parent_context_v1','scripts/ft2_shifted_context_v1','scripts/skin_multicondition_v1/adapters','scripts/skin_multicondition_v1/evaluation','scripts/skin_multicondition_v4','scripts/full_train_lr_pilot_v1','scripts/c2_ft2_b0_routing_v1'] for p in (ROOT/base).rglob('*.py'))
    for p in paths: hashes[p]=sha(ROOT/p)
    assert sha(INIT)==INIT_SHA
    write_json(RF/'protected_files.json',dict(at=now(),hashes=hashes,user_modified=snapshot()))
    density=[dict(view=p['id'],kind=p['kind'],GT=len(p['annotations']),excess_over_queries=max(0,len(p['annotations'])-300)) for p in pool]
    write_csv(RF/'query_density.csv',density,list(density[0]))
    write_json(RF/'data_audit.json',dict(parents=len(sources),views=len(pool),inputs=len(order),order_sha256=sha(CF/'sample_order.jsonl'),
        original_order_sha256=sha(FT2C/'sample_order.jsonl'),byte_identical=True,augmentation='imported exact FT2 data functions',
        max_GT=max(r['GT'] for r in density),views_over300=[r for r in density if r['GT']>300],
        scheduled_over300=sum(len(pp[o['view_id']]['annotations'])>300 for o in order),
        class_exposure=dict(Counter(a['class_id'] for o in order for a in pp[o['view_id']]['annotations']))))
    hist=[]
    for p in (ROOT/'runs/skin_multicondition_v1').glob('*rfdetr*/run_manifest.json'):
        d=read_json(p);hist.append(dict(path=str(p.relative_to(ROOT)),seed=d.get('seed'),settings=d.get('settings'),status=d.get('status'),data=d.get('training_images'),provenance=d.get('provenance')))
    write_json(RF/'history_audit.json',dict(equivalent_run_found=False,evidence=hist,
        search='RF-DETR configs/reports/run manifests; historical harness uses full ImageCache190, random permutations; shifted pool/order appears only in YOLO rounds',duplicate=False))
    packages={k:md.version(k) for k in ['rfdetr','torch','torchvision','transformers','numpy','scipy','pydantic','ultralytics']}
    import rfdetr
    package=Path(rfdetr.__file__).parent
    pkg_hashes={str(p.relative_to(package)):sha(p) for p in package.rglob('*.py')}
    write_json(RF/'environment.json',dict(at=now(),python=sys.version,executable=sys.executable,packages=packages,package_files=pkg_hashes,
        gpu=subprocess.check_output(['nvidia-smi'],text=True),disk=storage(),git_status=subprocess.check_output(['git','status','--short'],text=True),AGENTS='none found at root/ancestors or scripts/configs',
        upstream=['https://github.com/roboflow/rf-detr/blob/develop/src/rfdetr/models/weights.py','https://github.com/roboflow/rf-detr/blob/develop/src/rfdetr/training/module_model.py'],
        authority='installed version1.12.0 sources are authoritative; upstream corroboration only, no upgrade'))
    write_json(RF/'preparation.json',dict(at=now(),status='PREPARED',main_started=False,init_sha256=sha(INIT),disk=storage()))
    print('PREPARED',packages,flush=True)

if __name__=='__main__': main()
