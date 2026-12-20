"""CPU-only completion of data/cache evidence after a resource stop. No new search."""
import ast
import difflib
import numpy as np
import torch
from scripts.nb1_parent_context_v1.data import Inputs,resize_view,letterbox
from scripts.c2_ft2_b0_routing_v1.route import b0_raw,ft2_raw,routed,strip
from scripts.post_pilot_inference_audit_v1.engine import record
from scripts.skin_multicondition_v4.cache import Cache
from .common import *

def main():
    t=time.perf_counter();ct=time.process_time()
    assert read_json(RF/'dryrun.json')['status']=='RESOURCE_NOT_READY'
    for p in CODE.glob('*.py'): ast.parse(p.read_text('utf8'))
    pool,order=read_jsonl(CF/'pool_manifest.jsonl'),read_jsonl(CF/'sample_order.jsonl')
    inputs=Inputs(pool,order,limit_GiB=.1)
    import torchvision
    b=torch.tensor([[0.,0.,1280.,1280.],[30.,100.,72.,140.]])
    n=torchvision.ops.box_convert(b,'xyxy','cxcywh')/1280
    assert torch.equal(torchvision.ops.box_convert(n*1280,'cxcywh','xyxy'),b)
    examples=[]
    for kind in ['full','P0_grid','shifted_v1']:
        o=next(o for o in order if inputs.pool[o['view_id']].get('origin')==kind)
        row=inputs.pool[o['view_id']];it=inputs.cache.get(o['view_id']);a=inputs.item(o)
        from scripts.skin_multicondition_v1.recall_recovery import read_bgr
        res,sc=resize_view(read_bgr(row['source']),row['window']);im,pad=letterbox(res)
        assert np.array_equal(im,it['img'])
        expected=np.array([ann['tile_box'] for ann in row['annotations']])*[sc[0],sc[1],sc[0],sc[1]]+[pad[0],pad[1],pad[0],pad[1]]
        assert np.array_equal(expected,it['boxes'])
        assert a['cls'].tolist()==[ann['class_id'] for ann in row['annotations']]
        assert len(a['ids'])==len(row['annotations'])
        if row['kind']=='tile':assert a['flags']['affine']=='none'
        else:assert a['flags']['affine'] in ('applied','AFFINE_FALLBACK')
        examples.append(dict(view=o['view_id'],origin=kind,GT=len(a['ids']),flags=a['flags']))
    write_json(RF/'geometry_checks.json',dict(status='PASS',scope='CPU source/resize/letterbox/box/label/metadata parity on3 train views + normalized box roundtrip',examples=examples,pixel_exact=True,
        all_views_policy='same imported FT2 Inputs/augment functions; pool/order hashes identical',direct_visual_review=False))
    # Verify raw caches and reproduce historical C2, never route post-top500 records.
    coco=read_json(DATA/'coco/val.json');old=read_jsonl(ROOT/'reports/c2_ft2_b0_routing_v1/predictions/predictions.jsonl')
    old={r['image_id']:r for r in old};rebuilt=[];details=[];hashes={}
    cache_audit=read_json(ROOT/'reports/c2_ft2_b0_routing_v1/cache_audit.json')
    for im in coco['images']:
        iid=im['id'];a,b=ft2_raw(iid),b0_raw(iid);sel,kept,cap,top=routed(a,b)
        rec=record(iid,im['width'],im['height'],sel,top);rec['predictions']=strip(rec['predictions'])
        expected=dict(old[iid],predictions=strip(old[iid]['predictions']))
        assert rec['predictions']==expected['predictions'],iid
        rebuilt.append(rec);details.append(dict(image_id=iid,raw_FT2=len(a),raw_B0=len(b),routed=len(sel),after_NMS=len(kept),after_cap2000=len(cap),top500=len(top),exact=True))
        for p in [ROOT/f'runs/c2_ft2_b0_routing_v1/raw/FT2/{iid}.npz',ROOT/f'runs/post_pilot_inference_audit_v1/P1/B0/{iid}.npz']:
            hashes[p.relative_to(ROOT).as_posix()]=sha(p)
        p=ROOT/f'runs/post_pilot_inference_audit_v1/P1/B0/{iid}.npz'
        assert sha(p)==cache_audit['B0_raw_reuse']['files'][p.name]
    folds=read_json(ROOT/'reports/skin_multicondition_v3_1/fold_manifest.json')['folds']
    hm={};fixed={}
    for f in folds:
        r=read_json(ROOT/f"reports/c2_ft2_b0_routing_v1/threshold_search/C2_{f['name']}/result.json")
        assert r['fit_ids']==f['fit_ids'] and r['held_ids']==f['held_ids'] and len(f['fit_ids'])==35 and len(f['held_ids'])==5
        assert not set(f['fit_ids'])&set(f['held_ids'])
        hm.update({i:r['thresholds'] for i in f['held_ids']})
        fixed[f['name']]={str(k):r['thresholds'][k] for k in [4,7]}
    assert len(hm)==40
    cache=Cache(coco,rebuilt);m=cache.metrics(hm);s3=cache.metrics(hm,[i for i in cache.ids if i not in [155,86]])
    assert (m['TP'],m['FP'])==(1962,2306) and (s3['TP'],s3['FP'])==(1802,2099)
    write_json(RF/'reference_reproduction.json',dict(at=now(),status='PASS',images=40,raw_cache_hashes=hashes,
        exact_record_reconstruction=details,C2_historical=dict(S0=m,S3=s3),fixed_B0_thresholds=fixed,
        NB2_cap_effect='NOT_EVALUATED: no trained NB2; unchanged rawB0 does not prove unchanged top500 B0 output',new_threshold_search=False))
    original=ROOT/'scripts/skin_multicondition_v1/adapters/rfdetr.py'
    (RF/'adapter_diff.patch').write_text(''.join(difflib.unified_diff(original.read_text('utf8').splitlines(True),(CODE/'adapter.py').read_text('utf8').splitlines(True),fromfile=str(original.relative_to(ROOT)),tofile=str((CODE/'adapter.py').relative_to(ROOT)))),encoding='utf8')
    checks=read_json(RF/'training_checks.json')
    init=read_json(RF/'initialization_report.json');dry=read_json(RF/'dryrun.json')
    steps=read_jsonl(UF/'dryrun_steps.jsonl')
    assert len(steps)==12 and all(np.isfinite(r['loss']) for r in steps)
    assert all(r['grad_norm'] is not None for r in steps if not r['skipped'])
    checks.update(status='RESOURCE_NOT_READY',checks=dict(
        mapping_pretrained=dict(status='PASS',init_sha256=init['init_sha256'],head=init['head_shape'],criterion_classes=init['criterion_classes'],canonical_targets=list(range(8)),unused_negative_logit=8,fresh_class_heads=True),
        forward_backward=dict(status='PASS_WITH_AMP_SKIPS',finite_loss_windows=12,finite_successful_gradients=10,AMP_skips=2,note='two initial overflow skips lowered scale65536->16384; not a nonfinite successful update'),
        geometry=dict(status='PASS',evidence='geometry_checks.json'),
        full_context=dict(status='PASS',evidence='geometry_checks.json + byte-identical pool/order'),
        accumulation=dict(status='IMPLEMENTED_NOT_RUNTIME_VERIFIED',semantics='weighted native per-microbatch normalized loss/4 once; backward four times',evidence='engine.py + installed training/module_model.py automatic optimization'),
        EMA=dict(status='UPDATES_OBSERVED_RELOAD_NOT_VERIFIED',updates=12,successful_parameter_updates=10),
        resume=dict(status='NOT_RUN_RESOURCE_STOP',code='qa.py candidate; not certified'),
        native_limits=dict(status='CONFIG_VERIFIED_FORWARD_POSTPROCESS_NOT_RUN',queries=300,training_groups=13,num_select=500,not_equivalent_to_YOLO_cap2000=True),
        density=dict(status='PASS_WITH_KNOWN_LIMIT',max_GT=345,views_over_queries=2,scheduled_views_over_queries=300,evidence='query_density.csv'),
        C2_reproduction=dict(status='PASS',evidence='reference_reproduction.json')),
        pending=['gradient-accumulation numerical equivalence','EMA export/reload','full-state resume continuation equivalence','RF-DETR postprocessor/padding runtime test'],
        main_gate='FAIL_RESOURCE; no main, no scoring, no model quality verdict')
    write_json(RF/'training_checks.json',checks)
    env=read_json(RF/'environment.json');import rfdetr
    pkg=Path(rfdetr.__file__).parent
    assert all(sha(pkg/p)==h for p,h in env['package_files'].items())
    write_json(RF/'protected_check_final.json',dict(at=now(),**protected_check(),RFDETR_package_sources='UNCHANGED',raw_cache_files=len(hashes)))
    write_json(RF/'cpu_sessions.json',[dict(name='CPU_completion_checks',wall_seconds=time.perf_counter()-t,process_CPU_seconds=time.process_time()-ct,status='PASS',earlier_preparation_CPU_seconds=None,
        note='exact CPU accounting for earlier preparation/dryrun was not instrumented; no CPU2h utilization claim')])
    print('CPU_PREFLIGHT_PASS',time.perf_counter()-t,flush=True)

if __name__=='__main__':main()
