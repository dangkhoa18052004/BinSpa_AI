"""CPU-only exact full-VAL40 T1 reproduction and new-image threshold packaging.

No held-fold threshold is selected. This is development calibration, not an
unbiased held/test score. No extra search, altered margins or seed selection.
"""
import subprocess
from .common import *

def main():
    assert not (CF/'bundle.json').exists()
    for p in [CF,RF,UF,CODE,APP]:p.mkdir(parents=True,exist_ok=True)
    files=set(subprocess.check_output(['git','ls-files','-m'],cwd=ROOT,text=True).splitlines())
    for folder in ['api','configs/selfie_v1','scripts/c3_inference_policy_v1','scripts/nb2_rfdetr_context_v1','scripts/c3_s1t1_seed_stability_v1']:
        files.update(p.relative_to(ROOT).as_posix() for p in (ROOT/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts and VERSION not in p.parts)
    for p in [B0,*[checkpoint(s) for s in SEEDS],ROOT/'reports/c3_inference_policy_v1/decision.json',STABILITY/'decision.json']:
        files.add(p.relative_to(ROOT).as_posix())
    write_json(RF/'protected_files.json',dict(at=now(),hashes={p:sha(ROOT/p) for p in sorted(files)}))
    assert sha(B0)==B0_SHA
    protocol=dict(at=now(),status='LOCKED',purpose='localhost research demo,3manual seed choices,no ensemble or winner',
        routing={'NB2':[0,1,2,3,5,6,7],'B0':[4]},selector='exact historical source_budget on full postclassNMS.70;63/437;redistribution;no2000prequota',
        new_image_thresholds='reproduce preexisting fullVAL40 T0/T1 fit separately for3seeds; C2historical FULL nodule anchor; use no heldfold vector',
        search='unchanged historical objective,constraints,grids,starts,rounds,budget,ties; compare exact thresholds/evaluations/grid with existing full fits',
        threshold_scope='full40 development calibration; not independent validation or new held score; never fit at upload time',
        parity=dict(scope='all40validation images x3seeds',box_atol=1e-4,score_atol=1e-6,classes_order='exact',
            reference='frozen cached research S1 records + same packaged FULL threshold; no heldfold threshold in onlineAPI'),
        latency=dict(scope='same40 online parity requests perseed,after2warmups; reportcoldmodel_load,separate infer andend-to-end p50/p95,VRAM',
            includes_B0_online=True,no_cached_B0_for_timing=True),
        UI='upload only,8classboxes/labels/scores,seed andthresholdprofile/timing visible,researchstatement,no quality gate',
        boundaries=['localhost127.0.0.1','no training','no old API/serving edits','no test45','no cloud/deploy','no user app termination','no upload persistence'])
    write_json(RF/'protocol_lock.json',protocol)
    # Imported ONLY in this CPU subprocess: backend disablesCUDA/checkpoint load.
    from scripts.c3_inference_policy_v1.backend import Cache,THRESHOLDS
    import scripts.c3_inference_policy_v1.search as search
    import scripts.nb2_rfdetr_context_v1.evaluate_01 as historical
    search.RF=RF;historical.OUT=RF
    coco=read_json(DATA/'coco/val.json');ids=sorted(im['id'] for im in coco['images']);assert len(ids)==40
    b0=Cache(coco,read_jsonl(ROOT/'reports/full_train_lr_pilot_v1/validation/B0/predictions.jsonl'))
    c2=Cache(coco,read_jsonl(POLICY/'predictions/C2_S0.jsonl'))
    anchor_path=ROOT/'reports/c2_ft2_b0_routing_v1/threshold_search/C2_full/result.json'
    anchor=read_json(anchor_path)['thresholds'];models={};checks={}
    for s in SEEDS:
        pp=read_jsonl(research_records(s));cache=Cache(coco,pp);old=read_json(full_result(s))
        assert old['fit_ids']==ids and old['held_ids']==[] and old['feasibility']['combined_feasible']
        r0=historical.search(coco,pp,cache,b0,ids,[],RF/f'reproduce/seed{s}/T0',{4:anchor[4]})
        expected0=read_json(t0_result(s));assert r0['thresholds']==expected0['thresholds'] and r0['grid_sha256']==expected0['grid_sha256'] and r0['evaluations']==expected0['evaluations']
        r1=search.T1(coco,cache,b0,ids,[],RF/f'reproduce/seed{s}/T1',RF/f'reproduce/seed{s}/T0/grids.json',c2.metrics(anchor,ids))
        assert r1['thresholds']==old['thresholds'] and r1['grid_sha256']==old['grid_sha256'] and r1['evaluations']==old['evaluations']
        assert r1['feasibility']['combined_feasible'] and r1['thresholds'][4]==anchor[4]
        weights=checkpoint(s);assert weights.is_file()
        models[s]=dict(seed=s,name=f'C3 S1T1 · RF-DETR seed{s} + B0 nodule',checkpoint=weights.relative_to(ROOT).as_posix(),checkpoint_sha256=sha(weights),
            recipe='configs/nb2_rfdetr_context_v1/effective_config.json',thresholds=r1['thresholds'],
            threshold_profile='FULL_VAL40_T1_NEW_IMAGE_RESEARCH',threshold_source=full_result(s).relative_to(ROOT).as_posix(),threshold_source_sha256=sha(full_result(s)),
            fit_images=40,held_images=0,fit_feasible=True,fit_calibration_metrics=r1['fit_metrics'],
            threshold_warning='FullVAL40 development fit; not a heldfold vector and not independently validated for newselfies')
        checks[s]=dict(status='PASS_EXACT_REPRODUCTION',T0_grid_and_initials_exact=True,T1_thresholds_exact=True,evaluations_exact=True,
            source_full_fit_SHA256=sha(full_result(s)),nodule_anchor=anchor[4],feasible=True,fit_images=40,held_images=0)
        print('THRESHOLD_PACKAGE',s,'PASS_FULL40',r1['thresholds'],flush=True)
    sources={p.relative_to(ROOT).as_posix():sha(p) for p in [ROOT/'scripts/c3_inference_policy_v1/selector.py',
        ROOT/'scripts/c3_inference_policy_v1/search.py',ROOT/'scripts/nb2_rfdetr_context_v1/infer_01.py',
        ROOT/'scripts/post_pilot_inference_audit_v1/engine.py',ROOT/'scripts/optimization_stability_diagnostic/precision_v1/inference.py']}
    bundle=dict(version=VERSION,at=now(),research_only=True,statement=STATEMENT,stability_status='SEED_SENSITIVE',labels=LABELS,labels_vi=VI,
        models=models,B0=dict(checkpoint=B0.relative_to(ROOT).as_posix(),checkpoint_sha256=B0_SHA,classes=[4],precision='native FP16 fused one2one',internal_cap=2000),
        inference=dict(resolution=1280,full=True,tile=1920,overlap=.25,score_floor=.001,RFDETR_precision='FP32 no TF32',NMS_IoU=.7,
            routing=protocol['routing'],quota_B0=63,quota_NB2=437,output_cap=500,prequota_shared_cap=None,selector='scripts.c3_inference_policy_v1.selector.source_budget'),
        threshold_policy=dict(profile='FULL_VAL40_T1_NEW_IMAGE_RESEARCH',fixed_nodule_anchor_source=anchor_path.relative_to(ROOT).as_posix(),
            fixed_nodule_anchor_sha256=sha(anchor_path),fixed_nodule_threshold=anchor[4],method='unchangedT1',independent_confirmation=False,upload_time_fit=False),
        frozen_source_hashes=sources,protocol_sha256=sha(RF/'protocol_lock.json'))
    write_json(CF/'bundle.json',bundle)
    write_json(RF/'threshold_checks.json',dict(at=now(),status='PASS',models=checks,bundle_sha256=sha(CF/'bundle.json'),protected=protect()))
    print('BUNDLE_READY',CF/'bundle.json',flush=True)

if __name__=='__main__':main()
