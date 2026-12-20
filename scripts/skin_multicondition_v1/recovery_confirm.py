"""RR06: confirm the frozen inference profile on existing seed checkpoints; no training."""
import gc
import numpy as np
import torch

from .common import ROOT, DATA, REPORT, RUNS, GROUPS, now, sha, read_json, read_jsonl, write_json, jsonl, gpu_lock
from .recall_recovery import RR, CFG, Predictor, capped, read_bgr, choose_point, operating
from .evaluation.evaluator import fit_thresholds, validate_predictions, coco_metrics
from .pipeline_ablation import load_classifier, classify_boxes, fuse
from .recovery_review import bootstrap


def main():
    assert read_json(RR/'finetune_eligibility.json')['status']=='SKIPPED_WITH_REASON'
    aux=read_json(RR/'aux_selection.json'); assert aux['status']=='COMPLETE'
    assert read_json(RR/'visual_qa.json')['status']=='PASS'
    cfg=read_json(CFG); selection=read_json(RR/'inference_selection.json')['selected']; name=selection['profile']; cap=selection['cap']
    det=read_json(RR/'profiles'/f'{name}_cap{cap}_metrics.json'); base=read_json(RR/'profiles/B0_cap500_metrics.json')
    clf_id=aux['classifier_run_id']; final=aux['details'][clf_id] if clf_id else det
    profile=read_json(RR/'profiles'/f'{name}.json')['profile']; coco=read_json(DATA/'coco/val.json')
    confirm_protocol=dict(at=now(),profile=profile,global_cap=cap,classifier_run_id=clf_id,seeds=[42,43],
       selection_frozen=True,search_additions=0,rule='Keep seed44 rule-selected research candidate; report seed deltas and group bootstrap. Claim IMPROVED only with positive CI and both confirmation recall gains >0; otherwise INCONCLUSIVE. If seed44 did not pass, retain B0 and skip confirmation.',
       thresholds='Per-seed val max-F1 with same fixed multiplier grid and each seed B0 FP budget; no profile/recipe search')
    write_json(RR/'confirmation_protocol.json',confirm_protocol)
    checks=[]
    if name!='B0':
        with gpu_lock('RR06_existing_seed_confirmation'):
            for seed in [42,43]:
                rid=f'skin_multicondition_v1_yolo26s_A_s{seed}_full_'+('20261110_01' if seed==42 else '20261111_01')
                weight=RUNS/rid/'weights/best.pt'; model=load_classifier(clf_id) if clf_id else None
                baseline=Predictor(weight,dict(imgsz=1280,tile=None,cap=500))
                baseline_records=[baseline.predict(im)[0] for im in coco['images']]
                baseline.model.model._forward_pre_hooks.clear(); del baseline; gc.collect(); torch.cuda.empty_cache()
                bp=operating(coco,baseline_records,fit_thresholds(coco,baseline_records,'val'))
                candidate=Predictor(weight,profile); records=[]
                for im in coco['images']:
                    rec,_=candidate.predict(im); rec=capped([rec],cap)[0]
                    if model is not None:
                        rgb=read_bgr(DATA/im['file_name'])[:,:,::-1].copy()
                        q=classify_boxes(model,rgb,[p['bbox_xyxy'] for p in rec['predictions']]); rec=fuse([rec],q)[0]
                    records.append(rec)
                candidate.model.model._forward_pre_hooks.clear(); del candidate,model; gc.collect(); torch.cuda.empty_cache()
                cp,grid=choose_point(coco,records,bp['FP_per_image'])
                ba=coco_metrics(coco,validate_predictions(coco,baseline_records,500),500)
                ca=coco_metrics(coco,validate_predictions(coco,capped(records,500),500),500)
                jsonl(RR/'predictions'/f'confirmation_s{seed}_B0.jsonl',baseline_records)
                jsonl(RR/'predictions'/f'confirmation_s{seed}_candidate.jsonl',records)
                check=dict(seed=seed,run_id=rid,weights_sha256=sha(weight),baseline=bp,candidate=cp,grid=grid,
                           baseline_AP500=ba,candidate_AP500=ca,recall_gain=cp['micro_recall']-bp['micro_recall'] if cp else None)
                checks.append(check); write_json(RR/f'confirmation_seed{seed}.json',check)
                print(now(),'seed',seed,'recall gain',check['recall_gain'],flush=True)
    ci=bootstrap(base['per_image'],final['per_image'])
    quality='NOT_IMPROVED' if name=='B0' else 'IMPROVED' if not ci['contains_zero'] and ci['recall_delta_CI95'][0]>0 and all(c['recall_gain'] is not None and c['recall_gain']>0 for c in checks) else 'INCONCLUSIVE'
    write_json(RR/'final_bootstrap.json',ci)
    thresholds=final['point']['thresholds']; write_json(RR/'selected_thresholds.json',dict(thresholds=thresholds,source='validation only',at=now()))
    bundle=dict(at=now(),status='FROZEN_BEFORE_TEST',version='skin_multicondition_v1_rr1',quality_outcome=quality,
        detector_run_id=cfg['detector_run_id'],weights=cfg['weights'],weights_sha256=sha(cfg['weights']),profile=profile,output_cap=cap,
        classifier_run_id=clf_id,classifier_weights=str(RUNS/clf_id/'best.pt') if clf_id else None,
        classifier_sha256=sha(RUNS/clf_id/'best.pt') if clf_id else None,thresholds=thresholds,
        thresholds_sha256=sha(RR/'selected_thresholds.json'),config_sha256=sha(CFG),dataset_manifest_sha256=sha(DATA/'manifest.jsonl'),
        validation_annotations_sha256=sha(DATA/'coco/val.json'),plan_sha256=cfg['plan_sha256'],
        code_hashes={str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'scripts/skin_multicondition_v1').rglob('*.py')},
        limits=['Research candidate; no proven selfie-domain accuracy','Source annotation completeness unverified',
                'Groups inferred, not confirmed patients','Validation reused for development and thresholds','Scores uncalibrated; no diagnosis/severity/area claims'])
    write_json(RR/'selected_bundle_manifest.json',bundle)
    write_json(RR/'gate.json',dict(at=now(),execution_status='COMPLETE',quality_outcome=quality,
               bundle_sha256=sha(RR/'selected_bundle_manifest.json'),seed_checks=checks,bootstrap=ci,
               test_read=False,RR04=read_json(RR/'finetune_eligibility.json'),RR05_classifier=clf_id))
    lines=['# Recall recovery — final decision','',f"Outcome: {quality}; selected {name}, output cap {cap}, classifier {clf_id or 'none'}.",
        f"Baseline recall {base['point']['micro_recall']:.5f}; candidate {final['point']['micro_recall']:.5f} at FP budget {base['FP_budget']}.",
        f"Baseline AP500 {base['AP500']['AP50_95']:.5f}; candidate {final['AP500']['AP50_95']:.5f}.",
        f"Seed confirmation recall gains: {[(c['seed'],c['recall_gain']) for c in checks]}; bootstrap {ci}.",
        'Cap effects: cap_audit.json. Matched-cap resolution/tiling effects: inference_comparison.csv and profiles/*_metrics.json.',
        'Fine-tuning decision: finetune_eligibility.json. No new classifier/OOF training in RR.',
        'Classifier comparison: pipeline_ablation.csv and aux_selection.json. Remaining errors/label candidates: remaining_errors.md, label_review_candidates.csv.',
        'Latency and VRAM measured for every profile; no agreed business latency limit. This is not proof of clinical quality.',
        'Frozen bundle and validation thresholds saved before historical test. No test result used for selection.']
    (RR/'FINAL_DECISION.md').write_text('\n\n'.join(lines)+'\n',encoding='utf-8')
    print('RR06 COMPLETE',quality,flush=True)


if __name__=='__main__': main()
