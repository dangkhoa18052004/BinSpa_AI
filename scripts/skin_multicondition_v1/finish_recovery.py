"""RR06 close the completed branch and freeze validation-only deployment choices before test."""
import csv
import json
from collections import Counter
import numpy as np
import torch

from .common import ROOT, CONFIG, DATA, REPORT, RUNS, now, sha, read_json, read_jsonl, write_json, write_csv, gpu_lock
from .recall_recovery import RR, CFG, capped, read_bgr, choose_point
from .pipeline_ablation import load_classifier, classify_boxes, fuse
from .recovery_review import bootstrap
from .recovery_aux import keep_rr
from .evaluation.evaluator import validate_predictions, coco_metrics
from .error_analysis import classify_errors


def main():
    selection=read_json(RR/'detector_selection.json'); assert selection['status']=='COMPLETE'
    aux=read_json(RR/'aux_selection.json'); assert aux['status']=='COMPLETE'
    assert aux['detector_selection_sha256']==sha(RR/'detector_selection.json')
    assert read_json(RR/'visual_qa.json')['status']=='PASS'
    assert read_json(RR/'G2_finetune.json')['status']=='PASS'
    assert read_json(RR/'finetune_pool_integrity.json')['status']=='PASS'
    base=read_json(RR/'profiles/B0_cap500_metrics.json'); clf_id=aux['classifier_run_id']; cap=selection['cap']
    final=aux['details'][clf_id] if clf_id else selection['metrics']
    checks=selection['confirmation']; pipeline_checks=[]
    runs=[]
    for path in sorted(RUNS.glob('*_rr_ft_*/run_manifest.json')):
        m=read_json(path)
        runs.append(dict(run_id=path.parent.name,status=m['status'],recipe=m.get('recipe'),seed=m.get('seed'),mode=m.get('mode'),
                         actual_epochs=m.get('actual_epochs'),best_epoch=m.get('best_epoch'),AP500=m.get('best_AP500'),
                         peak_reserved_gb=m.get('peak_reserved_gb'),updated_at=m.get('updated_at')))
    assert all(r['status']=='COMPLETE' for r in runs)
    write_csv(RR/'finetune_runs.csv',runs,list(runs[0]))
    seed_metrics=[selection['metrics'],*checks]
    seed_summary={key:dict(mean=float(np.mean(values)),sample_std=float(np.std(values,ddof=1)))
                  for key,values in {
                      'micro_recall':[m['point']['micro_recall'] for m in seed_metrics],
                      'macro_F1':[m['point']['macro_F1'] for m in seed_metrics],
                      'AP500':[m['AP500']['AP50_95'] for m in seed_metrics]}.items()}
    write_json(RR/'finetune_seed_summary.json',dict(at=now(),metrics=seed_summary,seeds=[42,43,44],
               scope='Fine-tuning variation from the same initial checkpoint; deploy seed42 chosen before confirmations'))
    if clf_id and checks:
        coco=read_json(DATA/'coco/val.json'); images={im['id']:im for im in coco['images']}
        with gpu_lock('RR06_final_classifier_confirmation'):
            model=load_classifier(clf_id)
            for check in checks:
                records=capped(read_jsonl(RR/'finetune'/check['run_id']/'predictions.jsonl'),cap); probabilities=[]
                for r in records:
                    rgb=read_bgr(DATA/images[r['image_id']]['file_name'])[:,:,::-1].copy()
                    probabilities.append(classify_boxes(model,rgb,[p['bbox_xyxy'] for p in r['predictions']]))
                fused=fuse(records,np.concatenate(probabilities)); point,grid=choose_point(coco,fused,base['FP_budget'])
                ap=coco_metrics(coco,validate_predictions(coco,capped(fused,500),500),500)
                pipeline_checks.append(dict(seed=check['seed'],point=point,AP500=ap,passes=keep_rr(point,ap['AP50_95'],base)))
        write_json(RR/'classifier_seed_confirmation.json',dict(at=now(),checks=pipeline_checks))
        if not all(c['passes'] for c in pipeline_checks):
            # Frozen rule prefers the simpler detector if the auxiliary model loses robustness.
            clf_id=None; final=selection['metrics']
    ci=bootstrap(base['per_image'],final['per_image'])
    quality=selection['quality_outcome']
    if selection['origin']=='fine_tuned': quality='IMPROVED' if ci['recall_delta_CI95'][0]>0 else 'INCONCLUSIVE'
    thresholds=final['point']['thresholds']
    coco=read_json(DATA/'coco/val.json')
    predictions=RR/'classifier'/f'{clf_id}_predictions.jsonl' if clf_id else selection['predictions']
    gt,fp=classify_errors(coco,capped(read_jsonl(predictions),cap),thresholds)
    errors=dict(at=now(),split='validation',detector_run_id=selection['run_id'],classifier_run_id=clf_id,
                GT_errors=dict(Counter(g['kind'] for g in gt)),FP_errors=dict(Counter(p['kind'] for p in fp)),
                size_recall={size:sum(g['kind']=='TP' for g in gt if g['size']==size)/sum(g['size']==size for g in gt)
                             for size in sorted({g['size'] for g in gt})},
                limitation='Technical error categories relative to source annotations; completeness and clinical labels unverified')
    write_json(RR/'final_error_analysis.json',errors)
    (RR/'final_remaining_errors.md').write_text('# Final candidate remaining errors\n\n'+
        '\n\n'.join(f'{key}: {value}' for key,value in errors.items())+'\n',encoding='utf-8')
    write_json(RR/'selected_thresholds.json',dict(at=now(),thresholds=thresholds,source='validation only; frozen before historical test'))
    cfg=read_json(CFG)
    bundle=dict(at=now(),status='FROZEN_BEFORE_TEST',version='skin_multicondition_v1_rr1',quality_outcome=quality,
        detector_run_id=selection['run_id'],weights=selection['weights'],weights_sha256=sha(selection['weights']),
        profile=selection['profile'],output_cap=cap,classifier_run_id=clf_id,
        classifier_weights=str(RUNS/clf_id/'best.pt') if clf_id else None,classifier_sha256=sha(RUNS/clf_id/'best.pt') if clf_id else None,
        thresholds=thresholds,thresholds_sha256=sha(RR/'selected_thresholds.json'),config_sha256=sha(CFG),
        dataset_manifest_sha256=sha(DATA/'manifest.jsonl'),validation_annotations_sha256=sha(DATA/'coco/val.json'),
        plan_sha256=cfg['plan_sha256'],test_annotations_sha256=sha(DATA/'coco/test.json'),
        code_hashes={str(p.relative_to(ROOT)):sha(p) for p in [*(ROOT/'scripts/skin_multicondition_v1').rglob('*.py'),
                    *(ROOT/'api/candidates/skin_multicondition_v1').glob('*.py'),*(ROOT/'api/candidates/skin_multicondition_v1').glob('*.html')]},
        limits=['Research candidate; selfie-domain accuracy unverified','Annotation completeness unverified','Inferred groups, not verified patients',
                'Validation repeatedly used for development; thresholds optimistic','Uncalibrated scores, no clinical diagnosis/severity/area claims'])
    write_json(RR/'selected_bundle_manifest.json',bundle)
    write_json(RR/'final_bootstrap.json',ci)
    write_json(RR/'gate.json',dict(at=now(),execution_status='COMPLETE',quality_outcome=quality,
        bundle_sha256=sha(RR/'selected_bundle_manifest.json'),bootstrap=ci,detector_seed_confirmation=checks,
        classifier_seed_confirmation=pipeline_checks,classifier_retained=clf_id,test_read=False,
        finetune_runs='finetune_runs.csv; finetune/finalist_selection.json',train_pool='finetune_pool_integrity.json'))
    lines=['# Recall recovery final decision','',f"Outcome: {quality}. Selected detector: {selection['run_id']}; profile {selection['profile']}; output cap {cap}.",
        f"Classifier: {clf_id or 'not retained'}.",
        f"Baseline micro recall {base['point']['micro_recall']:.5f}; candidate {final['point']['micro_recall']:.5f}; FP budget {base['FP_budget']} per image.",
        f"Baseline AP500 {base['AP500']['AP50_95']:.5f}; candidate {final['AP500']['AP50_95']:.5f}.",
        'Cap alone did not pass the locked operating-point rule. Higher resolution and unadapted tiling also failed the rule: inference_comparison.csv.',
        'B5 small-lesion any-class coverage gained 231 GT and lost 76 vs full1280 at cap2000 (+155/1489); this activated training-distribution adaptation.',
        'Fine-tuning: full/tile mixture, train-only parent sampling. Recipes and confirmation are recorded in finetune_runs.csv and finetune/finalist_selection.json; original benchmark was not repeated.',
        f"Paired group bootstrap: {ci}. Confirmation seeds share the same initial pretrained detector checkpoint; they measure fine-tuning variation only.",
        'Group/class/size errors and coverage are saved per candidate. FP labels remain limited by source annotation completeness. See final_remaining_errors.md and label_review_candidates.csv. RR03 remaining_errors.md preserves the earlier inference-only snapshot.',
        'Latency p50/p95 and peak VRAM are measured, with no agreed business latency limit; no realtime claim.',
        'Bundle and thresholds are now frozen before historical test. No test data was used to select model, profile, recipe, cap or thresholds.']
    (RR/'FINAL_DECISION.md').write_text('\n\n'.join(lines)+'\n',encoding='utf-8')
    board=list(csv.DictReader((REPORT/'task_board.csv').open(encoding='utf-8')))
    for r in board:
        if r['task_id'] in ['RR04','RR05','RR06']: r.update(status='DONE',self_check_status='PASS',updated_at=now(),evidence=f'RR gate COMPLETE; {quality}; FINAL_DECISION.md',next_action='P20 historical test with frozen bundle')
        if r['task_id']=='P20': r.update(status='IN_PROGRESS',dependencies='RR06 COMPLETE',updated_at=now(),next_action='Frozen bundle historical test; no tuning')
    write_csv(REPORT/'task_board.csv',board,list(board[0])); print('RR06 COMPLETE',quality,flush=True)


if __name__=='__main__': main()
