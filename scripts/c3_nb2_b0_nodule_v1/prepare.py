"""Lock all policy/code/source evidence before any candidate metric exists."""
import ast
import importlib.metadata as md
import subprocess
from .common import *

def main():
    assert not RF.exists(),'new round already exists; preserve existing artifacts'
    for d in [CF,RF,CODE]:d.mkdir(parents=True,exist_ok=True)
    with session('prepare_and_lock') as check:
        for p in CODE.glob('*.py'):ast.parse(p.read_text('utf8'))
        request=(Path.home()/'.codex'/'attachments'/'36a2f1e5-8e4f-497d-b745-eb98a502c9f5'/'Pasted text.txt')
        (CF/'user_request.txt').write_bytes(request.read_bytes())
        coco=read_json(DATA/'coco/val.json');ids=sorted(im['id'] for im in coco['images']);folds=read_json(FOLDS)['folds']
        assert len(ids)==40 and len(folds)==8
        assert sorted(i for f in folds for i in f['held_ids'])==ids
        assert all(len(f['fit_ids'])==35 and len(f['held_ids'])==5 and not set(f['fit_ids'])&set(f['held_ids']) for f in folds)
        old=read_json(NB/'metrics.json');assert old['status']=='COMPLETE'
        assert read_json(NB/'decision.json')['status']=='TRADEOFF'
        assert (old['metrics']['NB2_detector']['S0']['per_class'][7]['TP'],old['metrics']['NB2_detector']['S0']['per_class'][7]['FP'])==(46,118)
        train=read_json(NB/'training_summary.json');inf=read_json(NB/'inference_summary.json');c2=read_json(ROOT/'configs/c2_ft2_b0_routing_v1/protocol.json')
        assert train['status']=='COMPLETE' and train['candidate_sha256']==inf['candidate_sha256']
        checkpoints=dict(NB2=dict(path=train['candidate_checkpoint'],sha256=train['candidate_sha256'],provenance='completed EMA60 seed2026 metadata only; checkpoint not opened'),
            B0=c2['checkpoints']['B0'],FT2_control_only=c2['checkpoints']['FT2'])
        raw={};missing=[]
        for source,d in RAW_DIRS.items():
            for iid in ids:
                p=d/f'{iid}.npz'
                if p.is_file():raw[p.relative_to(ROOT).as_posix()]=sha(p)
                else:missing.append(str(p.relative_to(ROOT)))
        inventory=read_json(NB/'evidence_inventory.json')['artifacts']
        provenance={p.replace('\\','/'):d['sha256'] for p,d in inventory.items()}
        provenance.update({p.replace('\\','/'):h for p,h in read_json(NB/'additional_protection.json')['hashes'].items()})
        assert all(p in provenance and provenance[p]==h for p,h in raw.items()),'raw cache provenance mismatch'
        for checkpoint in checkpoints.values():
            p=checkpoint['path'].replace('\\','/')
            if p.startswith(ROOT.as_posix()+'/'):p=p[len(ROOT.as_posix())+1:]
            assert provenance.get(p)==checkpoint['sha256'],('checkpoint metadata mismatch',p)
        known=dict(hypothesis_is_post_validation=True,origin='formed after viewing NB2 validation; not independent confirmation',
            NB2_detector_hypertrophic_S0=dict(TP=46,FP=118,AP50_95=old['AP']['NB2_detector']['S0']['per_class']['hypertrophic_scar']['AP50_95']),
            NB2_system_hypertrophic_S0=old['metrics']['NB2_system']['S0']['per_class'][7],
            C2_historical_nodule_S0=old['metrics']['C2_historical']['S0']['per_class'][4],
            prior_NB2_decision='TRADEOFF',prior_NB2_system_S0=old['metrics']['NB2_system']['S0'],
            prior_B0_top500_loss=read_json(NB/'B0_cap_comparison_summary.json'),
            prior_NB2_latency_ms=read_json(NB/'latency.json')['NB2_system_ms'],
            prior_audit='c2_operating_point_audit_v1: refit can shift six primary thresholds without changing raw boxes; operational TP gains and AP gains must be distinguished')
        protocol=dict(at=now(),version=VERSION,request_sha256=sha(request),checkpoints_by_metadata=checkpoints,
            checkpoints_opened=False,GPU_forbidden=True,raw_source_hashes=raw,known_before_design=known,
            raw_provenance='all120 raw hashes must match completed NB2 inventory/additional_protection; checkpoint hashes crosschecked in metadata only',
            single_new_routing=True,systems=dict(C2_control=dict(primary='FT2',classes=[0,1,2,3,5,6],B0=[4,7]),
                NB2_control=dict(primary='NB2',classes=[0,1,2,3,5,6],B0=[4,7]),C3=dict(primary='NB2',classes=[0,1,2,3,5,6,7],B0=[4])),
            merge=dict(union_order='primary P0 flattened proposals then B0 P0 proposals, preserve raw order',
                score_floor=.001,native='reuse saved native outputs, no decoder change; RF-DETR300 queries/top500 query-class pairs; YOLO nativecap2000; not equivalent',
                geometry='reuse exact saved remap/clipping/full+1920 overlap25%; validate windows',NMS='unmodified merge_trace torchvision CPU batched_nms class-aware IoU.70',
                intermediate_cap=2000,global_topk=500,ties='same historical NMS/kept order and stable descending score sort',GT_used_for_routing=False),
            thresholds=dict(fixed_class=4,fixed_source='C2 historical matching fold; full40 uses historical full theta4',fit_classes=[0,1,2,3,5,6,7],
                algorithm='reuse nb2 evaluate_01.search, only fixed={4:theta4}; bind result provenance OUT to current report directory in this process',
                objective='unmodified V4 Objective against B0 historical thresholds evaluated on fit IDs only',
                grid='65 fit-score quantiles +.001/1/F1 and starts up to70/class; nodule singleton',
                starts='uniform .01/.05/.15/.35/.65 plus fit maxF1 projected to grids',rounds_max=6,evaluations_max=21000,
                rank=['feasible','least violation','J','macro_recall','tiny_recall','lowest FP/image','lowest canonical thresholds'],
                folds_sha256=sha(FOLDS),fit=35,held=5,folds=8,unsupported='historical grid .25 for unsupported free class, report support explicitly',
                full40='one fit per A/B/C solely to report unchanged four-part legacy gate; never enters Q1/Q2 or selection'),
            scopes=dict(S0='merged-held40,primary',S3='remove155/86 from held,keep original fold thresholds,no refit,not independent'),
            metrics=dict(matching='historical Cache score-ordered class-wise greedy IoU.5',AP='historical coco_metrics from pre-threshold globaltop500',
                tiny='historical size_bin sqrtbboxarea*1280/longside<8,unchanged gate recall',
                tiny_precision='diagnostic:matched tinyGT TP/(matched tinyGT TP+unmatched predicted-tiny FP),legacy classwise matching',
                tiny_AP='diagnostic:COCOeval per-image boxes scaled to1280longside,area[0,64),ignore non-tiny GT/out-of-area unmatched predictions;not standard COCOsmall;prethreshold top500;never used for fitting/gates',
                report=['recall','tiny recall/precision/AP','precision','FP/image','AP50','AP50-95','macroF1','per-class TP/FP/FN/AP','GT transitions image/group/size']),
            decision=dict(epsilon=1e-12,
                Q1=dict(reference='NB2_control with same seven-threshold fitting',S0_hyp_TP_delta_min=3,S0_hyp_AP50_95_delta='strictly>0',
                    S0_hyp_precision_delta_min=-.02,S3_hyp_TP_delta='strictly>0',S3_hyp_AP50_95_delta='strictly>0',
                    FP='report separately; a TP/AP routing gain can add FP and must not be called a no-cost gain',
                    rationale='practical +3TP threshold consistent with prior operating-point audit, not significance evidence'),
                Q2=dict(references=['C2_control','C2_historical'],all_required=True,recall_delta_min=.01,tiny_delta_min=.02,precision_delta_min=0,FP_per_image_delta_max=0,
                    AP50_95_delta_min=0,protected_classes=[4,7],protected_TP_delta_min=0,protected_precision_delta_min=-.02,
                    other_class_recall_delta_min=-.02,S3_recall_and_tiny_delta='both strictly>0'),
                matrix=[dict(status='INSUFFICIENT_CACHE',condition='required raw cache absent before merge'),dict(status='TECHNICAL_FAILURE',condition='cache/integrity/reproduction/algorithm/numerical failure'),
                    dict(status='PROMISING_FOR_CONFIRMATION',condition='valid and Q2 true (Q1 separately reported)'),
                    dict(status='ROUTING_GAIN_BUT_SYSTEM_TRADEOFF',condition='valid and not Q2 and Q1 true'),dict(status='NO_USEFUL_GAIN',condition='valid and not Q2 and not Q1')],
                no_rounding_to_PASS=True,legacy='original gate function and original B0 deployed/full-refit/held-refit anchors, report separately'),
            analysis=dict(nodule='identity before/after NMS/cap/top500; matched GT IDs before and after cap, all A/B/C',
                hypertrophic='TP/FP/AP plus gains/losses vs both controls; do not assume46TP',papule_tiny='per-class and size metrics and GT transitions, no threshold rescue',
                six='bounded2x2 prediction/threshold decomposition C3 vs NB2_control on six shared NB2 classes,S0/S3; no alternative routing'),
            latency=dict(C3_system='NOT_MEASURED',historical_NB2_system_median_ms=known['prior_NB2_latency_ms']['p50'],CPU='measure routing+merge once per image/config,not full-system latency'),
            budget=LIMITS,missing_cache_action='INSUFFICIENT_CACHE; no GPU fallback',no_test45=True,no_train=True,no_checkpoint_load=True,no_serving_commit_push=True)
        write_json(CF/'protocol.json',protocol)
        hashes={p.relative_to(ROOT).as_posix():sha(p) for p in CODE.glob('*.py')}
        hashes.update(raw)
        sources=[DATA/'coco/val.json',FOLDS,ROOT/'configs/nb2_rfdetr_context_v1/execution_addendum_01.json',ROOT/'configs/c2_ft2_b0_routing_v1/protocol.json',
            ROOT/'scripts/nb2_rfdetr_context_v1/infer_01.py',ROOT/'scripts/nb2_rfdetr_context_v1/evaluate_01.py',
            ROOT/'scripts/post_pilot_inference_audit_v1/engine.py',ROOT/'scripts/post_pilot_inference_audit_v1/grid.py',
            ROOT/'scripts/skin_multicondition_v4/cache.py',ROOT/'scripts/skin_multicondition_v4/objective.py',ROOT/'scripts/skin_multicondition_v4/gates.py',
            ROOT/'scripts/skin_multicondition_v1/evaluation/evaluator.py',ROOT/'scripts/skin_multicondition_v1/error_analysis.py']
        for d in [NB,C2,ROOT/'reports/c2_operating_point_audit_v1']:
            sources.extend(p for p in d.rglob('*') if p.is_file() and p.suffix in ['.md','.json','.csv','.jsonl','.npz'])
        for p in sources:hashes[p.relative_to(ROOT).as_posix()]=sha(p)
        # Historical records and fold threshold anchors, never model weight files.
        for model_dir in ['reports/post_pilot_inference_audit_v1/threshold_search','reports/ft2_shifted_context_v1/threshold_search']:
            for p in (ROOT/model_dir).rglob('result.json'):hashes[p.relative_to(ROOT).as_posix()]=sha(p)
        for p in [ROOT/'reports/full_train_lr_pilot_v1/validation/B0/predictions.jsonl',ROOT/'reports/ft2_shifted_context_v1/validation/FT2/predictions.jsonl']:
            hashes[p.relative_to(ROOT).as_posix()]=sha(p)
        changed=subprocess.check_output(['git','ls-files','-m'],cwd=ROOT,text=True).splitlines()
        user_hashes={p:sha(ROOT/p) for p in changed};hashes.update(user_hashes)
        write_json(RF/'protected_files.json',dict(at=now(),hashes={k:v for k,v in hashes.items() if VERSION not in k},user_modified=user_hashes,
            checkpoint_content_not_read=True))
        hashes[(CF/'protocol.json').relative_to(ROOT).as_posix()]=sha(CF/'protocol.json')
        hashes[(CF/'user_request.txt').relative_to(ROOT).as_posix()]=sha(CF/'user_request.txt')
        lock=dict(at=now(),status='LOCKED',hashes=hashes,protocol_sha256=sha(CF/'protocol.json'),missing_raw=missing,checkpoints_by_metadata=checkpoints,
            packages={k:md.version(k) for k in ['numpy','torch','torchvision','pycocotools']},source_report='NB2 continuation_01 COMPLETE; original NB2 TRADEOFF unchanged',
            git_status=subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True))
        lock['content_sha256']=digest(lock);write_json(RF/'protocol_lock.json',lock)
        if missing:
            write_json(RF/'decision.json',dict(status='INSUFFICIENT_CACHE',missing_raw=missing,GPU_seconds=0))
        check();print('LOCKED',len(raw),'raw caches','missing',len(missing),flush=True)

if __name__=='__main__':main()
