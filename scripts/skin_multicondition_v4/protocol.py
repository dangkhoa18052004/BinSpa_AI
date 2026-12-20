from .common import *
from .data import settings

def main():
    assert read_json(REPORT/'teacher_coverage.json')['status']=='PASS'
    assert not (CONFIG/'protocol.json').exists()
    cfg=dict(version='V4',at=now(),weights=str(WEIGHTS),weights_sha256=sha(WEIGHTS),classes=LABELS,
        arms=['R0','R1'],seeds=[42,43,44],epochs=30,samples_per_epoch=380,effective_batch=8,microbatch_policy=[2,1],
        optimizer='AdamW',lr=5e-5,weight_decay=.0005,betas=[.9,.999],lrf=.01,gradient_clip=10,AMP=True,
        milestones=list(range(3,31,3)),optimizer_steps=1425,accumulation='native batch-scaled detector loss, accumulate exactly8 images; carry pending gradients across epochs; final sample total divisible by8',
        scheduler='linear epoch schedule 1 - epoch/30*(1-.01), zero warmup, same native E2ELoss epoch update',
        augmentation=vars(settings()),sample_manifest_sha256=sha(REPORT/'sample_manifest.jsonl'),pool_sha256=sha(REPORT/'virtual_pool.jsonl'),
        validation_profile=dict(head='one2one',imgsz=1280,tile=1920,cap=2000),output_cap=500,
        KD=dict(teacher='B0 frozen eval no_grad; external to student/optimizer/EMA/checkpoint',classes=PROTECTED,thresholds=THRESHOLDS,IoU=.5,cap=2000,roi_size=3,aligned=True,sampling_ratio=-1,normalize='channel L2 eps1e-6',reduction='sum channel / mean spatial / mean levels / mean GT per class / mean present protected classes',lambda_max=.1,ramp_optimizer_steps=143,lambda_formula='.1*min(completed_optimizer_steps/143,1)',batch_scale='B*lambda*KD added once to sum(native E2ELoss vector)',empty='zero KD, supervised detector unchanged'),
        checkpoint=dict(eligible='all V3.1 quality gates versus B0, maxJ then macroRecall then lowerFP then earlier epoch',diagnostic='minimum original V3.1 Objective normalized feasibility violation then maxJ then earlier epoch; diagnostic never implies gate passed',keep=['last','best_eligible_if_any','best_diagnostic']),
        threshold_search=dict(source='V3.1 AST-extracted pure Objective/gate plus exact isolated Cache',quantiles=65,max_thresholds=70,starts=6,rounds=6,max_vector_evaluations=21000,initials=[.01,.05,.15,.35,.65,'fit-only maxF1'],ties='identical V3.1 lexicographic ranking'),
        confirmation='both arms43/44 iff seed42 any arm full gate pass and remaining budget sufficient for all4 runs; seed42 fixed deployment seed',
        crossfit=dict(groups=8,held_fit='held scores and labels excluded from threshold search',checkpoint_reselection=False,bootstrap=2000,seed=2026),
        budget=dict(GPU_hours=12,new_GiB=12,reserve_GiB=10,pilot_epochs_per_arm=2),
        checks=dict(resume_max_abs=1e-6,resume_rtol=1e-5,eval_feature_atol=1e-6,zeroKD_update_atol=1e-6,teacher_hash_equal=True),
        pilot_stop='nonfinite / no KD gradient signal entire pilot / weighted KD gradient >GT gradient on majority measured batches; never adjust lambda by val',
        student_export='pure native YOLO model only, no registered teacher/hook/KD criterion',test_used=False,active_serving_change=False,
        limitations=['Repeated development validation and checkpoint/threshold selection optimism','Eight inferred groups, not verified patients','Only32 nodule validation GT; no independent clinical validation'])
    write_json(CONFIG/'protocol.json',cfg)
    write_json(REPORT/'protocol_lock.json',dict(at=now(),sha256=sha(CONFIG/'protocol.json'),before_pilot=True,source_hashes={str(ROOT/'scripts/skin_multicondition_v3_1'/f):sha(ROOT/'scripts/skin_multicondition_v3_1'/f) for f in ['cache.py','search.py','finalize.py']},implementation_status='protocol locked; technical code must pass checks and be frozen before full runs'))
    task(5,'DONE','protocol.json and protocol_lock.json; fixed before pilots or validation selection')

if __name__=='__main__':main()
