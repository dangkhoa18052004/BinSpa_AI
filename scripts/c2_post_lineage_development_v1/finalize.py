"""Final step: evidence inventory (reused vs new), protected-file check, cost summary.
python -m scripts.c2_post_lineage_development_v1.finalize"""
from .common import *

REUSED = [
    dict(item='Lineage polygon -> B0/FT2 targets, NO_TECHNICAL_DEFECT_FOUND', source='reports/c2_label_lineage_audit_v1/lineage_checks.json', use='not redone'),
    dict(item='Near-duplicate candidates 155~256, 86~68 (pHash distance 4)', source='reports/skin_multicondition_v1/data_audit.json', use='IDs/splits re-confirmed from manifest; identity not assessed'),
    dict(item='Panels ND_155_256, ND_86_68', source='reports/c2_label_lineage_audit_v1/panel/', use='not regenerated; no face/identity judgement made'),
    dict(item='C2 vs B0 merged-held / full40 metrics, routing mechanism', source='reports/c2_ft2_b0_routing_v1/', use='S0 reference values'),
    dict(item='Seed 43/44 metrics and stability rule (5 locked conditions)', source='reports/c2_seed_stability_v1/', use='S0 reference values; same 5 conditions reused per subset'),
    dict(item='Residual FN/FP taxonomy (score-ranking dominant)', source='reports/c2_residual_error_audit_v1/', use='context for design only'),
    dict(item='FT1 / FT2 recipes, pools, results', source='reports/b0_ft_nb1_v1/, reports/ft2_shifted_context_v1/, reports/ft2_coverage_design_v1/', use='historical comparison table'),
    dict(item='V4 R0/R1 (B0 init + RR recipe + B0 pool)', source='reports/skin_multicondition_v4/', use='historical comparison; identified as near-replica of arm A'),
    dict(item='D1-D4, LR pilot, post-pilot audit, NB1', source='reports/model_diagnostics_after_v4/, small_lesion_scale_diagnostic/, context_detail_diagnostic/, optimization_stability_diagnostic/, full_train_lr_pilot_v1/, post_pilot_inference_audit_v1/, nb1_parent_context_v1/', use='historical comparison table'),
    dict(item='B0 creation: stage A run, RR-B s42 run (best epoch 7/15), configs', source='runs/skin_multicondition_v1/*, configs/skin_multicondition_v1/recall_recovery_finetune_v1.json, models/candidates/skin_multicondition_v1_rr1/bundle.json', use='historical comparison table'),
    dict(item='LCA-1R design', source='reports/c2_label_lineage_audit_v1/LCA1_DESIGN_REVIEW.md', use='not edited; separate amendment proposal written'),
]
NEW = [
    dict(item='E1 subset sensitivity S0-S3 x 4 models x 2 scopes, per class, per image', outputs=['sensitivity_metrics.csv', 'sensitivity_by_class.csv', 'suspicious_image_contributions.csv', 'suspicious_images_B0class_GT_status.csv', 'S0_reproduction.json', 'e1_decision.json']),
    dict(item='E2 threshold-free nodule/hypertrophic AP trajectories of RR-B s42/43/44 and V4 R0/R1 (V4 AP recomputed from stored predictions)', outputs=['historical_continuation_curves.csv', 'historical_continuation_summary.json']),
    dict(item='E3 pre-train coverage/exposure of arms A and B under the RR sampler', outputs=['pool_design_stats.json', 'pool_design_stats_by_class.csv']),
    dict(item='Checkpoint structure of B0 detector.pt listed via pickletools (no unpickling)', outputs=['protocol.json known_before_lock']),
    dict(item='A/B design lock (document only)', outputs=['configs/c2_post_lineage_development_v1/ab_design_lock.json', 'NEXT_EXPERIMENT_DESIGN.md']),
]


def main():
    lock = assert_locked()
    with cpu_session('finalize'):
        snap = protected_snapshot()
        changed = [p for p, h in snap['inputs'].items() if lock['input_sha256'].get(p) != h]
        changed += [p for p, h in snap['checkpoints'].items() if lock['checkpoint_sha256'][p] != h]
        changed += [p for p, h in snap['user_modified'].items() if lock['user_modified_sha256'][p] != h]
        write_json(RF/'protected_check_final.json', dict(at=now(), inputs=len(snap['inputs']), checkpoints=len(snap['checkpoints']),
                                                         user_modified=len(snap['user_modified']), changed=changed,
                                                         status='UNCHANGED' if not changed else 'CHANGED'))
        design = CF/'ab_design_lock.json'
        sessions = read_json(RF/'cpu_sessions.json')
        write_json(RF/'evidence_inventory.json', dict(
            at=now(), protocol=dict(path=rel(PROTOCOL), sha256=lock['protocol_sha256'], locked_at=lock['locked_at'], amendments=lock['amendments']),
            inputs_sha256=lock['input_sha256'], checkpoints_sha256_hash_only=lock['checkpoint_sha256'],
            design_lock=dict(path=rel(design), sha256=sha(design), note='written after E1-E3 results were known; before any training; this round runs no training'),
            reused=REUSED, new=NEW, cost=dict(GPU_hours=0, CPU_hours=sum(r['seconds'] for r in sessions)/3600, storage=storage())))
        print('FINAL', 'UNCHANGED' if not changed else changed)


if __name__ == '__main__':
    main()
