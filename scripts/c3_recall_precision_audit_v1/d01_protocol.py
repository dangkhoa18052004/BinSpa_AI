"""D01: lock audit protocol before any new error table is computed."""
from .common import *

PROTOCOL = dict(
    version=VERSION, plan=str(PLAN.relative_to(ROOT)), plan_sha256=None,
    reference=dict(R='C3 S1T1 seed2026 (canonical, not best)', repeat_check=[43, 44], no_ensemble=True, no_winner=True,
                   data='VAL40 merged held (fit35/held5 x8 folds); VAL38 drops 155,86 without refit'),
    matching=dict(evaluator='scripts.skin_multicondition_v4.cache.Cache (unchanged)', IoU=.5, rule='per image+class, preds by descending score (stable), each takes unused GT with max IoU>=.5',
                  tiny='lt8px: sqrt(w*h)*1280/max(W,H)<8 (size_bin)', tile_size_column='explanatory only'),
    stages=['observed_raw', 'routed', 'NMS', 'S1', 'operating(held threshold)'],
    FN_order=['MATCH_COMPETITION', 'BELOW_THRESHOLD', 'SELECTOR_REMOVED', 'NMS_REMOVED', 'ROUTING_REMOVED', 'WRONG_CLASS_CANDIDATE',
              'LOCALIZATION_NEAR_MISS', 'NO_MATCHING_CACHED_PROPOSAL'],
    FN_definitions=dict(
        MATCH_COMPETITION='same-class S1 box with score>=t and IoU>=.5 exists, matched to another GT',
        BELOW_THRESHOLD='same-class S1 box IoU>=.5 exists, all below held t',
        SELECTOR_REMOVED='no same-class IoU>=.5 in S1 but present in NMS keep',
        NMS_REMOVED='not in NMS keep but present in routed raw',
        ROUTING_REMOVED='same-class IoU>=.5 only in routing-removed source (NB2 class4 or B0 classes!=4)',
        WRONG_CLASS_CANDIDATE='no same-class IoU>=.5 in any observed raw (routed or removed); some other-class observed raw box IoU>=.5',
        LOCALIZATION_NEAR_MISS='no observed raw box of any class with IoU>=.5; some with .1<=IoU<.5',
        NO_MATCHING_CACHED_PROPOSAL='rest'),
    FN_secondary_flags=['best IoU and score per stage (same class)', 'best other-class observed IoU/class/score', 'band of best S1 same-class score vs t',
                        'query-level: max same-class sigmoid over all 300 queries x passes with IoU>=.5 (beyond native top500 cut)',
                        'query-level class-agnostic: any query box IoU>=.5', 'wrong-class box is itself an operating FP',
                        'GT fully inside a tile1920 window; side in full1280 px; side in tile input px'],
    query_level_note='saved logits cover all 300 queries; diagnostic upper bound only, never a deployable metric; B0 has no query-level cache',
    FP_order=['DUPLICATE_ON_MATCHED_SAME_CLASS_GT', 'OVERLAP_OTHER_CLASS_GT', 'NEAR_GT_MISLOCALIZED', 'UNMATCHED_UNVERIFIED'],
    FP_definitions=dict(DUPLICATE_ON_MATCHED_SAME_CLASS_GT='IoU>=.5 with a same-class GT already matched',
                        OVERLAP_OTHER_CLASS_GT='IoU>=.5 with a GT of another class (and not duplicate)',
                        NEAR_GT_MISLOCALIZED='.1<=IoU<.5 with any GT', UNMATCHED_UNVERIFIED='rest: no GT IoU>=.1; NOT a verified negative'),
    FP_nonTarget='flag overlap with author nevus/other polygons from reports/c2_label_lineage_audit_v1/annotation_lineage.csv (val, target False): IoU>=.1 or inside>=.8; flag only, never relabelled',
    confusion='class-agnostic one-to-one greedy (score desc, IoU>=.5) of operating predictions; diagnostic only',
    counterfactuals=dict(rule='same held thresholds; re-run Cache matching; report gains/losses by GT id and FP delta',
                         variants=['NMS_keep_without_S1 (all keep)', 'routed_raw_without_NMS (no S1, no NMS)'],
                         note='raw cut = native top500/pass (RF) and 2000/pass (B0)'),
    score_bands=dict(multipliers=[.25, .5, .75, 1.], per='class and image held threshold', report='marginal TP/FP and precision per band; never chosen as threshold'),
    proposal_recall=dict(IoU=.5, variants=['same-class observed raw', 'class-agnostic observed raw', 'same-class query-level', 'class-agnostic query-level']),
    seed_overlap='per annotation FN count over 3 seeds (0..3) and primary group agreement; nodule B0 identical across seeds',
    bootstrap=dict(unit='inferred group (8 folds)', reps=2000, seed=2026, keep='all images/predictions/GT of a group together', note='8 groups: CI limited'),
    VAL38='drop 155,86 from held; same thresholds; sensitivity only',
    target_groups=dict(papule='class2 all sizes', tiny_RF='lt8px of classes 0,1,2,3,5,6,7', hypertrophic='class7', atrophic='class6',
                       RF_all='classes 0,1,2,3,5,6,7', nodule='class4 (B0; scoped report only)'),
    panel=dict(seed=2026, max=120, quotas=dict(papule_FN=24, papule_FP=24, tiny_other_FN=24, hypertrophic_FNFP=16, atrophic_FNFP=16, nodule_FNFP=16),
               FN_FP_split='half FN half FP where both exist', sampling='rank = sha256("c3rpa|<quota>|<id>"); per image sort by rank; round-robin over images ordered by their min rank',
               panes='context (GT/pred box with 6x margin, >=256px) + detail (2x margin) at source resolution, nearest-free resize only for display; no super-resolution',
               notes='non-expert visual notes only: blur, box/crop, color, duplicate shape; no diagnosis, no label change'),
    train_side=dict(no_new_inference=True, items=['train GT counts by class/size', 'RF pool exposure by class/size/view from sample_order x pool_manifest',
                                                    'object side in model input px (train view scale vs inference full/tile scale)', 'class co-location/overlap pairs in train'],
                    forbidden='no search of train images similar to val cases'),
    decision_rules=dict(
        evidence_floor='each signal in >=2/3 seeds and >=3 images; numerators/denominators/images reported',
        A_ranking='BELOW_THRESHOLD >=50% of target-group FN AND marginal precision of band [.5t,t) < operating precision of that group AND train-side signal naming a specific loss/sampling change',
        B_tiny_scale='>=30% of tiny_RF FN have no same-class hit in observed raw (primary in WRONG_CLASS/LOCALIZATION/NO_PROPOSAL) AND train vs inference scale gap evidence AND difference to closed crop/tiling branches',
        C_wrong_class='WRONG_CLASS_CANDIDATE >=20% of target-group FN AND >=50% of those in one class pair AND one-to-one confusion support',
        D_postprocess='counterfactual at same thresholds nets >= +45 TP (0.01 x 4491 GT) with precision not decreasing, not explained by unobserved floor/top-k',
        E_label_review='UNMATCHED_UNVERIFIED or nonTarget overlap is the largest FP group -> review design only, no training',
        tie='most explicit train-side evidence and not refuted before; then papule, then tiny RF; one branch only',
        none='NO_TRAIN_JUSTIFICATION_YET with exact missing measurement'),
    closed_history=['NB1/FT1/FT2 pools', 'RR-B context expansion (c2_b0_context_ab_v1)', 'crop768/grid768 scale (D2/D3/LR pilot)', 'routing variants C1/C2/C3',
                    'threshold sweeps/T1 budgets/matched FP budget', 'S1 selector', 'NMS/cap (<=3% of C2 FN)', 'classifier/re-scorer P17-P19', 'more seeds/epochs/LR rescue'],
    budget=dict(CPU_wall_seconds=10800, GPU_seconds=0, artifact_bytes=2*2**30, reserve_bytes=15*2**30),
    invariants=['no label/split edits', 'no test45', 'no API/demo/serving change', 'no cloud API', 'no checkpoint load', 'no overwrite of COMPLETE artifacts', 'no commit/push'])


def main():
    out = CF/'AUDIT_PROTOCOL.json'
    assert not out.exists() and not (RF/'FN_BY_ANNOTATION.csv').exists()
    PROTOCOL['plan_sha256'] = sha(PLAN); PROTOCOL['locked_at'] = now(); PROTOCOL['status'] = 'LOCKED'
    write_once(out, PROTOCOL)
    write_once(RF/'AUDIT_PROTOCOL.sha256.json', dict(path=str(out.relative_to(ROOT)), sha256=sha(out), at=now()))
    print(sha(out))


if __name__ == '__main__':
    main()
