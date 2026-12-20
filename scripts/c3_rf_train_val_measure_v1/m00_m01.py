"""M00 inventory + M01 protocol lock (CPU, geometry only; no predictions are read for the protocol)."""
from . import cpu  # noqa: F401
from .common import *
from .geom import gt_rows, pool_windows, image_geometry
import subprocess
import numpy as np

CODE_INPUTS = ['scripts/nb2_rfdetr_context_v1/infer_01.py', 'scripts/nb2_rfdetr_context_v1/adapter.py', 'scripts/nb2_rfdetr_context_v1/engine.py',
               'scripts/nb2_rfdetr_context_v1/main_01.py', 'scripts/nb2_rfdetr_context_v1/common.py', 'scripts/skin_multicondition_v1/adapters/rfdetr.py',
               'scripts/nb1_parent_context_v1/data.py', 'scripts/post_pilot_inference_audit_v1/grid.py', 'scripts/post_pilot_inference_audit_v1/engine.py',
               'scripts/skin_multicondition_v4/cache.py', 'scripts/skin_multicondition_v1/evaluation/evaluator.py', 'scripts/skin_multicondition_v1/error_analysis.py',
               'scripts/skin_multicondition_v1/recall_recovery.py', 'scripts/skin_multicondition_v1/adapters/records.py']
DATA_INPUTS = ['runs/nb2_rfdetr_context_v1/continuation_01/train/final_EMA.pt', 'reports/nb2_rfdetr_context_v1/continuation_01/metrics.json',
               'reports/nb2_rfdetr_context_v1/continuation_01/predictions/NB2.jsonl', 'reports/nb2_rfdetr_context_v1/continuation_01/inference_summary.json',
               'reports/nb2_rfdetr_context_v1/continuation_01/threshold_search/NB2_detector_full/result.json', 'configs/nb2_rfdetr_context_v1/effective_config.json',
               'configs/nb2_rfdetr_context_v1/pool_manifest.jsonl', 'reports/skin_multicondition_v4/virtual_pool.jsonl', 'reports/skin_multicondition_v3_1/fold_manifest.json',
               'datasets/skin_multicondition_v1/coco/train.json', 'datasets/skin_multicondition_v1/coco/val.json', 'docs/AGENT_MEASUREMENT_PLAN_C3_RF_TRAIN_VAL_V1.md',
               'reports/c3_recall_precision_audit_v1/DECISION.json', 'reports/c3_recall_precision_audit_v1/FINAL_REPORT.md']


def main():
    assert not (RF/'INPUT_INVENTORY.json').exists() and not (CF/'MEASUREMENT_PROTOCOL.json').exists()
    with session('M00_M01', 'CPU') as check:
        va = read_json(DATA/'coco/val.json'); tr = read_json(DATA/'coco/train.json')
        files = CODE_INPUTS+DATA_INPUTS+[f'runs/nb2_rfdetr_context_v1/continuation_01/raw/NB2/{i["id"]}.npz' for i in va['images']]
        hashes = {f: sha(ROOT/f) for f in files}
        ck = hashes['runs/nb2_rfdetr_context_v1/continuation_01/train/final_EMA.pt']
        assert ck == read_json(NBR/'inference_summary.json')['candidate_sha256'], 'checkpoint hash mismatch'
        write_once(RF/'protected_files.json', dict(at=now(), hashes=hashes))
        apps = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,process_name', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()
        gpu = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.used,memory.total', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()
        git = subprocess.run(['git', 'status', '--porcelain'], cwd=ROOT, capture_output=True, text=True).stdout.splitlines()
        groups = {}
        for line in VPOOL.open(encoding='utf8'):
            r = json.loads(line)
            if r['kind'] == 'full' and r['split'] == 'train': groups[r['parent_image_id']] = r['group_id']
        assert set(groups) == {i['id'] for i in tr['images']}, 'train group map incomplete'
        write_once(RF/'INPUT_INVENTORY.json', dict(at=now(), checkpoint_sha256=ck, checkpoint_hash_matches_history=True, files_hashed=len(hashes),
                                                   gpu=gpu, gpu_compute_apps=apps or 'none', disk=storage(), git_tracked_modified=[x for x in git if not x.startswith('??')],
                                                   train_images=len(tr['images']), train_GT=len(tr['annotations']), train_groups=len(set(groups.values())),
                                                   val_images=len(va['images']), val_GT=len(va['annotations']),
                                                   val_cache='runs/nb2_rfdetr_context_v1/continuation_01/raw/NB2 (pack + logits 300x9 + normalized boxes + native top500 per pass)'))
        # M01: geometry-only density cut points from train GT
        pool = pool_windows(); gt = gt_rows(tr); dens = []; per_pass = []
        for im in sorted(tr['images'], key=lambda i: i['id']):
            g = image_geometry(im, gt, pool); dens += [r['pass_density'] for r in g['rows']]; per_pass += [p['targets'] for p in g['passes']]
            check()
        cuts = [float(np.percentile(dens, 100/3)), float(np.percentile(dens, 200/3))]
        p99 = float(np.percentile(per_pass, 99))
        nb = next((n for n in (450, 600, 900) if n >= 3*p99), None) if 3*p99 > 300 else None
        proto = dict(version=VERSION, plan_sha256=sha(PLAN), plan_revision='R1', status='LOCKED', locked_at=now(),
                     inputs=dict(checkpoint_sha256=ck, T_RF=str(T_RF_PATH.relative_to(ROOT)), T_RF_values=read_json(T_RF_PATH)['thresholds'],
                                 val_S0_thresholds='reports/nb2_rfdetr_context_v1/continuation_01/metrics.json thresholds.NB2_detector (held per image)'),
                     pipeline='RF-only: raw NB2 -> class-aware NMS .70 -> top500 (merge_trace) -> T_RF; no B0/routing/S1',
                     classes_main=RF_CLASSES, class4='descriptive only',
                     geometry=dict(visible='clipped/area; full>=1, target>=.5, deep_cut (0,.5)', reference_pass='max scale among passes with GT full; tie lowest index',
                                   pass_density='targets in reference pass', local_density=f'other GT centers within {32}px input at reference scale',
                                   density_tertile_cuts_train=cuts, tertiles='low: <=cut1, mid: (cut1,cut2], high: >cut2', capacity='targets-300 per pass',
                                   in_pool='full always; tile if same window in NB2 pool_manifest'),
                     aggregation=dict(geometric_primary='any query of any pass in parent coords IoU>=.5', geometric_secondary='queries of reference pass only',
                                      one_to_one='per pass max-cardinality (tie max sum IoU) via linear_sum_assignment on -(1000*[IoU>=.5]+IoU); per GT primary=matched in reference pass, secondary=any target pass; pass deficit unique, GT identity not unique',
                                      duplicates='queries IoU>=.5 per GT in reference pass', competition='queries IoU>=.5 with >=2 targets in reference pass',
                                      hungarian='criterion.matcher(group_detr=1) per pass on targets; per GT primary=reference pass, secondary=max IoU over target passes; descriptive of final checkpoint only'),
                     AUC='TP vs unmatched by Cache matching on RF-only top500 records against current annotations; unmatched is NOT a verified negative',
                     taxonomy=['MATCH_COMPETITION', 'BELOW_THRESHOLD', 'TOPK500_REMOVED', 'NMS_REMOVED', 'NATIVE_CUT', 'WRONG_CLASS', 'LOCALIZATION_NEAR_MISS', 'NO_QUERY'],
                     uncertainty=dict(bootstrap='group, 2000 reps, seed 2026, train and val resampled independently', CI=95,
                                      diff_states=['TRAIN_LOWER', 'TRAIN_HIGHER', 'NOT_DISTINGUISHED'], density_states=['ASSOCIATED_HIGHER', 'ASSOCIATED_LOWER', 'NOT_DISTINGUISHED'],
                                      density_effect='high minus low tertile uncovered rate, size-standardized (weights=GT per size bin within the set)'),
                     sensitivity=['VAL38 (drop 155,86, no refit)', 'reference pass in pool only', 'local density tertiles', 'letterbox control M04 vs M03'],
                     AB_rule=dict(direction='num_queries 300->N_B only', require_all=['(a) density ASSOCIATED_HIGHER in train and val (size-standardized)',
                                                                                   '(b) competition/capacity signal concentrated in dense passes in both sets (one-to-one deficit, multi-GT queries, over-300, Hungarian IoU<.1; Hungarian supportive only)',
                                                                                   '(c) train hole present in dense tertile incl. in-pool-only, letterbox not reversing'],
                                  heuristics_only=dict(N_B_suggested=nb, train_p99_targets_per_pass=p99, rule='min{450,600,900}>=3*p99 if 3*p99>300',
                                                       opportunity='val uncovered GT in dense tertile vs 45 TP / 30 tiny'),
                                  if_proposed='static package/shape/init inspection only; no dryrun; estimates and QA in AB_DESIGN_DRAFT.md; user approval required'),
                     QA=dict(val_images=3, selection='sha256("c3rtv|qa|<id>") smallest', box_atol=1e-4, score_atol=1e-6, class_ids='exact'),
                     budgets=LIMITS)
        write_once(CF/'MEASUREMENT_PROTOCOL.json', proto)
        write_once(RF/'MEASUREMENT_PROTOCOL.sha256.json', dict(path=str((CF/'MEASUREMENT_PROTOCOL.json').relative_to(ROOT)), sha256=sha(CF/'MEASUREMENT_PROTOCOL.json'), at=now()))
        print('cuts', cuts, 'p99', p99, 'N_B heuristic', nb, 'groups', len(set(groups.values())), 'gpu apps', apps or 'none')


if __name__ == '__main__':
    main()
