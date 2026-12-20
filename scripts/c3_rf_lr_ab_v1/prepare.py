"""CPU-only: inventory + protected hashes, arm configs (only lr/lr_encoder differ), PROTOCOL.json and lock.

Run once with CUDA_VISIBLE_DEVICES=-1. Refuses to overwrite an existing lock.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import glob
import shutil
import subprocess
from .common import *

PROTECTED_GLOBS = [
    'configs/nb2_rfdetr_context_v1/*', 'configs/c3_s1t1_seed_stability_v1/seed2026/*',
    'runs/nb2_rfdetr_context_v1/continuation_01/train/final_EMA.pt', 'runs/nb2_rfdetr_context_v1/continuation_01/train/steps.jsonl',
    'runs/nb2_rfdetr_context_v1/continuation_01/train/epochs.jsonl', 'runs/nb2_rfdetr_context_v1/continuation_01/raw/NB2/*.npz',
    'runs/c3_rf_train_val_measure_v1/raw/NB2_train/*.npz', 'runs/post_pilot_inference_audit_v1/P1/B0/*.npz',
    'reports/nb2_rfdetr_context_v1/continuation_01/training_summary.json', 'reports/nb2_rfdetr_context_v1/continuation_01/training_checks_verified.json',
    'reports/nb2_rfdetr_context_v1/continuation_01/numerical_QA_contract.json', 'reports/nb2_rfdetr_context_v1/continuation_01/metrics.json',
    'reports/nb2_rfdetr_context_v1/continuation_01/predictions/*.jsonl', 'reports/nb2_rfdetr_context_v1/continuation_01/threshold_search/NB2_detector_*/result.json',
    'reports/nb2_rfdetr_context_v1/continuation_01/threshold_search/NB2_detector_*/grids.json', 'reports/nb2_rfdetr_context_v1/environment.json',
    'reports/c3_inference_policy_v1/predictions/*.jsonl', 'reports/c3_inference_policy_v1/metrics.json', 'reports/c3_inference_policy_v1/thresholds_by_fold.json',
    'reports/c3_inference_policy_v1/threshold_search/C3_S1T*/*.json', 'reports/c2_ft2_b0_routing_v1/threshold_search/C2_*/result.json',
    'reports/full_train_lr_pilot_v1/validation/B0/predictions.jsonl', 'reports/post_pilot_inference_audit_v1/threshold_search/B0_P0_*/result.json',
    'reports/c3_s1t1_seed_stability_v1/continuation_01/metrics_by_seed.csv', 'reports/c3_s1t1_seed_stability_v1/continuation_01/per_class_by_seed.csv',
    'reports/c3_s1t1_seed_stability_v1/seed_wiring_checks.json', 'reports/c3_rf_train_val_measure_v1/FINAL_REPORT.md',
    'reports/c3_recall_precision_audit_v1/FINAL_REPORT.md', 'reports/skin_multicondition_v3_1/fold_manifest.json',
    'datasets/skin_multicondition_v1/coco/train.json', 'datasets/skin_multicondition_v1/coco/val.json',
    'models/skin_multicondition_v1/pretrained/rf-detr-small.pth', 'models/candidates/skin_multicondition_v1_rr1/detector.pt',
    'docs/AGENT_DEVELOPMENT_PLAN_C3_RECALL_PRECISION_V1.md', 'configs/skin_multicondition_v1/detectors/rfdetr_s.yaml',
    'scripts/c3_s1t1_seed_stability_v1/engine.py', 'scripts/c3_s1t1_seed_stability_v1/adapter.py', 'scripts/c3_s1t1_seed_stability_v1/common.py',
    'scripts/c3_s1t1_seed_stability_v1/preflight.py', 'scripts/nb2_rfdetr_context_v1/*.py', 'scripts/nb1_parent_context_v1/data.py',
    'scripts/skin_multicondition_v1/adapters/rfdetr.py', 'scripts/skin_multicondition_v1/adapters/torch_harness.py',
    'scripts/c3_inference_policy_v1/*.py', 'scripts/c3_nb2_b0_nodule_v1/*.py', 'scripts/post_pilot_inference_audit_v1/engine.py',
    'scripts/post_pilot_inference_audit_v1/grid.py', 'scripts/skin_multicondition_v4/*.py', 'scripts/skin_multicondition_v1/evaluation/evaluator.py',
    'api/server.py', 'api/demo.html', 'README.md']


def main():
    assert not (RF/'PROTOCOL.sha256.json').exists(), 'already locked'
    with session('prepare_inventory_lock', 'CPU') as check:
        files = sorted({Path(p).relative_to(ROOT).as_posix() for g in PROTECTED_GLOBS for p in glob.glob(str(ROOT/g)) if Path(p).is_file()})
        hashes = {p: sha(ROOT/p) for p in files}
        assert hashes['runs/nb2_rfdetr_context_v1/continuation_01/train/final_EMA.pt'] == A_CKPT_SHA
        assert hashes['models/skin_multicondition_v1/pretrained/rf-detr-small.pth'] == INIT_SHA
        assert sum(p.startswith('runs/nb2_rfdetr_context_v1/continuation_01/raw/NB2/') for p in files) == 40
        assert sum(p.startswith('runs/c3_rf_train_val_measure_v1/raw/NB2_train/') for p in files) == 190
        write_once(RF/'protected_files.json', dict(at=now(), purpose='inputs this round reads; must stay byte-identical', hashes=hashes))
        git = subprocess.run(['git', 'status', '--porcelain'], cwd=ROOT, capture_output=True, text=True).stdout
        write_once(RF/'INPUT_INVENTORY.json', dict(at=now(), files=len(hashes), A_checkpoint_sha256=A_CKPT_SHA, init_sha256=INIT_SHA,
            A_initial_state_sha256=INIT_STATE_SHA, git_status_before=git.splitlines(), disk=storage(),
            note='user git changes (README, api, scripts) pre-exist and are not modified by this round'))
        # Arm configs: A is the exact NB2 config bytes; B changes only recipe.lr and recipe.lr_encoder.
        for a in 'AB': (CF/f'arm_{a}').mkdir(parents=True, exist_ok=True)
        shutil.copyfile(NB2_CF/'effective_config.json', CF/'arm_A/effective_config.json')
        base = read_json(NB2_CF/'effective_config.json')
        assert base['recipe']['lr'] == 1e-4 and base['recipe']['lr_encoder'] == 1.5e-4 and base['seed'] == 2026
        b = json.loads(json.dumps(base)); b['recipe']['lr'] = 5e-5; b['recipe']['lr_encoder'] = 7.5e-5
        b['arm'] = 'B'; b['lr_multiplier_vs_A'] = 0.5
        write_json(CF/'arm_B/effective_config.json', b)
        diff = {k: (base['recipe'][k], b['recipe'][k]) for k in base['recipe'] if base['recipe'][k] != b['recipe'][k]}
        assert set(diff) == {'lr', 'lr_encoder'} and all(base[k] == b[k] for k in base if k != 'recipe')
        assert b['recipe']['lr'] == base['recipe']['lr']*0.5 and b['recipe']['lr_encoder'] == base['recipe']['lr_encoder']*0.5
        for a in 'AB':
            for f in ['pool_manifest.jsonl', 'sample_order.jsonl']:
                shutil.copyfile(NB2_CF/f, CF/f'arm_{a}'/f); assert sha(CF/f'arm_{a}'/f) == sha(NB2_CF/f)
        write_json(CF/'ARM_DIFF.json', dict(changed=diff, unchanged_top_level=[k for k in base if k != 'recipe'],
            unchanged_recipe=[k for k in base['recipe'] if k not in diff], pool_sha256=sha(NB2_CF/'pool_manifest.jsonl'),
            order_sha256=sha(NB2_CF/'sample_order.jsonl'), A_config_sha256=sha(CF/'arm_A/effective_config.json'),
            A_config_equals_NB2_bytes=sha(CF/'arm_A/effective_config.json') == sha(NB2_CF/'effective_config.json')))
        protocol = build_protocol()
        write_json(CF/'PROTOCOL.json', protocol)
        locked = ['docs/AGENT_EXPERIMENT_PLAN_C3_RF_LR_AB_V1.md', 'reports/c3_rf_lr_ab_v1/PRIOR_EXPERIMENT_COMPARISON.md',
                  'configs/c3_rf_lr_ab_v1/ARM_DIFF.json'] + \
                 [f'configs/c3_rf_lr_ab_v1/arm_{a}/{f}' for a in 'AB' for f in ['effective_config.json', 'pool_manifest.jsonl', 'sample_order.jsonl']] + \
                 [f'scripts/c3_rf_lr_ab_v1/{f}' for f in ['common.py', 'prepare.py', 'engine.py', 'qa.py', 'train.py']]
        lock = dict(at=now(), status='LOCKED_BEFORE_QA_AND_MAIN', sha256=sha(CF/'PROTOCOL.json'), locked_files={p: sha(ROOT/p) for p in locked},
                    B_results_exist=False, note='evaluation code is registered separately (CODE_PREREGISTERED.json) before any B inference output')
        write_once(RF/'PROTOCOL.sha256.json', lock)
        write_once(RF/'protocol_lock.json', lock)  # name expected by reused historical search provenance
        check()
        print('LOCKED', lock['sha256'])


def build_protocol():
    return {
        'version': VERSION, 'at': now(), 'status': 'LOCKED_BEFORE_QA_AND_MAIN',
        'question': 'Does halving all RF-DETR LR groups improve C3 on VAL40 held under the same learning budget?',
        'arms': {'A': {'lr': 1e-4, 'lr_encoder': 1.5e-4, 'source': 'reuse runs/nb2_rfdetr_context_v1/continuation_01 EMA60 if QA-A passes, else rerun here'},
                 'B': {'lr': 5e-5, 'lr_encoder': 7.5e-5, 'per_group_rule': 'lr_B[g] == 0.5*lr_A[g] exactly for all optimizer groups'}},
        'single_factor': 'LR multiplier 0.5 on lr and lr_encoder; everything else identical (configs/c3_rf_lr_ab_v1/ARM_DIFF.json)',
        'invariants': ['RF-DETR Small rfdetr1.12.0 torch2.11.0+cu128 same env', '300 queries, res1280, PE80, group_detr13',
                       'COCO init + fresh seed2026 class head', 'pool/order/augmentation NB1 exact bytes', 'seed2026 everywhere',
                       '60 epochs 45600 inputs micro2 accum4 5700 calls', 'AdamW wd1e-4 layer decay .8 component decay .7 constant LambdaLR clip .1',
                       'official criterion/matcher', 'EMA .993 tau100 after every call incl AMP skip', 'AMP fp16 default GradScaler',
                       'inference FP32 noTF32 full+P0 tiles', 'C3 routing NB2 0,1,2,3,5,6,7 + B0 class4, NMS.70, S1 63/437', 'T0+T1 fit35/held5 x8, nodule fixed C2 anchor'],
        'prohibited': ['fine-tune from EMA60', 'extra epochs', 'third LR', 'seeds 43/44', 'checkpoint selection on val', 'test45', 'label/split/serving/API/demo edits',
                       'cloud', 'deploy', 'commit/push', 'stopping user apps', 'deleting data', 'changing drive', 'relaxing gates after results'],
        'A_reuse_conditions': {'evidence': 'reports/c3_rf_lr_ab_v1/PRIOR_EXPERIMENT_COMPARISON.md section 4',
            'QA_A': ['init state sha == 4261cc5b...', '28 optimizer group LRs == steps.jsonl call1 lr', '50-call replay: order/augmentation/exposure identical, call1 loss |d|<=1e-5',
                     'detector and C3 records rebuilt from raw == historical artifacts exactly', 'T0/T1 and detector search refit for A == historical thresholds exactly'],
            'fallback': 'rerun A here with the same engine before B; B then compared with new A and with R'},
        'QA_before_main': ['init hash equality A==B==4261cc5b', 'per-group LR B==0.5*A exact; same params/weight decay per group',
                           'A replay 50 calls', 'B 50 calls: call1 loss == A call1 (<=1e-5); order/aug/exposure identical; logged lr == 0.5*A',
                           'B boundary50 resume contract atol1e-6 rtol1e-5 nextloss1e-5; EMA export/reload box1e-4 score1e-6 class exact',
                           'timing projection', 'reuse NB2 training_checks_verified for geometry/labels/criterion/postprocess/accumulation'],
        'post_main_checks': ['all 5700 calls order/aug/exposure == A log', 'logged lr == 0.5*A every call', 'successful+skips==5700==EMA updates', 'finite live/EMA/AdamW', 'EMA reload exact'],
        'budget': {'GPU_session_seconds': 43200, 'CPU_only_wall_seconds': 10800, 'artifact_bytes': 8*2**30, 'reserve_free_bytes': 15*2**30,
                   'projection': 'used + median_window*5700*1.15 (x2 if A rerun) + 1800s inference reserve; over budget => stop before main'},
        'endpoint': 'EMA at end of epoch 60 only',
        'evaluation': {
            'detector': {'record': 'post_pilot merge_trace NMS.70 cap2000 top500 over raw NB2 passes', 'AP': 'coco_metrics cap500 VAL40/VAL38 pre-threshold',
                         'operating': 'nb2 evaluate_01.search 8 classes, baseline B0, fit35/held5 x8 merged held', 'PR': 'global score threshold grid 2000 points (linspace .001..1 union quantiles)',
                         'FP_budgets': [10, 20, 30, 40, 50, 60, 'A_operating'], 'role': 'explanatory, not gated'},
            'system_C3': {'record': 'NB2 classes != 4 + B0 class 4, merge_trace, S1 source_budget(pp,keep,1)', 'thresholds': 'T0 historical search then T1, class4 fixed to C2 historical anchor of current fold',
                          'primary': 'VAL40 merged held', 'secondary': 'VAL38 drop 155/86 from held, no refit', 'AP': 'S1 output pre-threshold cap500',
                          'fixed_threshold_diagnostic': 'A held thresholds applied to B (separate table, not gated)',
                          'nodule_audit': 'per image: S1-selected nodule boxes, TP/FP, GT lost by S1 vs full NMS at same threshold'},
            'bootstrap': {'groups': 'fold held groups (8)', 'reps': 2000, 'seed': 2026, 'paired': True, 'CI': '95% percentile',
                          'metrics': ['recall', 'small_recall', 'precision', 'FP_per_image', 'macro_F1', 'recall/precision papule,nodule,atrophic_scar,hypertrophic_scar'], 'AP': 'not bootstrapped'},
            'GT_transitions': 'per annotation id TP_A/TP_B at C3 held and detector held',
            'seed_context': 'B-A beside seed43-2026 and seed44-2026 C3 deltas; descriptive',
            'mechanism_optional': 'B train inference 190 images; A train cache reused; AP/recall at FP budgets/coverage; train decline is not improvement'},
        'gates_C3_B_vs_A': {
            'G1_recall': 'recall_B - recall_A >= 0.01', 'G2_tiny': 'small_B - small_A >= 0.02', 'G3_precision': 'prec_B - prec_A >= 0.01',
            'G4_FP_per_image': 'FPi_B <= 0.95*FPi_A', 'G5_AP50_95': 'AP_B >= AP_A',
            'G6_nodule': 'TP_B >= TP_A and FP_B <= FP_A', 'G7_hypertrophic': 'TP_B >= TP_A and prec_B >= prec_A - 0.02',
            'G8_atrophic': 'rec_B >= rec_A - 0.01 and prec_B >= prec_A - 0.02',
            'G9_other5': 'papule,pustule,closed_comedo,open_comedo,melasma: rec_B >= rec_A - 0.02 and prec_B >= prec_A - 0.02 each',
            'S_VAL38': 'recall,small,precision B > A and FPi_B <= FPi_A', 'F_feasible': '8/8 folds feasible for B',
            'epsilon': 1e-12, 'source': 'docs/AGENT_DEVELOPMENT_PLAN_C3_RECALL_PRECISION_V1.md section 9',
            'reference_R_rounded_info_only': {'recall': 0.4602, 'tiny': 0.3692, 'precision': 0.4872, 'FP_per_image': 52.60625, 'AP50_95': 0.133524},
            'if_A_rerun': 'B must pass vs new A AND vs R'},
        'decision_order': {
            'TECHNICAL_OR_RESOURCE_STOP': 'QA/reference failure without valid rerun, incomplete train/inference, budget exceeded',
            'IMPROVEMENT_ONE_SEED': 'G1..G9 and S and F all pass',
            'TRADEOFF': 'not above, and at least one of G1..G4 passes at its locked magnitude',
            'NO_IMPROVEMENT': 'none of G1..G4 passes at its locked magnitude'},
        'Q5_more_seeds': {'IMPROVEMENT_ONE_SEED': 'yes (propose only)',
                          'TRADEOFF': 'conditional yes only if every passing G1..G4 metric has group-bootstrap CI fully beyond 0 in the favourable direction, exceeds the C3 inter-seed delta range, and no protected-class guard fails; else no',
                          'NO_IMPROVEMENT': 'no; close hypothesis within tested scope'},
        'interpretation_limits': ['one seed is not a recipe conclusion', 'CI containing 0 is not equivalence', 'unmatched predictions are not verified negatives',
                                  'VAL40 reused many rounds; not independent', 'train-val gap shrinking through worse train is not improvement'],
    }


if __name__ == '__main__':
    main()
