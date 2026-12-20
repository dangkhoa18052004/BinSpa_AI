"""PIA-01: lock weights, 2x2 cells, geometry, merge/caps, evaluator, folds, search, gates and budget before any P1 output."""
from .common import *
from .grid import DETAIL, OVERLAP, STRIDE, P0_TILE

EVAL_FILES = ['scripts/skin_multicondition_v1/evaluation/evaluator.py', 'scripts/skin_multicondition_v1/error_analysis.py',
              'scripts/skin_multicondition_v1/recall_recovery.py', 'scripts/skin_multicondition_v1/adapters/records.py',
              'scripts/skin_multicondition_v2/inference.py', 'scripts/skin_multicondition_v4/cache.py', 'scripts/skin_multicondition_v4/objective.py',
              'scripts/skin_multicondition_v4/gates.py', 'scripts/skin_multicondition_v4/common.py', 'scripts/full_train_lr_pilot_v1/search.py',
              'scripts/full_train_lr_pilot_v1/infer.py', 'scripts/full_train_lr_pilot_v1/evaluate.py', 'scripts/optimization_stability_diagnostic/precision_v1/inference.py',
              'scripts/context_detail_diagnostic/tensor_inference.py']


def main():
    assert (RP/'preflight.json').exists()
    assert not (CP/'protocol.json').exists(), 'protocol already locked; never relock after P1 outputs'
    assert not (UP/'P1').exists(), 'P1 outputs exist before lock'
    task('PIA-01', 'IN_PROGRESS', 'lock protocol')
    with session('cpu', 'PIA-01_lock'):
        folds = ROOT/'reports/skin_multicondition_v3_1/fold_manifest.json'
        pilot_cache = {w: PILOT_R/'validation'/n for w, n in [('B0', 'B0'), ('C', 'candidate')]}
        protocol = dict(
            at=now(), version=VERSION, plan_sha256=sha(ROOT/'docs/AGENT_EXECUTION_PLAN_POST_PILOT_INFERENCE_AUDIT.md'),
            training=False, test_used=False, relabel=False, serving_change=False,
            weights={'B0': dict(path=str(B0), sha256=B0_SHA), 'C': dict(path=str(C), sha256=sha(C), source='pilot candidate LR0.0001 final_live epoch20; hash from run_manifest.json')},
            excluded_weights='pilot control, EMA, epoch5/10/15, L1000, BN variants: not used for selection',
            cells=[cell(w, p) for w, p in CELLS], new_inference_cells=['B0_P1', 'C_P1'], reused_cells={'B0_P0': str(pilot_cache['B0']), 'C_P0': str(pilot_cache['C'])},
            profile=dict(P0=dict(head='one2one', imgsz=1280, rect=True, precision='FP16 fused native predictor', windows='full image + tile1920 overlap25% (pilot order unchanged)', tile=P0_TILE),
                         P1=dict(base='P0 windows unchanged, same order', detail=dict(size=DETAIL, overlap=OVERLAP, stride=STRIDE,
                                 axis_rule='L<=768: origin0 extent L; else 0,576,..<=L-768 plus L-768 if missing', order='y then x after all P0 windows',
                                 dedupe='drop exact duplicate windows within addition and against P0; P0 list never modified', padding=False,
                                 source='decoded image size only (read_bgr with EXIF transpose); annotations never read', retained_fraction_rule_at_inference=False,
                                 tile_cap=None, ROI=None, detail_input_scale='768 crop letterboxed to long side 1280 (x1.667), same as pilot B768 training tensors'))),
            prediction=dict(score_floor=.001, per_pass_head_max_det=2000, per_tile_cap500=False, remap='to_parent: offset then clip to source image',
                            merge='class-aware batched_nms IoU0.70 over all passes in source coordinates', intermediate_cap=2000, output_cap=500,
                            output_order='stable sort by -score after cap2000', cap_before_threshold=True, WBF=False, per_view_threshold=False, calibration_change=False,
                            decode_guard='optimization_stability_diagnostic.precision_v1.inference.decode_guard on the real setup backend over all passes of an image'),
            evaluation=dict(evaluator='Cache greedy class-wise IoU0.5 (skin_multicondition_v4.cache) + coco_metrics AP cap500 raw floor', small='lt8px at full1280 scale (size_bin)',
                            FP_per_image='40 source images after merge', AP='AP50 and AP50:95 maxDets500 from raw floor0.001 cap500 predictions, never after thresholds',
                            fold_manifest=str(folds), fold_manifest_sha256=sha(folds), folds=8, fit_held='35/5 per fold', held_labels_in_fit=False),
            threshold=dict(fixed_diagnostic=THRESHOLDS, fixed_note='historical deployed B0 vector applied to all 4 cells; descriptive only',
                           search='pilot search.search (V3.1/V4): 65 fit-only score quantiles + {0.001,1,maxF1}, initials {.01,.05,.15,.35,.65}, <=70/class, 6 starts x <=6 rounds, <=21000 vectors/problem, same Objective/lexicographic tie',
                           reference='B0_P0 cache at historical thresholds for every cell', problems_per_cell=9, total_problems=36,
                           reuse='B0_P0/C_P0 18 problems may reuse pilot results only if equivalence proven by exact recomputation; else recompute with same budget'),
            gates=dict(source='skin_multicondition_v4.gates.gate (unchanged)', scopes=['full40', 'merged_held40'],
                       all_cells_vs=['deployed: B0_P0 at historical thresholds (new_weights=False)', 'B0_new: B0_P0 refit same scope (new_weights=True)'],
                       C_P1_extra='C_P1 vs B0_P1 refit same scope (new_weights=True)', B0_P1_no_self_gate=True, unsupported_protected_fold_class='not qualified'),
            analysis=dict(comparisons=['B0_P1-B0_P0', 'C_P1-C_P0', 'C_P0-B0_P0', 'C_P1-B0_P1', '(C_P1-C_P0)-(B0_P1-B0_P0)'],
                          bootstrap=dict(repeats=2000, seed=2026, unit='8 inferred source groups (fold held sets)', recompute='numerator and denominator'),
                          latency=dict(warmup='first 5 val images by id', measure='1 pass over 40 val images, CUDA synchronize', end_to_end='read+preprocess+forward+merge, no threshold search',
                                       report=['p50', 'p95', 'peak VRAM', 'passes/image', 'pixels/image', 'GPU session time', 'CPU process time'])),
            budget=dict(GPU_hours=4, CPU_hours=8, artifact_GiB=8, reserve_disk_GiB=15, paid_services=False),
            decision_table='plan section 8, applied mechanically in decide.py')
        CP.mkdir(parents=True, exist_ok=True)
        write_json(CP/'protocol.json', protocol)
        coco = read_json(DATA/'coco/val.json')
        inputs = dict(at=now(), val=dict(path=str(DATA/'coco/val.json'), sha256=sha(DATA/'coco/val.json'), images=len(coco['images']), GT=len(coco['annotations'])),
                      train=dict(path=str(DATA/'coco/train.json'), sha256=sha(DATA/'coco/train.json')),
                      weights=protocol['weights'],
                      P0_cache={w: dict(predictions=str(d/'predictions.jsonl'), predictions_sha256=sha(d/'predictions.jsonl'), passes_sha256=sha(d/'passes.jsonl'), metrics_sha256=sha(d/'metrics.json')) for w, d in pilot_cache.items()},
                      pilot_threshold_search=str(PILOT_R/'threshold_search'), pilot_protocol_sha256=sha(PILOT_C/'protocol.json'),
                      exposure=[str(PILOT_R/f) for f in ['class_exposure.csv', 'actual_class_exposure.csv', 'annotation_exposure.jsonl', 'parent_exposure.jsonl', 'source_group_audit.json']],
                      pilot_manifest=dict(path=str(PILOT_C/'manifest.json'), sha256=sha(PILOT_C/'manifest.json')),
                      evaluator_code={f: sha(ROOT/f) for f in EVAL_FILES}, labels=LABELS, test_split_opened=False)
        assert len(coco['images']) == 40 and len(coco['annotations']) == 4491
        write_json(RP/'input_manifest.json', inputs)
        write_json(RP/'protocol_lock.json', dict(at=now(), protocol_sha256=sha(CP/'protocol.json'), input_manifest_sha256=sha(RP/'input_manifest.json'),
                                                  code_at_lock=code_hashes(), locked_before_P1_predictions=not (UP/'P1').exists()))
    task('PIA-01', 'DONE', 'protocol.json/input_manifest/protocol_lock written before any P1 prediction')
    print('LOCKED', sha(CP/'protocol.json'), flush=True)


if __name__ == '__main__':
    main()
