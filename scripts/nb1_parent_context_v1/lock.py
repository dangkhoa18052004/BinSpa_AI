"""NB1-01: lock inputs, pretrained/class map, recipe, augmentation, inference, evaluator, folds, gates (before any NB1 metric)."""
import yaml
from .common import *

EVAL_FILES = ['scripts/skin_multicondition_v1/evaluation/evaluator.py', 'scripts/skin_multicondition_v1/error_analysis.py',
              'scripts/skin_multicondition_v1/recall_recovery.py', 'scripts/skin_multicondition_v1/finetune_data.py', 'scripts/skin_multicondition_v1/adapters/records.py',
              'scripts/skin_multicondition_v2/inference.py', 'scripts/skin_multicondition_v4/cache.py', 'scripts/skin_multicondition_v4/objective.py',
              'scripts/skin_multicondition_v4/gates.py', 'scripts/full_train_lr_pilot_v1/search.py', 'scripts/full_train_lr_pilot_v1/infer.py',
              'scripts/optimization_stability_diagnostic/precision_v1/inference.py', 'scripts/post_pilot_inference_audit_v1/engine.py']


def main():
    assert (RN/'preflight.json').exists() and not (CN/'protocol.json').exists()
    task('NB1-01', 'IN_PROGRESS', 'lock')
    with session('cpu', 'NB1-01_lock'):
        tr = read_json(DATA/'coco/train.json')
        va = read_json(DATA/'coco/val.json')
        assert len(tr['images']) == 190 and len(tr['annotations']) == 20814 and len(va['images']) == 40 and len(va['annotations']) == 4491
        assert not {i['id'] for i in tr['images']} & {i['id'] for i in va['images']}
        cats = [c['name'] for c in sorted(tr['categories'], key=lambda c: c['id'])]
        assert cats == LABELS and [c['id'] for c in sorted(tr['categories'], key=lambda c: c['id'])] == list(range(1, 9))
        bench = yaml.safe_load(open(ROOT/'configs/skin_multicondition_v1/benchmark.yaml', encoding='utf8'))['yolo_recipe_A']
        protocol = dict(
            at=now(), version=VERSION, plan_sha256=sha(ROOT/'docs/AGENT_EXECUTION_PLAN_NB1.md'), seed=SEED, runs=1,
            pretrained=dict(path=str(PRETRAINED), sha256=PRETRAINED_SHA, transfer='DetectionModel(ckpt yaml, nc=8) seeded 2026 then native .load(): shape-matching tensors only; placeholder target names => no name remap; COCO class rows never mapped to skin classes'),
            class_map={k: v for k, v in enumerate(LABELS)}, coco_category_id='model class k = COCO category_id k+1',
            data=dict(train=str(DATA/'coco/train.json'), train_sha256=sha(DATA/'coco/train.json'), val=str(DATA/'coco/val.json'), val_sha256=sha(DATA/'coco/val.json'),
                      parents=190, groups_source=str(ROOT/'reports/skin_multicondition_v4/virtual_pool.jsonl'), test_opened=False),
            pool=dict(full='one per parent, all GT', context='exact tile_windows(w,h,1920) overlap25% on EXIF-transposed image (P0 inference windows)',
                      boundary='visible fraction from exact source geometry; any intersecting GT with fraction in (0,0.5) rejects the WHOLE tile; else keep all clipped boxes (no size/class filter)',
                      empty_tile='empty_unverified_negative (kept in pool, flagged; not a verified negative)', fallback='parent with no safe tile: 3 context slots = full repeated, FULL_FALLBACK_NO_SAFE_TILE'),
            schedule=dict(epochs=EPOCHS, slots_per_parent=SLOTS, inputs_per_epoch=760, microbatch=MICRO, accumulation=ACCUM, updates_per_epoch=95, updates=5700,
                          rotation='least-used tile; tie: tile holding protected GT with lowest cumulative context exposure; then most protected GT unseen in context; then seeded tie order and tile id; no repeat within an epoch when pool>=3',
                          interleave='per epoch: 4 slot passes (full, ctx1, ctx2, ctx3), each a seeded permutation of 190 parents, concatenated; microbatches of 2 consecutive inputs; parents in a microbatch differ when possible',
                          augmentation_seed='per input, from SeedSequence(2026, epoch, position)'),
            recipe=dict(optimizer='AdamW', lr0=2e-4, betas=[.9, .999], eps=1e-8, weight_decay=5e-4, decay_groups='weights ndim>=2 decay; BN/norm weights and biases no decay (V4 grouping)', nbs=8, wd_scale=1.0,
                        lr_schedule='LambdaLR epoch e: 1 - e/59*(1-0.01), e=0..59; no warmup', criterion='native E2ELoss (o2m+o2o), args.epochs=60, criterion.update() once after each epoch',
                        loss_semantics='native batch-scaled loss (sum over images) summed over 4 microbatches', AMP=dict(init_scale=1024, growth_interval=1000000), clip_grad_norm=10,
                        EMA='native ModelEMA, update after each successful optimizer step', primary='EMA after epoch 60', secondary='live after epoch 60 (technical only)',
                        AMP_skip='zero grads and retry the whole 8-input window at reduced scale; schedule/EMA/criterion do not advance; stop after 5 consecutive retries',
                        checkpoints='atomic last every 25 successful updates and each epoch end; keep epoch20/40/60', not_used=['mosaic', 'mixup', 'copy_paste', 'KD', 'teacher', 'BN calibration', 'freezing', 'detail grid', 'albumentations', 'early stopping', 'val-based selection'],
                        reference_V1_recipe_A={k: bench[k] for k in ['lr0', 'lrf', 'weight_decay', 'batch', 'nbs', 'fliplr', 'hsv_h', 'hsv_s', 'hsv_v', 'translate', 'scale']}),
            augmentation=dict(all=dict(fliplr=.5, hsv=[.015, .3, .2], flipud=0, rotation=0, shear=0, perspective=0),
                              full_only=dict(translate=.05, scale=.2, fallback='if any GT lost or retains <50% area after affine+clip: identity geometry for that input (color/flip kept), AFFINE_FALLBACK; one draw, no reseeding'),
                              context='no affine', input='long side 1280 (ceil, INTER_LINEAR) then square letterbox 1280 pad 114; inference keeps P0 rect letterbox'),
            inference=dict(profile='P0: full + tile1920 overlap25%, imgsz1280 rect, FP16 fused one-to-one, floor .001, per-pass cap2000, NMS .70 class-aware, cap2000, global top500',
                           wrapper='scripts.post_pilot_inference_audit_v1.engine.PassPredictor (pilot CorrectedPredictor + decode guard)'),
            evaluation=dict(B0_reference=str(PP/'threshold_search'), folds=str(FOLDS), folds_sha256=sha(FOLDS), search='pilot search.search V3.1/V4 (65 quantiles, <=70/class, 6 starts x 6 rounds, <=21000), reference B0_P0 at historical thresholds',
                            gates='skin_multicondition_v4.gates.gate, full40 and merged_held40, vs B0 deployed and B0 refit', bootstrap='2000 paired, 8 inferred groups, seed 2026',
                            latency='40 val, warmup 5, CUDA sync, end-to-end'),
            budget=dict(GPU_hours=4, CPU_hours=4, artifact_GiB=6, reserve_GiB=15), decision_table='plan section 10')
        write_json(CN/'protocol.json', protocol)
        write_json(RN/'input_manifest.json', dict(at=now(), train=protocol['data'], pretrained=protocol['pretrained'], B0=dict(path=str(B0), sha256=B0_SHA),
                                                  B0_P0_cache=dict(path=str(PILOT_R/'validation/B0/predictions.jsonl'), sha256=sha(PILOT_R/'validation/B0/predictions.jsonl')),
                                                  evidence=[str(PP/'TARGETED_AUDIT.md'), str(PP/'baseline_inventory.json')], evaluator_code={f: sha(ROOT/f) for f in EVAL_FILES},
                                                  labels=LABELS, categories_ok=True, split_disjoint=True))
        write_json(RN/'protocol_lock.json', dict(at=now(), protocol_sha256=sha(CN/'protocol.json'), input_manifest_sha256=sha(RN/'input_manifest.json'), code_at_lock=code_hashes(), NB1_metrics_seen=False))
    task('NB1-01', 'DONE', 'protocol.json, input_manifest.json, protocol_lock.json; split/mapping verified')
    print('LOCKED', sha(CN/'protocol.json'), flush=True)


if __name__ == '__main__':
    main()
