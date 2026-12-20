"""R-00 preflight/protected, R-01 protocol lock (routing written before any combined evaluation), R-02 cache audit + B0 raw reuse proof."""
import sys
import numpy as np
from .common import *
from .route import b0_raw, tag
from scripts.post_pilot_inference_audit_v1.engine import merge_trace, unpack


def preflight():
    import psutil
    for p in [RR, CR, UR]:
        p.mkdir(parents=True, exist_ok=True)
    assert not (RR/'preflight.json').exists()
    with session('cpu', 'R-00_preflight'):
        old = read_json(NB1R/'protected_files.json')
        hashes, sm = dict(old['hashes']), dict(old['size_mtime'])
        for root in [NB1R, ROOT/'configs/nb1_parent_context_v1', ROOT/'scripts/nb1_parent_context_v1', ROOT/'runs/nb1_parent_context_v1/train']:
            for p in root.rglob('*'):
                if p.is_file() and '__pycache__' not in p.parts and p.suffix not in ('.tmp', '.lock'):
                    hashes[str(p)] = sha(p)
        write_json(RR/'protected_files.json', dict(at=now(), hashes=hashes, size_mtime=sm))
        assert sha(B0) == B0_SHA and sha(NB1) == NB1_SHA
        man = read_json(ROOT/'runs/nb1_parent_context_v1/train/run_manifest.json')
        assert man['status'] == 'COMPLETE' and man['checkpoints']['final_EMA.pt'] == NB1_SHA
        gpu = command(['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory', '--format=csv,noheader'])
        write_json(RR/'preflight.json', dict(at=now(), read=[str(NB1R/f) for f in ['FINAL_REPORT.md', 'NEXT_ACTION.md', 'per_class.csv', 'GT_transitions.csv', 'gates.json', 'evaluation_lock.json', 'protocol_lock.json']]
                                              + ['scripts/full_train_lr_pilot_v1/search.py', 'scripts/skin_multicondition_v4/{cache,gates,objective}.py', 'scripts/post_pilot_inference_audit_v1/engine.py'],
                                              B0=dict(path=str(B0), sha256=B0_SHA), NB1=dict(path=str(NB1), sha256=NB1_SHA, run_manifest_checkpoint=man['checkpoints']['final_EMA.pt'], epoch=60, kind='EMA'),
                                              not_used=['final_live.pt', 'checkpoint_epoch_20/40/60', 'last.pt', 'any other checkpoint'],
                                              gpu_compute_apps=gpu['stdout'].strip(), gpu_note='User applications (OBS Studio, dwm) present on GPU at start; not terminated.',
                                              RAM_available_GiB=psutil.virtual_memory().available/2**30, storage=storage(), limits=LIMITS, protected_hashed=len(hashes),
                                              training=False, test_used=False, serving_change=False))
    task('R-00', 'DONE', f'B0/NB1-EMA60 hashes verified; {len(hashes)} protected hashes')


def lock():
    assert not (CR/'protocol.json').exists() and not (RR/'predictions').exists()
    with session('cpu', 'R-01_lock'):
        p = dict(at=now(), version=VERSION, hypothesis='Route open_comedo and papule to NB1-EMA60; all other classes to B0; evaluated as one system against B0.',
                 routing={LABELS[k]: ROUTE[k] for k in range(8)}, single_configuration=True, no_other_routing_tried=True,
                 checkpoints=dict(B0=dict(path=str(B0), sha256=B0_SHA), NB1=dict(path=str(NB1), sha256=NB1_SHA, note='EMA after epoch 60 only')),
                 pipeline=['P0 inference per checkpoint: full + tile1920 overlap25%, imgsz1280 rect, FP16 fused one-to-one, score floor .001, per-pass head cap 2000, remap/clip to source',
                           'class routing on raw pass proposals (B0 classes from B0, NB1 classes from NB1); one source per class; union ordered B0 then NB1',
                           'class-aware NMS IoU .70 on the union (no cross-class, hence no cross-model suppression)',
                           'intermediate cap 2000 by score (same as P0 helper)', 'global top500 by score for the whole system (not 500+500), before thresholds',
                           'per-class thresholds (V3.1/V4 search)', 'evaluator greedy class-wise IoU .5 matching; AP from raw top500 floor .001'],
                 score_change=False, calibration=False, class_quota=False, GT_used_for_merging=False, per_image_or_per_lesion_model_choice=False,
                 raw_source=dict(B0='post_pilot_inference_audit_v1 runs P1/B0/*.npz P0 subset (pass-level raw, proven to reproduce the pilot B0 cache exactly)',
                                 NB1='fresh P0 pass-level inference of NB1-EMA60 (no training); must reproduce the NB1 cache exactly'),
                 evaluation=dict(val='40 images, 4491 GT', folds=str(FOLDS), folds_sha256=sha(FOLDS), search='pilot search.search V3.1/V4 (65 quantiles+endpoints+maxF1, <=70/class, 6 starts x 6 rounds, <=21000 vectors), reference B0 P0 at historical thresholds',
                                 scopes=['full40_fixed (descriptive)', 'full40_refit', 'merged_held40 (8 folds fit35/held5)'], gates='skin_multicondition_v4.gates.gate vs B0 deployed and B0 refit, full and held',
                                 B0_reference='post-pilot B0_P0 threshold results (proven equal to pilot)', bootstrap='2000 paired, 8 inferred groups, seed 2026',
                                 latency='same device, 40 val, warmup 5, CUDA sync; system = decode once + both models P0 + routing/merge; B0 alone in the same session'),
                 development_only='Routing chosen after viewing validation; results are development evidence, not independent confirmation.',
                 budget=dict(GPU_hours=1, CPU_hours=2, artifact_GiB=3), training=False, test_used=False)
        write_json(CR/'protocol.json', p)
        write_json(RR/'protocol_lock.json', dict(at=now(), protocol_sha256=sha(CR/'protocol.json'), code=code_hashes(), combined_metrics_seen=False))
    task('R-01', 'DONE', 'routing protocol hashed before combined evaluation')


def cache_audit():
    coco = read_json(DATA/'coco/val.json')
    with session('cpu', 'R-02_cache_audit'):
        out = {}
        for name, path in [('B0', PILOT_R/'validation/B0/predictions.jsonl'), ('NB1', NB1R/'validation/NB1/predictions.jsonl')]:
            rs = read_jsonl(path)
            out[name] = dict(path=str(path), sha256=sha(path), images=len(rs), predictions_per_image=sorted({len(r['predictions']) for r in rs}),
                             min_score=min(q['detector_score'] for r in rs for q in r['predictions']), max_per_image_min_score=max(min(q['detector_score'] for q in r['predictions']) for r in rs),
                             stage='after per-pass floor .001 + head cap2000, class-aware NMS .70, cap2000, global top500; NO threshold applied',
                             usable_for_routing=False, reason='every image is truncated at 500 across all 8 classes: dropping the other model classes would free slots that lower-score boxes of routed classes (absent from the cache) must fill')
        # B0 raw reuse proof
        cache = {r['image_id']: r for r in read_jsonl(PILOT_R/'validation/B0/predictions.jsonl')}
        ok = []
        for im in coco['images']:
            raw = b0_raw(im['id'])
            z = np.load(PPU/'P1/B0'/f"{im['id']}.npz")
            kept, cap, top = merge_trace([{k: v for k, v in p.items() if k != 'source'} for p in raw])
            assert kept == z['kept_P0'].tolist()
            ok.append([{k: v for k, v in raw[i].items() if k != 'source'} for i in top] == cache[im['id']]['predictions'])
        out['B0_raw_reuse'] = dict(source=str(PPU/'P1/B0'), files={f.name: sha(f) for f in sorted((PPU/'P1/B0').glob('*.npz'))}, images=len(ok), reproduces_cache_exactly=all(ok),
                                   content='per-pass proposals after floor/head cap/remap, before merge; plus kept indices')
        out['NB1_raw'] = 'not stored by NB1 round; fresh P0 pass-level inference required (no training)'
        write_json(RR/'cache_audit.json', dict(at=now(), **out))
        assert all(ok)
    task('R-02', 'DONE', 'caches truncated at top500 => not routable; B0 raw passes reproduce cache 40/40; NB1 raw needs fresh inference')


if __name__ == '__main__':
    {'preflight': preflight, 'lock': lock, 'audit': cache_audit}[sys.argv[1]]()
