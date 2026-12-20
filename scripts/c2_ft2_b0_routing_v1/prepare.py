"""C2-00 preflight/protected files, C2-01 protocol lock (routing/pipeline/hashes/rules written before any C2 output exists),
C2-02 cache audit (top500 caches not routable) + B0 raw pass reuse proof (reproduces the B0 cache exactly).

  python -m scripts.c2_ft2_b0_routing_v1.prepare preflight|lock|audit
"""
import platform
import sys
import numpy as np
from .common import *
from scripts.post_pilot_inference_audit_v1.engine import merge_trace, unpack

READ = ['reports/ft2_shifted_context_v1/FINAL_REPORT.md', 'reports/ft2_shifted_context_v1/handoff.json', 'reports/ft2_shifted_context_v1/evaluation_lock.json',
        'reports/ft2_shifted_context_v1/per_class.csv', 'configs/ft2_shifted_context_v1/protocol.json', 'reports/b0_nb1_class_routing_v1/FINAL_REPORT.md',
        'configs/b0_nb1_class_routing_v1/protocol.json', 'scripts/b0_nb1_class_routing_v1/{route,combine,raw_nb1,prepare,analysis,latency}.py',
        'scripts/post_pilot_inference_audit_v1/engine.py', 'scripts/full_train_lr_pilot_v1/search.py', 'scripts/skin_multicondition_v4/{cache,gates,objective}.py',
        'scripts/ft2_shifted_context_v1/{evaluate,analysis,latency}.py', 'docs/AGENT_EXECUTION_PLAN_B0_FT_NB1.md (8.3 C1 rules)']
EVAL_CODE = ['scripts/skin_multicondition_v1/evaluation/evaluator.py', 'scripts/skin_multicondition_v1/error_analysis.py', 'scripts/skin_multicondition_v4/cache.py',
             'scripts/skin_multicondition_v4/objective.py', 'scripts/skin_multicondition_v4/gates.py', 'scripts/full_train_lr_pilot_v1/search.py',
             'scripts/post_pilot_inference_audit_v1/engine.py', 'scripts/full_train_lr_pilot_v1/infer.py', 'scripts/skin_multicondition_v2/inference.py']


def preflight():
    import psutil
    import torch
    for p in [RF, CF, UF]:
        p.mkdir(parents=True, exist_ok=True)
    assert not (RF/'preflight.json').exists(), 'preflight already done'
    task('C2-00', 'IN_PROGRESS', 'preflight')
    with session('cpu', 'C2-00_preflight'):
        bad = {p: sha(ROOT/p) for p, h in EXPECTED.items() if sha(ROOT/p) != h}
        assert not bad, f'input hash drift: {bad}'
        h2 = read_json(FT2R/'handoff.json')
        man = read_json(FT2U/'train/run_manifest.json')
        ft2_ok = dict(handoff_EMA=h2['hashes']['FT2_final_EMA'] == FT2_SHA, run_manifest=man['status'] == 'COMPLETE' and man['checkpoints']['final_EMA.pt'] == FT2_SHA,
                      handoff_predictions=h2['hashes']['FT2_predictions'] == FT2_PRED_SHA, B0_locked_in_FT2_input_lock=read_json(FT2R/'input_lock.json')['hashes']['models/candidates/skin_multicondition_v1_rr1/detector.pt'] == B0_SHA,
                      B0_locked_in_C1=read_json(C1C)['checkpoints']['B0']['sha256'] == B0_SHA)
        assert all(ft2_ok.values()), ft2_ok
        old = read_json(FT2R/'protected_files.json')
        hashes = {p: h for p, h in old['hashes'].items() if Path(p).exists() and sha(p) == h}
        drift = [p for p in old['hashes'] if p not in hashes]
        sm = {p: st for p, st in old.get('size_mtime', {}).items() if Path(p).exists() and [Path(p).stat().st_size, Path(p).stat().st_mtime_ns] == st}
        user = {str(ROOT/f): sha(ROOT/f) for f in USER_MODIFIED}
        for root in [FT2R, FT2C, FT2S, FT2U, ROOT/'runs/b0_nb1_class_routing_v1', ROOT/'scripts/b0_nb1_class_routing_v1', PPU/'P1/B0']:
            for p in root.rglob('*'):
                if p.is_file() and '__pycache__' not in p.parts and p.suffix not in ('.tmp', '.lock', '.pyc') and str(p) not in user:
                    hashes[str(p)] = sha(p)
        write_json(RF/'protected_files.json', dict(at=now(), hashes=hashes, size_mtime=sm, inherited_from=str(FT2R/'protected_files.json'), inherited_drift_excluded=drift,
                                                    user_in_progress_not_asserted=user, note='user files hashed for the record only; never written'))
        env = dict(python=sys.version, torch=torch.__version__, cuda=torch.version.cuda, ultralytics=__import__('ultralytics').__version__, device=torch.cuda.get_device_name(0), platform=platform.platform())
        write_json(RF/'preflight.json', dict(
            at=now(), request='user prompt: C2 = FT2 main detector + B0 for nodule and hypertrophic_scar; inference + evaluation only, no training', sources_read=READ,
            git_head=command(['git', 'rev-parse', 'HEAD'])['stdout'].strip(), git_status_initial=command(['git', 'status', '--porcelain'])['stdout'].splitlines(),
            environment=env, environment_equal_FT2={k: env[k] == read_json(FT2R/'preflight.json')['environment'][k] for k in ['python', 'torch', 'cuda', 'ultralytics']},
            B0=dict(path=str(B0), sha256=B0_SHA), FT2=dict(path=str(FT2), sha256=FT2_SHA, kind='EMA after epoch 60'), checks=ft2_ok,
            not_used=['FT2 final_live.pt', 'FT2 checkpoint_epoch_20/40/60', 'FT2 last.pt', 'NB1 (C1 comparison only)', 'any other checkpoint'],
            gpu_compute_apps=command(['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory', '--format=csv,noheader'])['stdout'].strip(),
            RAM_available_GiB=psutil.virtual_memory().available/2**30, storage=storage(), limits=LIMITS, protected=dict(hashed=len(hashes), inherited_drift=len(drift)),
            training=False, test_used=False, serving_change=False, commit=False))
    task('C2-00', 'DONE', f'preflight.json; B0/FT2 hashes verified (FT2 = handoff/run manifest); protected_files.json ({len(hashes)})')
    print('PREFLIGHT', len(hashes), drift[:3], ft2_ok, flush=True)


def lock():
    assert (RF/'preflight.json').exists() and not (CF/'protocol.json').exists() and not C2_REC.exists() and not (UF/'raw').exists()
    task('C2-01', 'IN_PROGRESS', 'protocol')
    with session('cpu', 'C2-01_lock'):
        ft2ev = read_json(FT2R/'evaluation_lock.json')
        p = dict(
            at=now(), version=VERSION, hypothesis='FT2-EMA60 as main detector; B0 for nodule (4) and hypertrophic_scar (7); evaluated as one system against B0, C1 and FT2.',
            development_only='Routing proposed AFTER viewing validation results of FT2 (nodule/hypertrophic below B0): development evidence on a reused val40, not independent confirmation.',
            routing={LABELS[k]: ROUTE2[k] for k in range(8)}, single_configuration=True, no_other_routing_tried=True, detectors=['B0', 'FT2'], NB1_used=False,
            checkpoints=dict(B0=dict(path=str(B0), sha256=B0_SHA, payload='ema (served)'), FT2=dict(path=str(FT2), sha256=FT2_SHA, note='EMA after epoch 60 only; final_live/epoch checkpoints never used')),
            pipeline=['P0 inference per checkpoint: full + tile1920 overlap25%, imgsz1280 rect, FP16 fused one-to-one, score floor .001, per-pass head cap 2000, remap/clip to source; decode guard (coords/dtype/device/shape) of PassPredictor',
                      'class routing on raw pass proposals: classes 0,1,2,3,5,6 only from FT2, classes 4,7 only from B0; one source per class',
                      'union order FT2 proposals (P0 flatten order) then B0 proposals (P0 flatten order); this order is the deterministic tie-break of the stable score sort',
                      'class-aware NMS IoU .70 on the union (torchvision batched_nms; classes disjoint between sources, so no cross-model suppression)',
                      'intermediate cap 2000 by score (kept order), then global top500 by score (stable sort) for the WHOLE system, before thresholds (never 500 per model)',
                      'per-class thresholds (V3.1/V4 search on the system output)', 'evaluator greedy class-wise IoU .5 matching; AP50/AP50-95 from raw top500 (floor .001), not from thresholded output'],
            not_done=['score calibration', 'cross-class NMS', 'class quota', 'GT-based keep/merge', 'per-image/per-lesion/score-comparison source choice', 'other routings'],
            raw_source=dict(B0='runs/post_pilot_inference_audit_v1/P1/B0/*.npz P0 subset (n0_pred); must reproduce the B0 cache exactly 40/40 (C1 used the same proof)',
                            FT2='fresh P0 pass-level inference of FT2-EMA60 on val40 (no training); must reproduce the FT2 cache exactly 40/40',
                            why='existing FT2/B0 prediction caches are truncated to top500 per model across all classes -> not sufficient to rebuild pre-routing proposals'),
            QA=['B0 and FT2 merged from raw reproduce their source predictions exactly (40/40)', '40 image IDs = val; class map = LABELS; coordinates within image',
                'every C2 box comes from its routed source; <=500 per image; threshold applied after top500', 'online (live B0+FT2 -> routing -> merge) equals offline on fixed val images 6,7,8 before scoring and on all 40 during latency',
                'per-image and per-class counts of boxes removed/added by routing and the shared cap vs each model alone'],
            evaluation=dict(systems=['B0', 'C1', 'FT2', 'C2'], val='40 images, 4491 GT', folds=dict(path=str(FOLDS), sha256=sha(FOLDS)),
                            search='scripts/full_train_lr_pilot_v1/search.py search() unchanged (same as FT2: 65 quantiles fit-only + endpoints/maxF1, <=70/class, 6 starts x 6 rounds, <=21000 vectors, reference B0 cache, same objective/tie-break); C2 only: full40 + 8 folds fit35/held5; held score/GT never used',
                            reused=dict(B0=str(PP/'threshold_search'), C1=str(C1R/'threshold_search'), FT2=str(FT2R/'threshold_search'), note='reused after verifying prediction hashes and recomputed metrics'),
                            scopes=['full40_fixed (B0 historical thresholds; descriptive)', 'full40_refit', 'merged_held40 (primary)'],
                            gates=dict(code=str(GATES), sha256=sha(GATES), comparisons=ft2ev['gates']['comparisons'], aggregate=ft2ev['gates']['aggregate'], no_relaxation=True),
                            C1_relation_rules=ft2ev['C1_relation_rules'], C2_vs_FT2='deltas total/per class/AP/cost in both scopes, GT transitions, paired bootstrap; descriptive (no extra +2pt requirement)',
                            protected='nodule/hypertrophic/atrophic/melasma recall and precision after the full pipeline vs B0, C1, FT2 (no assumption that nodule keeps 17/32)',
                            evaluator_code={f: sha(ROOT/f) for f in EVAL_CODE}),
            analysis=dict(transitions='C2 vs B0, C1, FT2 by annotation ID, both scopes', bootstrap='2000 paired, seed 2026, 8 inferred groups (fold held sets), C2 minus B0/C1/FT2',
                          multiclass='above-threshold boxes of different classes overlapping IoU >= .5 in the same image (C1 rule), by source pair and class pair; C2 vs FT2 vs B0',
                          mechanism='for B0-routed classes (nodule, hypertrophic) each GT whose TP status differs between C2 and B0 alone: cap (matching box absent from C2 top500 / absent from B0 top500), threshold (box present but on the other side of the threshold), matching (box present above threshold but greedy assignment differs), other',
                          panels='<=24 cases each, C2 vs B0 and C2 vs FT2, merged-held thresholds; losses before gains; nodule->hypertrophic->atrophic->melasma->tiny; sorted by annotation ID; fixed before scoring',
                          latency='B0, C1, FT2, C2 in one GPU session; 40 val sorted by id; warmup 5 per system; CUDA sync; decode+preprocess+forward(all P0 passes)+routing/merge; order rotated by image index (B0, C1, FT2, C2); detectors resident; p50/p95/passes/peak VRAM'),
            decision=dict(gate_PASS='KEEP_C2_AS_DEVELOPMENT_CANDIDATE (not deployed; not independently confirmed)',
                          gate_FAIL_or_INSUFFICIENT='REPORT_C2_IMPROVEMENTS_AND_FAILED_CONDITIONS_KEEP_EXISTING_CANDIDATES (no further routing tried)',
                          technical='INCOMPLETE_TECHNICAL / INCOMPLETE_RESOURCE without quality verdict'),
            budget=dict(GPU_hours=1, CPU_hours=2, artifact_GiB=3, reserve_GiB=15), training=False, test_used=False, deploy=False)
        write_json(CF/'protocol.json', p)
        write_json(RF/'protocol_lock.json', dict(at=now(), protocol_sha256=sha(CF/'protocol.json'), code=code_hashes(), evaluator_code=p['evaluation']['evaluator_code'],
                                                  evaluator_equal_FT2={f: ft2ev['evaluator_code'].get(f) == h for f, h in p['evaluation']['evaluator_code'].items()}, C2_outputs_exist=False, C2_metrics_seen=False))
        assert all(read_json(RF/'protocol_lock.json')['evaluator_equal_FT2'].values())
    task('C2-01', 'DONE', f"configs/{VERSION}/protocol.json sha {sha(CF/'protocol.json')[:12]} locked before any C2 output")
    print('LOCK', sha(CF/'protocol.json'), flush=True)


def b0_raw(iid):
    z = np.load(PPU/'P1/B0'/f'{iid}.npz')
    return unpack(z)[:int(z['n0_pred'])]


def audit():
    coco = read_json(DATA/'coco/val.json')
    task('C2-02', 'IN_PROGRESS', 'cache audit')
    with session('cpu', 'C2-02_cache_audit'):
        out = {}
        for name, path in [('B0', B0_REC), ('FT2', FT2_REC)]:
            rs = read_jsonl(path)
            out[name] = dict(path=str(path), sha256=sha(path), images=len(rs), predictions_per_image=sorted({len(r['predictions']) for r in rs}),
                             images_at_500=sum(len(r['predictions']) == 500 for r in rs), stage='floor .001 + head cap2000, NMS .70, cap2000, global top500; no threshold',
                             usable_for_routing=False, reason='truncated at 500 across all classes: dropping the other model classes frees slots that lower-score boxes of routed classes (absent from the cache) must fill')
        cache = {r['image_id']: r for r in read_jsonl(B0_REC)}
        ok, kept_ok = [], []
        for im in coco['images']:
            raw = b0_raw(im['id'])
            z = np.load(PPU/'P1/B0'/f"{im['id']}.npz")
            kept, cap, top = merge_trace(raw)
            kept_ok.append(kept == z['kept_P0'].tolist())
            ok.append([raw[i] for i in top] == cache[im['id']]['predictions'])
        out['B0_raw_reuse'] = dict(source=str(PPU/'P1/B0'), files={f.name: sha(f) for f in sorted((PPU/'P1/B0').glob('*.npz'))}, images=len(ok), reproduces_cache_exactly=all(ok),
                                   kept_indices_equal_stored=all(kept_ok), content='per-pass P0 proposals after floor/head cap/remap, before merge (n0_pred subset of P1)')
        out['FT2_raw'] = 'not stored by the FT2 round; fresh P0 pass-level inference of FT2-EMA60 required (no training)'
        write_json(RF/'cache_audit.json', dict(at=now(), **out))
    ok_all = all(ok) and all(kept_ok)
    task('C2-02', 'DONE' if ok_all else 'BLOCKED', f"top500 caches not routable; B0 raw passes reproduce B0 cache {sum(ok)}/40; FT2 raw needs fresh inference")
    print('AUDIT', sum(ok), all(kept_ok), out['FT2']['images_at_500'], flush=True)
    assert ok_all


if __name__ == '__main__':
    {'preflight': preflight, 'lock': lock, 'audit': audit}[sys.argv[1]]()
