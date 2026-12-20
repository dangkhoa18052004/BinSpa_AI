"""S-00 preflight, S-01 nodule policy audit (existing caches only, before any training), S-02 seeded schedule generator proof + schedules 43/44,
S-03 protocol lock (both seeds, recipe, evaluation, stability rules) before any QA/training.

  python -m scripts.c2_seed_stability_v1.prepare preflight|nodule|schedule|lock
"""
import difflib
import inspect
import shutil
import sys
from collections import Counter
import numpy as np
from .common import *

READ = ['reports/c2_ft2_b0_routing_v1/FINAL_REPORT.md', 'reports/c2_ft2_b0_routing_v1/handoff.json', 'configs/c2_ft2_b0_routing_v1/protocol.json',
        'reports/ft2_shifted_context_v1/FINAL_REPORT.md', 'configs/ft2_shifted_context_v1/protocol.json', 'reports/ft2_shifted_context_v1/{training_lock,evaluation_lock,protocol_lock}.json',
        'scripts/ft2_shifted_context_v1/*.py', 'scripts/c2_ft2_b0_routing_v1/*.py', 'configs/ft2_shifted_context_v1/pool_manifest.jsonl', 'scripts/nb1_parent_context_v1/schedule.py',
        'reports/ft2_shifted_context_v1/{data_parity,training_checks,dryrun}.json']


def preflight():
    import platform
    import psutil
    import torch
    for p in [RF, CF, UF]:
        p.mkdir(parents=True, exist_ok=True)
    assert not (RF/'preflight.json').exists()
    task('S-00', 'IN_PROGRESS', 'preflight')
    with session('cpu', 'S-00_preflight'):
        exp = dict(EXPECTED, **{'reports/c2_ft2_b0_routing_v1/predictions/predictions.jsonl': C2_PRED_SHA, 'configs/c2_ft2_b0_routing_v1/protocol.json': C2_PROTOCOL_SHA,
                                'configs/ft2_shifted_context_v1/protocol.json': FT2_PROTOCOL_SHA, 'configs/ft2_shifted_context_v1/pool_manifest.jsonl': POOL_SHA,
                                'configs/ft2_shifted_context_v1/sample_order.jsonl': ORDER2026_SHA, 'datasets/skin_multicondition_v1/coco/train.json': '3f16171acc067bcc91859e06087d98e3b6781c9e9c52e1af8a8dd1146de5aef7'})
        bad = {p: sha(ROOT/p) for p, h in exp.items() if sha(ROOT/p) != h}
        assert not bad, bad
        h2, hc = read_json(FT2R/'handoff.json'), read_json(C2R/'handoff.json')
        prov = dict(FT2_EMA=h2['hashes']['FT2_final_EMA'] == FT2_SHA, C2_predictions=hc['hashes']['C2_predictions'] == C2_PRED_SHA, C2_protocol=hc['hashes']['protocol'] == C2_PROTOCOL_SHA,
                    C2_execution=hc['execution'] == 'COMPLETE', C2_legacy_gate=hc['legacy_gate'], FT2_legacy_gate=h2['legacy_gate'])
        assert prov['FT2_EMA'] and prov['C2_predictions'] and prov['C2_protocol']
        old = read_json(C2R/'protected_files.json')
        hashes = {p: h for p, h in old['hashes'].items() if Path(p).exists() and sha(p) == h}
        drift = [p for p in old['hashes'] if p not in hashes]
        user = {str(ROOT/f): sha(ROOT/f) for f in USER_MODIFIED}
        for root in [C2R, C2C, C2S, C2U]:
            for p in root.rglob('*'):
                if p.is_file() and '__pycache__' not in p.parts and p.suffix not in ('.tmp', '.lock', '.pyc') and str(p) not in user:
                    hashes[str(p)] = sha(p)
        write_json(RF/'protected_files.json', dict(at=now(), hashes=hashes, size_mtime=old.get('size_mtime', {}), inherited_from=str(C2R/'protected_files.json'), inherited_drift_excluded=drift,
                                                    user_in_progress_not_asserted=user))
        env = dict(python=sys.version, torch=torch.__version__, cuda=torch.version.cuda, ultralytics=__import__('ultralytics').__version__, device=torch.cuda.get_device_name(0), platform=platform.platform(),
                   numpy=np.__version__, cv2=__import__('cv2').__version__)
        write_json(RF/'preflight.json', dict(at=now(), request='user prompt: seed stability of the FT2 recipe + C2 routing (training seeds 43, 44; FT2/C2 seed 2026 reused)', sources_read=READ,
                                             git_head=command(['git', 'rev-parse', 'HEAD'])['stdout'].strip(), git_status_initial=command(['git', 'status', '--porcelain'])['stdout'].splitlines(),
                                             environment=env, environment_equal_FT2={k: env[k] == read_json(FT2R/'preflight.json')['environment'][k] for k in ['python', 'torch', 'cuda', 'ultralytics', 'numpy', 'cv2']},
                                             input_hashes=exp, provenance=prov, gpu_compute_apps=command(['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory', '--format=csv,noheader'])['stdout'].strip(),
                                             power_scheme=command(['powercfg', '/getactivescheme'])['stdout'].strip(), RAM_available_GiB=psutil.virtual_memory().available/2**30,
                                             storage=storage(), limits=LIMITS, protected=dict(hashed=len(hashes), inherited_drift=len(drift)), training_seeds=SEEDS_NEW, reused_seed=2026))
    assert all(read_json(RF/'preflight.json')['environment_equal_FT2'].values())
    task('S-00', 'DONE', f'preflight.json; inputs/provenance verified (FT2 EMA, C2 predictions/protocol); protected_files.json ({len(hashes)})')
    print('PREFLIGHT', len(hashes), drift[:3], prov, flush=True)


def nodule():
    """Per nodule GT under B0 deployed, B0 refit, B0 merged-held, C2 merged-held, C2 full40_refit: matched?, best same-class box (IoU>=.5) score vs threshold."""
    from scripts.skin_multicondition_v4.cache import Cache
    from scripts.skin_multicondition_v1.evaluation.evaluator import iou
    task('S-01', 'IN_PROGRESS', 'nodule audit')
    with session('cpu', 'S-01_nodule_audit'):
        coco = read_json(DATA/'coco/val.json')
        folds = read_json(FOLDS)['folds']
        strip = lambda rs: [dict(r, predictions=[{a: b for a, b in p.items() if a != 'source'} for p in r['predictions']]) for r in rs]
        recs = dict(B0=read_jsonl(B0_REC), C2=strip(read_jsonl(C2_REC)))
        res = dict(B0={n: read_json(PP/'threshold_search'/f'B0_P0_{n}/result.json') for n in ['full']+[f['name'] for f in folds]},
                   C2={n: read_json(C2R/'threshold_search'/f'C2_{n}/result.json') for n in ['full']+[f['name'] for f in folds]})
        held = {k: {iid: res[k][f['name']]['thresholds'] for f in folds for iid in f['held_ids']} for k in res}
        fold_of = {iid: f['name'] for f in folds for iid in f['held_ids']}
        pol = {'B0_deployed(full40_fixed)': ('B0', THRESHOLDS), 'B0_full40_refit': ('B0', res['B0']['full']['thresholds']), 'B0_merged_held40': ('B0', held['B0']),
               'C2_merged_held40': ('C2', held['C2']), 'C2_full40_refit': ('C2', res['C2']['full']['thresholds'])}
        caches = {k: Cache(coco, v) for k, v in recs.items()}
        hits = {p: caches[m].matched_ids(t) for p, (m, t) in pol.items()}
        by = {k: {r['image_id']: r['predictions'] for r in v} for k, v in recs.items()}
        rows = []
        for a in sorted((a for a in coco['annotations'] if a['category_id'] == 5), key=lambda a: a['id']):
            x, y, w, h = a['bbox']
            g = [[x, y, x+w, y+h]]
            r = dict(annotation_id=a['id'], image_id=a['image_id'], held_fold=fold_of[a['image_id']], bbox_wh=f'{w:.0f}x{h:.0f}')
            for p, (m, t) in pol.items():
                th = (t[a['image_id']] if isinstance(t, dict) else t)[4]
                cand = [q for q in by[m][a['image_id']] if q['class_id'] == 4]
                ious = iou([q['bbox_xyxy'] for q in cand], g)[:, 0] if cand else np.zeros(0)
                ok = [(q, float(v)) for q, v in zip(cand, ious) if v >= .5]
                best = max(ok, key=lambda z: z[0]['detector_score']) if ok else None
                tp = a['id'] in hits[p]
                state = 'TP' if tp else 'no_same_class_box_IoU>=.5_in_top500' if not best else 'best_box_below_threshold' if best[0]['detector_score'] < th else 'box_above_threshold_matched_to_other_GT'
                r.update({f'{p}|threshold': th, f'{p}|best_score': best[0]['detector_score'] if best else None, f'{p}|best_IoU': best[1] if best else None, f'{p}|state': state})
            rows.append(r)
        write_csv(RF/'nodule_policy_audit.csv', rows, list(rows[0]))
        tot = {p: sum(r[f'{p}|state'] == 'TP' for r in rows) for p in pol}
        changed = [r for r in rows if len({r[f'{p}|state'] == 'TP' for p in pol}) > 1]
        thr = {p: sorted({(t[iid] if isinstance(t, dict) else t)[4] for iid in [i['id'] for i in coco['images']]}) for p, (m, t) in pol.items()}
        same_box = []
        for r in changed:
            sc = {p: r[f'{p}|best_score'] for p in pol}
            same_box.append(dict(annotation_id=r['annotation_id'], scores=sc, thresholds={p: r[f'{p}|threshold'] for p in pol}, states={p: r[f'{p}|state'] for p in pol}))
        explanation = []
        for c in same_box:
            s = {v for v in c['scores'].values() if v is not None}
            explanation.append(f"ann {c['annotation_id']}: same B0 box in every policy (score {', '.join(f'{v:.4f}' for v in sorted(s))}); TP where threshold <= score, otherwise below threshold -> threshold-driven, not cap/routing/matching"
                               if len(s) == 1 and all(st in ('TP', 'best_box_below_threshold') for st in c['states'].values()) else f"ann {c['annotation_id']}: see states {c['states']}")
        write_json(RF/'nodule_policy_audit.json', dict(at=now(), TP_by_policy=tot, nodule_thresholds_by_policy=thr, changed_cases=same_box, explanation=explanation,
                                                       gates_unchanged='legacy held_vs_deployed keeps B0 deployed 18/32 as reference (not changed to 17/32); C2 legacy FAIL stays FAIL',
                                                       same_scope_note='same-scope comparison (held_vs_B0_refit) uses B0 merged-held 17/32 and is reported separately',
                                                       no_action='no threshold, cap or routing changed to recover any case'))
    task('S-01', 'DONE', f"nodule_policy_audit.csv/json: TP {tot}; changed cases {[c['annotation_id'] for c in same_box]}")
    print('NODULE', tot, explanation, flush=True)


def schedule():
    from scripts.nb1_parent_context_v1 import schedule as orig
    from . import schedule as seeded
    task('S-02', 'IN_PROGRESS', 'schedules')
    with session('cpu', 'S-02_schedule'):
        pool = read_jsonl(FT2C/'pool_manifest.jsonl')
        assert sha(FT2C/'pool_manifest.jsonl') == POOL_SHA
        shutil.copyfile(FT2C/'pool_manifest.jsonl', CF/'pool_manifest.jsonl')
        assert sha(CF/'pool_manifest.jsonl') == POOL_SHA
        # textual identity of the logic (only SEED -> seed)
        a = inspect.getsource(orig.generate).replace('rng = np.random.default_rng(SEED)', 'rng = np.random.default_rng(seed)').replace('def generate(pool):', 'def generate(pool, seed):').replace('seed_of(e+1, pos)', 'seed_of(e+1, pos, seed)')
        b = inspect.getsource(seeded.generate)
        sa = inspect.getsource(orig.seed_of).replace('def seed_of(epoch, position):', 'def seed_of(epoch, position, seed):').replace('[SEED, epoch, position]', '[seed, epoch, position]')
        text_equal = dict(generate=a == b, seed_of=sa == inspect.getsource(seeded.seed_of), diff=list(difflib.unified_diff(a.splitlines(), b.splitlines(), lineterm='', n=0)))
        out = {}
        tmp = CF/'proof_seed2026_sample_order.jsonl'
        o26, rep26, _ = seeded.generate(pool, 2026)
        jsonl(tmp, o26)
        proof = dict(sha256=sha(tmp), equals_FT2_order=sha(tmp) == ORDER2026_SHA, repairs=rep26, FT2_collision_repairs=read_json(DR/'schedule_summary.json')['collision_repairs'])
        tmp.unlink()
        assert proof['equals_FT2_order'] and text_equal['generate'] and text_equal['seed_of'], (proof, text_equal['diff'])
        orders = {}
        for s in SEEDS_NEW:
            o, rep, count = seeded.generate(pool, s)
            o2, _, _ = seeded.generate(pool, s)
            assert o == o2
            CS(s).mkdir(parents=True, exist_ok=True)
            jsonl(CS(s)/'sample_order.jsonl', o)
            orders[s] = o
            per_epoch = Counter(o_['epoch'] for o_ in o)
            out[s] = dict(sha256=sha(CS(s)/'sample_order.jsonl'), inputs=len(o), updates=len(o)//8, per_epoch_760=all(v == 760 for v in per_epoch.values()),
                          four_per_parent_per_epoch=all(Counter(x['parent_id'] for x in o if x['epoch'] == e) == Counter({p: 4 for p in {x['parent_id'] for x in o}}) for e in range(1, 61)),
                          full_slots=sum(x['slot'] == 0 for x in o), collision_repairs=rep, same_parent_microbatches=sum(o[i]['parent_id'] == o[i+1]['parent_id'] for i in range(0, len(o), 2)),
                          every_tile_used=all(count[r['id']] > 0 for r in pool if r['kind'] == 'tile'), tile_use=dict(min=min(count[r['id']] for r in pool if r['kind'] == 'tile'), max=max(count.values())),
                          fallback_inputs=sum(x['tag'] == 'FULL_FALLBACK_NO_SAFE_TILE' for x in o), deterministic=True,
                          seeds_equal_rule=all(x['augmentation_seed'] == seeded.seed_of(x['epoch'], x['position'], s) for x in o))
        diff = dict(aug_seed_equal_43_vs_44=sum(a_['augmentation_seed'] == b_['augmentation_seed'] for a_, b_ in zip(orders[43], orders[44])),
                    aug_seed_equal_43_vs_2026=sum(a_['augmentation_seed'] == b_['augmentation_seed'] for a_, b_ in zip(orders[43], o26)),
                    view_equal_43_vs_44=sum(a_['view_id'] == b_['view_id'] for a_, b_ in zip(orders[43], orders[44])), view_equal_43_vs_2026=sum(a_['view_id'] == b_['view_id'] for a_, b_ in zip(orders[43], o26)),
                    view_multiset_per_epoch_equal_43_vs_44=sum(Counter(x['view_id'] for x in orders[43] if x['epoch'] == e) == Counter(x['view_id'] for x in orders[44] if x['epoch'] == e) for e in range(1, 61)),
                    tile_use_counts_equal_43_vs_2026=None)
        ok = all(v['inputs'] == 45600 and v['per_epoch_760'] and v['four_per_parent_per_epoch'] and v['full_slots'] == 11400 and v['seeds_equal_rule'] and v['every_tile_used'] for v in out.values())
        write_json(RF/'schedule_lock.json', dict(at=now(), status='PASS' if ok else 'FAIL', generator='scripts/c2_seed_stability_v1/schedule.py (seeded copy of scripts/nb1_parent_context_v1/schedule.py; logic unchanged)',
                                                  generator_sha256=sha(CODE/'schedule.py'), original_sha256=sha(NB1S/'schedule.py'), text_identity=text_equal, seed2026_proof=proof,
                                                  pool=dict(path=str(CF/'pool_manifest.jsonl'), sha256=POOL_SHA, byte_copy_of=str(FT2C/'pool_manifest.jsonl'), regenerated=False),
                                                  schedules={str(k): v for k, v in out.items()}, differences=diff, coverage_policy='unchanged (same pool, same tile-selection rule; only seeded tie order, parent permutations, augmentation seeds change)'))
    task('S-02', 'DONE' if ok else 'BLOCKED', f"schedule_lock.json: seeded generator reproduces FT2 order with seed 2026 (sha equal); schedules 43/44 written ({out[43]['sha256'][:12]}, {out[44]['sha256'][:12]})")
    print('SCHEDULE', proof, {k: (v['sha256'][:12], v['collision_repairs'], v['tile_use']) for k, v in out.items()}, diff, flush=True)


def lock():
    assert (RF/'schedule_lock.json').exists() and (RF/'nodule_policy_audit.json').exists() and not (CF/'protocol.json').exists()
    task('S-03', 'IN_PROGRESS', 'protocol')
    with session('cpu', 'S-03_lock'):
        ft2p, c2p = read_json(FT2C/'protocol.json'), read_json(C2C/'protocol.json')
        sl = read_json(RF/'schedule_lock.json')
        p = dict(
            at=now(), version=VERSION, purpose='confirm the current FT2 recipe + C2 routing under a change of training seed; not a search for a better routing/LR/checkpoint/seed',
            candidates=dict(baseline='C2 seed 2026 (reports/c2_ft2_b0_routing_v1; not overwritten)', new=['C2_43 = FT2_43 + B0', 'C2_44 = FT2_44 + B0'], controls=['B0 (served; fixed auxiliary detector)', 'C1', 'FT2_2026']),
            training_seeds=SEEDS_NEW, reused=dict(FT2_2026=dict(path=str(FT2), sha256=FT2_SHA), C2_2026=dict(predictions=str(C2_REC), sha256=C2_PRED_SHA, protocol_sha256=C2_PROTOCOL_SHA)),
            no_ensemble_across_seeds=True, no_fourth_seed=True,
            seed_scope=dict(changes=['Python random / NumPy / torch / CUDA RNG reseeded with the training seed right after B0 construction (construction itself is the FT2 code; every weight/buffer is then overwritten by B0 strict 708/708)',
                                     'schedule: seeded tie order, per-epoch parent permutations and collision repairs (same generator logic)', 'per-input augmentation seeds SeedSequence(seed, epoch, position)'],
                            unchanged=['architecture, 708 B0 tensors, class map, BN buffers', 'pool shifted_context_v1 (byte copy, not regenerated)', 'recipe/optimizer/LR/loss/AMP/clip/EMA/augmentation/resize/checkpoint policy of FT2',
                                       'model.args.seed metadata stays 2026 (unused by the manual loop; only the Ultralytics Trainer reads it)'],
                            note='all runs start from the same B0 weights: this measures sample-order/augmentation variability, not random initialization of the network'),
            init=ft2p['init'], recipe=ft2p['recipe'], augmentation=ft2p['augmentation'], schedule=dict(ft2p['schedule'], seeds={str(k): v['sha256'] for k, v in sl['schedules'].items()}, generator=sl['generator'],
                                                                                                         seed2026_reproduces_FT2=sl['seed2026_proof']['equals_FT2_order']),
            pool=dict(path=str(CF/'pool_manifest.jsonl'), sha256=POOL_SHA), budget_per_run=dict(epochs=60, updates=5700, inputs=45600, parents=190, slots='1 full + 3 context', microbatch=2, accumulation=4),
            primary='EMA after epoch 60 per run; live/epoch 20/40 technical only; no val during training, no early stop, no best epoch',
            stop=['nonfinite loss', 'invalid state', '5 consecutive AMP retries', 'hash/parity break', 'resource limit (save last.pt, INCOMPLETE_RESOURCE)'],
            resume='only the same seed/run last.pt with protocol/order/pool hashes and run id',
            C2_pipeline=c2p['pipeline'], routing=c2p['routing'], inference=ft2p['inference'],
            evaluation=dict(val='40 images, 4491 GT; historical 45 test not used', folds=c2p['evaluation']['folds'], search=c2p['evaluation']['search']+'; FT2_s and C2_s each: full40 + 8 folds; search/bootstrap seeds fixed (not tied to training seed)',
                            reused=dict(c2p['evaluation']['reused'], C2_2026=str(C2R/'threshold_search')), scopes=c2p['evaluation']['scopes'], gates=c2p['evaluation']['gates'],
                            same_scope='held_vs_B0_refit and full_vs_B0_refit reported separately', C1_relation_rules=c2p['evaluation']['C1_relation_rules'],
                            C2_minus_FT2='per seed, deltas total/per class', evaluator_code=c2p['evaluation']['evaluator_code'],
                            stats='per seed first; then mean, sample SD (ddof=1), min, max over seeds 2026/43/44 for recall, tiny recall, precision, FP/image, AP50-95, macro-F1, protected classes (recall/precision); no best-seed selection; no pooling of 3x40 predictions',
                            bootstrap='per seed, 2000 paired, seed 2026, 8 inferred groups: C2_s - B0, C2_s - FT2_s, FT2_s - B0'),
            stability_rule=dict(CONSISTENT_DEVELOPMENT_GAIN='all three C2 seeds PASS held_vs_B0_refit AND at merged_held40 each C2 seed has recall, tiny recall, precision > B0, FP/image < B0 and AP50-95 >= B0',
                                MIXED_SEED_EVIDENCE='otherwise; list seeds/metrics that fail', INCOMPLETE='fewer than two valid new runs; no stability verdict',
                                note='separate from the legacy gate; legacy FAIL is still reported as FAIL'),
            next_action=dict(CONSISTENT_DEVELOPMENT_GAIN='propose freezing the C2 recipe for a separate confirmation stage (no deployment)', MIXED_SEED_EVIDENCE='report variability and affected classes; no FT3/extra seed/threshold tuning',
                             INCOMPLETE='save state and report; no verdict'),
            causal_limit='no FT1 counterpart seeds: this round does not establish a multi-seed causal effect of the manifest',
            nodule_audit=dict(file=str(RF/'nodule_policy_audit.json'), sha256=sha(RF/'nodule_policy_audit.json'), gate_unchanged=True),
            budget=dict(GPU_hours=4, CPU_hours=4, artifact_GiB=6, reserve_GiB=15, dryrun_updates_max_per_run=50, main_runs=2), training=True, test_used=False, deploy=False)
        write_json(CF/'protocol.json', p)
        write_json(RF/'protocol_lock.json', dict(at=now(), protocol_sha256=sha(CF/'protocol.json'), schedules={str(s): sha(CS(s)/'sample_order.jsonl') for s in SEEDS_NEW}, pool_sha256=sha(CF/'pool_manifest.jsonl'),
                                                  code=code_hashes(), new_seed_metrics_seen=False))
    task('S-03', 'DONE', f"configs/{VERSION}/protocol.json sha {sha(CF/'protocol.json')[:12]} (both seeds, schedules, recipe, evaluation, stability rule)")
    print('LOCK', sha(CF/'protocol.json'), flush=True)


if __name__ == '__main__':
    {'preflight': preflight, 'nodule': nodule, 'schedule': schedule, 'lock': lock}[sys.argv[1]]()
