"""Evaluation (CPU) after ALL six runs and their inference: reference reproduction, threshold search (locked procedure),
metrics S0/S3 x {merged_held40, full40_refit, full40_fixed}, paired comparisons, GT transitions, image/group contributions,
group bootstrap (descriptive), legacy gate, decision per protocol (AMENDMENT A6).
  python -m scripts.c2_b0_context_ab_v1.evaluate"""
import csv
import math
from collections import Counter, defaultdict
import numpy as np
import scripts.full_train_lr_pilot_v1.search as pilot_search
from scripts.skin_multicondition_v4.cache import Cache
from scripts.skin_multicondition_v4.gates import gate
from scripts.skin_multicondition_v1.evaluation.evaluator import coco_metrics, validate_predictions
from scripts.c2_post_lineage_development_v1.sensitivity import per_image, subset_coco
from scripts.post_pilot_inference_audit_v1.engine import merge_trace, record, unpack
from scripts.c2_ft2_b0_routing_v1.route import routed, ft2_raw, b0_raw, strip
from .common import *

pilot_search.CONFIG = CF   # in-process only: result.protocol_sha256 records this round's protocol; algorithm/grid/budget untouched
EPS = 1e-12
PRED = UF/'predictions'
TS = RF/'threshold_search'
CELLS = [f'{a}{s}' for a in ARMS for s in SEEDS]
DET = ['B0']+CELLS
SYS = ['C2']+[f'C2-{c}' for c in CELLS]
THR_SCOPES = ['merged_held40', 'full40_refit', 'full40_fixed']
HIST = {('B0', 'S0'): (1780, 2580), ('C2', 'S0'): (1962, 2306), ('B0', 'S3'): (1615, 2297), ('C2', 'S3'): (1802, 2099)}


def strip_rec(recs):
    return [dict(r, predictions=[{a: b for a, b in p.items() if a != 'source'} for p in r['predictions']]) for r in recs]


def ge(x, t):
    return x is not None and x >= t-EPS


def le(x, t):
    return x is not None and x <= t+EPS


def pos(x):
    return x is not None and x > EPS


def sign(x):
    return 0 if abs(x) <= EPS else (1 if x > 0 else -1)


def mean(v):
    return float(np.mean(v)) if v and all(x is not None for x in v) else None


def load_records():
    recs = dict(B0=read_jsonl(B0_REC), C2=strip_rec(read_jsonl(C2_REC)))
    for c in CELLS:
        recs[c] = read_jsonl(PRED/c/'detector.jsonl')
        recs[f'C2-{c}'] = read_jsonl(PRED/f'C2-{c}'/'system.jsonl')
    return recs


def reference_checks(coco, recs):
    b0, c2 = {r['image_id']: r for r in recs['B0']}, {r['image_id']: r for r in recs['C2']}
    ok_b0, ok_c2 = 0, 0
    for im in coco['images']:
        iid = im['id']
        z = np.load(B0_RAW/f'{iid}.npz')
        fr = unpack(z)[:int(z['n0_pred'])]
        ok_b0 += record(iid, im['width'], im['height'], fr, merge_trace(fr)[2])['predictions'] == b0[iid]['predictions']
        sel, kept, cap, top = routed(ft2_raw(iid), b0_raw(iid))
        ok_c2 += strip([sel[i] for i in top]) == c2[iid]['predictions']
    return dict(B0_records_from_raw_cache=f'{ok_b0}/40', C2_records_from_FT2_and_B0_raw_caches=f'{ok_c2}/40', ok=ok_b0 == 40 and ok_c2 == 40)


def thresholds_of(name, coco, recs, ref_cache, folds):
    if name in ('B0', 'C2'):
        d, pre = B0_THR if name == 'B0' else C2_THR
        res = {'full': read_json(d/f'{pre}_full/result.json')}
        res.update({f['name']: read_json(d/f"{pre}_{f['name']}/result.json") for f in folds})
    else:
        res = {}
        for fname, fit, held in [('full', None, None)]+[(f['name'], f['fit_ids'], f['held_ids']) for f in folds]:
            p = TS/f'{name}_{fname}'
            res[fname] = read_json(p/'result.json') if (p/'result.json').exists() else pilot_search.search(coco, recs, ref_cache, p, fit, held)
            assert res[fname]['protocol_sha256'] == sha(PROTOCOL) and res[fname]['evaluations'] <= 21000
    held, fold_of = {}, {}
    for f in folds:
        r = res[f['name']]
        assert not set(r['fit_ids']) & set(f['held_ids'])
        for iid in f['held_ids']:
            held[iid], fold_of[iid] = r['thresholds'], f['name']
    unsup = sorted({(f['name'], c) for f in folds for c in res[f['name']]['unsupported_classes']})
    return dict(merged_held40=held, full40_refit=res['full']['thresholds'], full40_fixed=DEPLOYED_THRESHOLDS, fold_of=fold_of, unsupported=unsup,
                evaluations={k: v['evaluations'] for k, v in res.items()})


def flat_metrics(m, ap):
    d = dict(TP=m['TP'], FP=m['FP'], FN=m['FN'], GT=m['GT'], recall=m['recall'], tiny_recall=m['small_recall'], precision=m['precision'],
             FP_per_image=m['FP_per_image'], macro_F1=m['macro_F1'], AP50_95=ap['AP50_95'], AP50=ap['AP50'])
    for k, c in enumerate(m['per_class']):
        lab = LABELS[k]
        d.update({f'TP_{lab}': c['TP'], f'FP_{lab}': c['FP'], f'FN_{lab}': c['FN'], f'GT_{lab}': c['GT'], f'recall_{lab}': c['recall'],
                  f'precision_{lab}': c['precision'] if c['TP']+c['FP'] else None, f'AP50_95_{lab}': ap['per_class'][lab]['AP50_95']})
    return d


def main():
    with session('cpu', 'evaluate') as S:
        lock = assert_locked()
        st = read_json(UF/'runner_state.json')
        assert st['status'] == 'ALL_COMPLETE' and all(st['cells'][c]['train'] == 'COMPLETE' and st['cells'][c]['infer'] == 'PASS' for c in CELLS)
        coco = read_json(VAL)
        folds = read_json(FOLDS)['folds']
        ids0 = sorted(i['id'] for i in coco['images'])
        ids3 = [i for i in ids0 if i not in SUBSETS['S3']]
        recs = load_records()
        ref = reference_checks(coco, recs)
        caches = {k: Cache(coco, v) for k, v in recs.items()}
        thr = {k: thresholds_of(k, coco, recs[k], caches['B0'], folds) for k in DET+SYS}
        # AP (top500, pre-threshold) per scope
        cocos = dict(S0=coco, S3=subset_coco(coco, ids3))
        aps = {(k, s): coco_metrics(cocos[s], validate_predictions(cocos[s], [r for r in recs[k] if r['image_id'] in set(ids0 if s == 'S0' else ids3)], 500), 500)
               for k in DET+SYS for s in ('S0', 'S3')}
        # threshold metrics
        M = {}
        for k in DET+SYS:
            for s, ids in (('S0', ids0), ('S3', ids3)):
                for ts in THR_SCOPES:
                    M[(k, s, ts)] = flat_metrics(caches[k].metrics(thr[k][ts], ids), aps[(k, s)])
        # historical reproduction (lineage round, merged_held40)
        hist = {f'{k}_{s}': dict(expected=v, got=(M[(k, s, 'merged_held40')]['TP'], M[(k, s, 'merged_held40')]['FP']),
                                 ok=(M[(k, s, 'merged_held40')]['TP'], M[(k, s, 'merged_held40')]['FP']) == v) for (k, s), v in HIST.items()}
        ref['historical_merged_held_TP_FP'] = hist
        ref['ok'] = ref['ok'] and all(h['ok'] for h in hist.values())
        write_json(RF/'reference_reproduction.json', dict(at=now(), **ref))
        rows = []
        for (k, s, ts), d in M.items():
            arm = 'B0' if k == 'B0' else 'C2' if k == 'C2' else (k[3] if k.startswith('C2-') else k[0])
            rows.append(dict(model=k, level='system' if k.startswith('C2') else 'detector', arm=arm, seed=(k[-2:] if k[-2:].isdigit() else ''), subset=s, threshold_scope=ts, **d))
        write_csv(RF/'metrics_by_seed.csv', rows)

        # ---------------- paired comparisons
        def g(k, s='S0', ts='merged_held40'):
            return M[(k, s, ts)]
        P = []
        keys = ['AP50_95', 'AP50_95_nodule', 'AP50_95_hypertrophic_scar', 'TP_nodule', 'FP_nodule', 'precision_nodule', 'recall_nodule',
                'TP_hypertrophic_scar', 'FP_hypertrophic_scar', 'precision_hypertrophic_scar', 'recall_hypertrophic_scar',
                'recall', 'tiny_recall', 'precision', 'FP_per_image', 'macro_F1', 'TP', 'FP'] + [f'TP_{LABELS[c]}' for c in FT2_CLASSES]
        comps = [('det_B_minus_A', lambda s: (f'B{s}', f'A{s}')), ('det_A_minus_B0', lambda s: (f'A{s}', 'B0')), ('det_B_minus_B0', lambda s: (f'B{s}', 'B0')),
                 ('sys_C2B_minus_C2A', lambda s: (f'C2-B{s}', f'C2-A{s}')), ('sys_C2B_minus_C2', lambda s: (f'C2-B{s}', 'C2')), ('sys_C2A_minus_C2', lambda s: (f'C2-A{s}', 'C2'))]
        D = {}
        for name, f in comps:
            for sub in ('S0', 'S3'):
                for ts in ('merged_held40', 'full40_refit'):
                    per = {}
                    for sd in SEEDS:
                        a, b = f(sd)
                        per[sd] = {x: (None if g(a, sub, ts)[x] is None or g(b, sub, ts)[x] is None else g(a, sub, ts)[x]-g(b, sub, ts)[x]) for x in keys}
                        P.append(dict(comparison=name, subset=sub, threshold_scope=ts, seed=sd, minuend=a, subtrahend=b, **per[sd]))
                    mn = {x: mean([per[sd][x] for sd in SEEDS]) for x in keys}
                    P.append(dict(comparison=name, subset=sub, threshold_scope=ts, seed='mean', minuend=f('s')[0].replace('s', '_s'), subtrahend=f('s')[1].replace('s', '_s'), **mn))
                    D[(name, sub, ts)] = dict(per=per, mean=mn)
        write_csv(RF/'paired_comparison.csv', P)

        # ---------------- decision (protocol criteria)
        cr = read_json(PROTOCOL)['criteria']
        delta = cr['delta']
        tgt = {4: 'nodule', 7: 'hypertrophic_scar'}
        det = D[('det_B_minus_A', 'S0', 'merged_held40')]
        det3 = D[('det_B_minus_A', 'S3', 'merged_held40')]
        Mk, Wk, info = {}, {}, {}
        undefined = []
        for c, lab in tgt.items():
            v = [det['per'][sd][f'AP50_95_{lab}'] for sd in SEEDS]
            if any(x is None for x in v):
                undefined.append(lab)
                continue
            m = float(np.mean(v))
            Mk[lab] = ge(m, delta[lab]) and sum(pos(x) for x in v) >= 2
            Wk[lab] = le(m, -delta[lab])
            m3 = det3['mean'][f'AP50_95_{lab}']
            info[lab] = dict(dAP_per_seed=dict(zip(SEEDS, v)), dAP_mean=m, delta=delta[lab], positive_seeds=sum(pos(x) for x in v), M=Mk[lab], W=Wk[lab],
                             dAP_mean_S3=m3, sign_S0=sign(m), sign_S3=sign(m3) if m3 is not None else None)
        gd = cr['guards']['detector_B_vs_A_mean_over_seeds']
        G_det = dict(AP50_95=ge(det['mean']['AP50_95'], gd['AP50_95_overall_min']), precision_nodule=ge(det['mean']['precision_nodule'], gd['precision_nodule_min']),
                     precision_hyp=ge(det['mean']['precision_hypertrophic_scar'], gd['precision_hyp_min']))
        sy = D[('sys_C2B_minus_C2', 'S0', 'merged_held40')]
        gs = cr['guards']['system_C2B_vs_C2_mean_over_seeds']
        G_sys = dict(recall=ge(sy['mean']['recall'], gs['recall_min']), tiny_recall=ge(sy['mean']['tiny_recall'], gs['tiny_recall_min']),
                     precision=ge(sy['mean']['precision'], gs['precision_min']), FP_per_image=le(sy['mean']['FP_per_image'], gs['FP_per_image_max']),
                     AP50_95=ge(sy['mean']['AP50_95'], gs['AP50_95_min']))
        ft2g = {LABELS[c]: {sd: ge(sy['per'][sd][f'TP_{LABELS[c]}'], cr['guards']['system_ft2_six_classes_per_seed']['dTP_min']) for sd in SEEDS} for c in FT2_CLASSES}
        G_sys['ft2_six_classes_per_seed'] = all(all(v.values()) for v in ft2g.values())
        gc = cr['guards']['target_class_vs_C2']
        G_cls = {}
        for c, lab in tgt.items():
            q = gc[lab]
            tp = [sy['per'][sd][f'TP_{lab}'] for sd in SEEDS]
            pr = [sy['per'][sd][f'precision_{lab}'] for sd in SEEDS]
            G_cls[lab] = dict(dTP_per_seed=dict(zip(SEEDS, tp)), dPrec_per_seed=dict(zip(SEEDS, pr)),
                              mean_dTP=ge(mean(tp), q['mean_dTP_min']), per_seed_dTP=all(ge(x, q['per_seed_dTP_min']) for x in tp),
                              mean_dPrec=ge(mean(pr), q['mean_dPrec_min']) if all(x is not None for x in pr) else False,
                              per_seed_dPrec=all(ge(x, q['per_seed_dPrec_min']) for x in pr))
            G_cls[lab]['pass'] = all(G_cls[lab][x] for x in ('mean_dTP', 'per_seed_dTP', 'mean_dPrec', 'per_seed_dPrec'))
        comb = {sd: g(f'C2-B{sd}')['TP_nodule']+g(f'C2-B{sd}')['TP_hypertrophic_scar'] >= g('C2')['TP_nodule']+g('C2')['TP_hypertrophic_scar'] for sd in SEEDS}
        R = dict(mean_dAP_nodule_vs_C2=sy['mean']['AP50_95_nodule'], mean_dAP_hyp_vs_C2=sy['mean']['AP50_95_hypertrophic_scar'],
                 AP_both_ge0=ge(sy['mean']['AP50_95_nodule'], 0) and ge(sy['mean']['AP50_95_hypertrophic_scar'], 0),
                 combined_TP_ge_C2_per_seed=comb, combined_ok=sum(comb.values()) >= 2)
        R['pass'] = R['AP_both_ge0'] and R['combined_ok']
        S3_ok = all(info[l]['sign_S0'] == info[l]['sign_S3'] for l in info)
        # technical QA
        tech = dict(reference_reproduction=ref['ok'], pool_qa=read_json(RF/'pool_qa.json')['status'] == 'PASS', qa_cpu=read_json(RF/'qa_cpu.json')['status'] == 'PASS',
                    preflight_step0=read_json(RF/'preflight_gpu.json')['step0']['status'] == 'PASS',
                    runs={c: read_json(PRED/c/'inference_qa.json')['verify']['ok'] for c in CELLS},
                    inference={c: read_json(PRED/c/'inference_qa.json')['status'] == 'PASS' for c in CELLS},
                    undefined_primary=undefined, protected=protected_check('evaluate')['status'] == 'UNCHANGED')
        tech_ok = tech['reference_reproduction'] and tech['pool_qa'] and tech['qa_cpu'] and tech['preflight_step0'] and all(tech['runs'].values()) \
            and all(tech['inference'].values()) and not undefined and tech['protected']
        anyM = any(Mk.values())
        otherW = any(Mk.get(l) and Wk.get(o) for l, o in (('nodule', 'hypertrophic_scar'), ('hypertrophic_scar', 'nodule')))
        gdet_ok, gsys_ok, gcls_ok = all(G_det.values()), all(G_sys.values()), all(v['pass'] for v in G_cls.values())
        if not tech_ok:
            verdict = 'TECHNICAL_FAILURE'
        elif not anyM:
            verdict = 'NO_IMPROVEMENT'
        elif otherW or not gdet_ok or not gsys_ok:
            verdict = 'TRADEOFF'
        elif not R['pass'] or not gcls_ok or not S3_ok:
            verdict = 'SIGNAL_VS_CONTROL_ONLY'
        else:
            verdict = 'IMPROVED'
        # legacy gate (unchanged), detector-AP of the system vs B0
        legacy = {}
        for k in SYS:
            A_, B_ = aps[(k, 'S0')]['AP50_95'], aps[('B0', 'S0')]['AP50_95']
            gg = dict(full_vs_deployed=gate(caches[k].metrics(thr[k]['full40_refit']), caches['B0'].metrics(DEPLOYED_THRESHOLDS), A_, B_),
                      full_vs_B0_refit=gate(caches[k].metrics(thr[k]['full40_refit']), caches['B0'].metrics(thr['B0']['full40_refit']), A_, B_, True),
                      held_vs_deployed=gate(caches[k].metrics(thr[k]['merged_held40']), caches['B0'].metrics(DEPLOYED_THRESHOLDS), A_, B_),
                      held_vs_B0_refit=gate(caches[k].metrics(thr[k]['merged_held40']), caches['B0'].metrics(thr['B0']['merged_held40']), A_, B_, True))
            comps_ = list(gg)
            nulls = any(v is None for c in comps_ for v in gg[c]['checks'].values())
            legacy[k] = dict(status='INSUFFICIENT_SUPPORT' if nulls else 'PASS' if all(gg[c]['passes'] for c in comps_) else 'FAIL',
                             failed={c: gg[c]['failed'] for c in comps_ if not gg[c]['passes']}, passes={c: gg[c]['passes'] for c in comps_})
        hist_c2 = read_json(ROOT/'reports/c2_ft2_b0_routing_v1/gates.json')['C2']['status']
        write_json(RF/'legacy_gate.json', dict(at=now(), note='legacy gate unchanged (scripts/skin_multicondition_v4/gates.py); separate from the research criterion',
                                               C2_reproduces_historical_status=legacy['C2']['status'] == hist_c2, historical_C2_status=hist_c2, gates=legacy))
        decision = dict(at=now(), criterion='C2B0X_RESEARCH_CRITERION_v1_A', verdict=verdict, technical=tech, technical_ok=tech_ok,
                        M=Mk, W=Wk, target=info, G_det=dict(values={k: det['mean'][x] for k, x in [('AP50_95', 'AP50_95'), ('precision_nodule', 'precision_nodule'), ('precision_hyp', 'precision_hypertrophic_scar')]}, checks=G_det, ok=gdet_ok),
                        G_sys=dict(values={x: sy['mean'][x] for x in ['recall', 'tiny_recall', 'precision', 'FP_per_image', 'AP50_95']}, checks=G_sys, ft2_dTP=dict({LABELS[c]: {sd: sy['per'][sd][f'TP_{LABELS[c]}'] for sd in SEEDS} for c in FT2_CLASSES}), ft2_checks=ft2g, ok=gsys_ok),
                        G_cls=G_cls, G_cls_ok=gcls_ok, reach_C2=R, S3_consistent=S3_ok,
                        priority=read_json(PROTOCOL)['decision']['priority'], legacy_gate={k: v['status'] for k, v in legacy.items()},
                        interpretation=['delta thresholds are practical improvement thresholds, not significance tests',
                                        'three seeds measure training variation on the same images, not independent cohorts',
                                        'B0 nodule AP is a val40-selected peak (epoch 7); comparisons with B0/C2 on nodule are biased toward B0, B - A is primary',
                                        'arm B changes coverage AND exposure together; no coverage-only effect is claimed'])
        write_json(RF/'decision.json', decision)

        # ---------------- GT transitions (merged_held40, S0) by annotation id
        status = {}
        for k in ['B0', 'C2']+CELLS+[f'C2-{c}' for c in CELLS]:
            rows_ = per_image(coco, recs[k], lambda iid, k=k: thr[k]['merged_held40'][iid])
            status[k] = {aid: v for iid, r in rows_.items() for aid, v in r['status'].items()}
        imgof = {a['id']: a['image_id'] for a in coco['annotations']}
        man = {r['image_id']: r for r in read_jsonl(DATA/'manifest.jsonl')}
        T = []
        for aid, v in sorted(status['C2'].items()):
            if v['cls'] not in TARGET:
                continue
            row = dict(annotation_id=aid, image_id=imgof[aid], group=man[imgof[aid]]['group_id'], cls=LABELS[v['cls']], tiny=v['tiny'], in_S3=imgof[aid] not in SUBSETS['S3'])
            for k in ['B0', 'C2']+CELLS+[f'C2-{c}' for c in CELLS]:
                row[f'TP_{k}'] = int(status[k][aid]['TP'])
            for sd in SEEDS:
                row[f'det_B_vs_A_s{sd}'] = row[f'TP_B{sd}']-row[f'TP_A{sd}']
                row[f'sys_C2B_vs_C2_s{sd}'] = row[f'TP_C2-B{sd}']-row['TP_C2']
            row['det_B_vs_A_sum'] = sum(row[f'det_B_vs_A_s{sd}'] for sd in SEEDS)
            row['sys_C2B_vs_C2_sum'] = sum(row[f'sys_C2B_vs_C2_s{sd}'] for sd in SEEDS)
            T.append(row)
        write_csv(RF/'GT_transitions.csv', T)
        # ---------------- image / group contributions + group bootstrap (descriptive)
        contrib = []
        pim = {k: per_image(coco, recs[k], lambda iid, k=k: thr[k]['merged_held40'][iid]) for k in ['C2']+CELLS+[f'C2-{c}' for c in CELLS]}
        for iid in ids0:
            for c in TARGET:
                r = dict(image_id=iid, group=man[iid]['group_id'], cls=LABELS[c], GT=pim['C2'][iid]['GT'][c])
                for nm, (a, b) in dict(det_B_minus_A=('B', 'A'), sys_C2B_minus_C2=('C2-B', 'C2')).items():
                    dtp = [pim[f'{a}{sd}'][iid]['TP'][c]-(pim[b][iid]['TP'][c] if b == 'C2' else pim[f'{b}{sd}'][iid]['TP'][c]) for sd in SEEDS]
                    dfp = [pim[f'{a}{sd}'][iid]['FP'][c]-(pim[b][iid]['FP'][c] if b == 'C2' else pim[f'{b}{sd}'][iid]['FP'][c]) for sd in SEEDS]
                    r[f'{nm}_dTP_mean'] = float(np.mean(dtp))
                    r[f'{nm}_dFP_mean'] = float(np.mean(dfp))
                contrib.append(r)
        write_csv(RF/'image_contributions.csv', contrib)
        rng = np.random.default_rng(2026)
        groups = sorted({man[i]['group_id'] for i in ids0})
        boot = {}
        for nm in ('det_B_minus_A', 'sys_C2B_minus_C2'):
            for c in TARGET:
                gsum = {gname: sum(r[f'{nm}_dTP_mean'] for r in contrib if r['group'] == gname and r['cls'] == LABELS[c]) for gname in groups}
                obs = sum(gsum.values())
                bs = [sum(gsum[groups[j]] for j in rng.integers(0, len(groups), len(groups))) for _ in range(4000)]
                boot[f'{nm}_{LABELS[c]}'] = dict(observed_dTP_seedmean=obs, group_bootstrap_95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                                  groups=len(groups), per_group=gsum)
        write_json(RF/'uncertainty.json', dict(at=now(), method='cluster bootstrap over the 8 inferred val groups (4000 resamples) of the seed-mean per-image dTP at merged_held40 S0; descriptive only',
                                               limits='8 inferred groups are not verified patients; GT within images are not independent; thresholds were fit on the same val40', results=boot))
        write_json(RF/'evaluation_summary.json', dict(at=now(), thresholds={k: dict(full40_refit=v['full40_refit'], unsupported=v['unsupported'], evaluations=v['evaluations']) for k, v in thr.items()},
                                                    verdict=verdict, cpu_used_hours=used('cpu')/3600))
        print('VERDICT', verdict, json.dumps(info, default=float)[:800], flush=True)


def selftest():
    """Reference-only check of the evaluation glue (never reads candidate predictions):
    caches -> B0/C2 records, historical S0/S3 TP/FP, per-class AP, legacy gate status of C2, and the locked threshold search
    re-run on the B0 records under a scratch name must reproduce the historical B0_P0 thresholds."""
    import tempfile
    global TS
    with session('cpu', 'evaluate_selftest'):
        coco = read_json(VAL)
        folds = read_json(FOLDS)['folds']
        ids0 = sorted(i['id'] for i in coco['images'])
        ids3 = [i for i in ids0 if i not in SUBSETS['S3']]
        recs = dict(B0=read_jsonl(B0_REC), C2=strip_rec(read_jsonl(C2_REC)))
        ref = reference_checks(coco, recs)
        caches = {k: Cache(coco, v) for k, v in recs.items()}
        thr = {k: thresholds_of(k, coco, recs[k], caches['B0'], folds) for k in recs}
        got = {f'{k}_{s}': (caches[k].metrics(thr[k]['merged_held40'], ids)['TP'], caches[k].metrics(thr[k]['merged_held40'], ids)['FP'])
               for k in recs for s, ids in (('S0', ids0), ('S3', ids3))}
        hist_ok = {k: got[k] == HIST[tuple(k.split('_'))] for k in got}
        aps = {k: coco_metrics(coco, validate_predictions(coco, recs[k], 500), 500) for k in recs}
        tmp = Path(tempfile.mkdtemp(prefix='c2b0x_selftest_'))
        TS = tmp
        t = thresholds_of('SELFTEST_B0', coco, recs['B0'], caches['B0'], folds)
        same_thr = t['full40_refit'] == thr['B0']['full40_refit'] and all(t['merged_held40'][i] == thr['B0']['merged_held40'][i] for i in ids0)
        out = dict(at=now(), reference=ref, historical_TP_FP=dict(got={k: list(v) for k, v in got.items()}, ok=hist_ok),
                   AP=dict(B0=dict(all=aps['B0']['AP50_95'], nodule=aps['B0']['per_class']['nodule']['AP50_95'], hyp=aps['B0']['per_class']['hypertrophic_scar']['AP50_95']),
                           C2=dict(all=aps['C2']['AP50_95'], nodule=aps['C2']['per_class']['nodule']['AP50_95'], hyp=aps['C2']['per_class']['hypertrophic_scar']['AP50_95'])),
                   search_on_B0_records_reproduces_B0_P0_thresholds=same_thr, scratch=str(tmp))
        out['status'] = 'PASS' if ref['ok'] and all(hist_ok.values()) and same_thr else 'FAIL'
        write_json(RF/'evaluate_selftest.json', out)
        print(json.dumps(out, indent=1, default=str)[:3000])


if __name__ == '__main__':
    import sys
    if '--selftest' in sys.argv:
        selftest()
    else:
        main()
