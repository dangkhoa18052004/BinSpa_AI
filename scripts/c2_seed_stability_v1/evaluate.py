"""S-10: reference reproduction (B0, C1, FT2_2026, C2_2026), threshold search for FT2_s/C2_s (s = 43, 44; unchanged V3.1/V4, full40 + 8 folds),
per-seed tables, legacy gates (4 comparisons) for FT2_s and C2_s, same-scope comparisons, C2_s - FT2_s, C1 relation of C2_s.
S-11: mean / sample SD / min / max over seeds 2026/43/44, stability rule (locked), per-seed paired bootstrap, transitions."""
import csv
import time
from collections import Counter
import numpy as np
from .common import *
import scripts.full_train_lr_pilot_v1.search as pilot_search
from scripts.skin_multicondition_v4.cache import Cache, metric_counts
from scripts.skin_multicondition_v4.gates import gate
from scripts.skin_multicondition_v1.evaluation.evaluator import coco_metrics, validate_predictions
from scripts.skin_multicondition_v1.error_analysis import size_bin

pilot_search.CONFIG = CF  # in-process only: new results record this round's protocol hash; writes only to RS(seed)/threshold_search
EPS = 1e-12
COMPS = ['full_vs_deployed', 'full_vs_B0_refit', 'held_vs_deployed', 'held_vs_B0_refit']
KEYS = ['TP', 'FP', 'FN', 'GT', 'recall', 'small_recall', 'precision', 'FP_per_image', 'macro_recall', 'macro_acne_recall', 'macro_F1']
STAT = ['recall', 'small_recall', 'precision', 'FP_per_image', 'AP50_95', 'AP50', 'macro_F1', 'macro_acne_recall'] + [f'{m}_{l}' for l in ['nodule', 'hypertrophic_scar', 'atrophic_scar', 'melasma'] for m in ['recall', 'precision']]
BOOT = ['recall', 'small_recall', 'precision', 'FP_per_image', 'macro_acne_recall', 'macro_F1'] + [f'recall_{l}' for l in LABELS] + [f'precision_{LABELS[k]}' for k in [4, 5, 6, 7]]


def strip(recs):
    return [dict(r, predictions=[{a: b for a, b in p.items() if a != 'source'} for p in r['predictions']]) for r in recs]


def systems():
    s = dict(B0=(B0_REC, PP/'threshold_search', 'B0_P0', None), C1=(C1_REC, C1R/'threshold_search', 'SYS', None),
             FT2_2026=(FT2_REC, FT2R/'threshold_search', 'FT2', FT2_PROTOCOL_SHA), C2_2026=(C2_REC, C2R/'threshold_search', 'C2', C2_PROTOCOL_SHA))
    for sd in SEEDS_NEW:
        s[f'FT2_{sd}'] = (RS(sd)/'validation/FT2/predictions.jsonl', RS(sd)/'threshold_search', 'FT2', 'NEW')
        s[f'C2_{sd}'] = (RS(sd)/'predictions_C2/predictions.jsonl', RS(sd)/'threshold_search', 'C2', 'NEW')
    return s


def flat(mm, ap=None):
    d = {k: mm[k] for k in ['recall', 'small_recall', 'precision', 'FP_per_image', 'macro_acne_recall', 'macro_F1']}
    for k in range(8):
        d[f'recall_{LABELS[k]}'] = mm['per_class'][k]['recall']
        d[f'precision_{LABELS[k]}'] = mm['per_class'][k]['precision']
    if ap is not None:
        d['AP50_95'], d['AP50'] = ap['AP50_95'], ap['AP50']
    return d


def relation(a, c):
    """FT1 plan 8.3 rule; a/c = {scope: flat vector with AP}."""
    per = {}
    for s in ['full40_refit', 'merged_held40']:
        rows = {}
        for k in [x for x in a[s] if x != 'AP50']:
            if a[s][k] is None or c[s][k] is None:
                rows[k] = 'UNDEFINED'
                continue
            d = (c[s][k]-a[s][k]) if k == 'FP_per_image' else (a[s][k]-c[s][k])
            rows[k] = 'better' if d > EPS else 'worse' if d < -EPS else 'equal'
        per[s] = rows
    if any(v == 'UNDEFINED' for s in per for v in per[s].values()):
        return 'INSUFFICIENT_SUPPORT', per
    worse = {s: [k for k, v in per[s].items() if v == 'worse'] for s in per}
    better = {s: [k for k, v in per[s].items() if v == 'better'] for s in per}
    strict = [k for k in ['recall', 'small_recall', 'precision', 'FP_per_image', 'AP50_95'] if per['merged_held40'][k] == 'better']
    if not worse['full40_refit'] and not worse['merged_held40'] and strict:
        return 'OBSERVED_DOMINANCE_OVER_C1', per
    if not worse['full40_refit'] and not worse['merged_held40'] and not better['full40_refit'] and not better['merged_held40']:
        return 'MATCHED_C1_OBSERVED', per
    if not better['full40_refit'] and not better['merged_held40']:
        return 'BELOW_C1_OBSERVED', per
    return 'TRADEOFF_WITH_C1', per


def main():
    protected_check()
    ev = read_json(RF/'evaluation_lock.json')
    assert ev['status'] == 'LOCKED' and all(sha(ROOT/f) == h for f, h in ev['evaluator_code'].items())
    assert all(read_json(RS(s)/'merge_trace_summary.json')['status'] == 'PASS' for s in SEEDS_NEW)
    task('S-10', 'IN_PROGRESS', 'evaluation')
    with session('cpu', 'S-10_11_evaluate') as deadline:
        coco = read_json(DATA/'coco/val.json')
        folds = read_json(FOLDS)['folds']
        S = systems()
        recs = {k: (strip(read_jsonl(v[0])) if k.startswith(('C1', 'C2')) else read_jsonl(v[0])) for k, v in S.items()}
        caches = {k: Cache(coco, v) for k, v in recs.items()}
        aps = {k: coco_metrics(coco, validate_predictions(coco, v, 500), 500) for k, v in recs.items()}
        res = {}
        for k, (_, d, pre, psha) in S.items():
            res[k] = {}
            for name, fit, held in [('full', None, None)]+[(f['name'], f['fit_ids'], f['held_ids']) for f in folds]:
                path = d/f'{pre}_{name}'
                if (path/'result.json').exists():
                    res[k][name] = read_json(path/'result.json')
                else:
                    assert psha == 'NEW', f'missing reference result {path}'
                    assert time.monotonic() < deadline-60, 'INCOMPLETE_RESOURCE CPU'
                    res[k][name] = pilot_search.search(coco, recs[k], caches['B0'], path, fit, held)
                r = res[k][name]
                if psha == 'NEW':
                    assert r['protocol_sha256'] == sha(CF/'protocol.json') and r['evaluations'] <= 21000
                elif psha:
                    assert r['protocol_sha256'] == psha
        held, full, unsup = {}, {}, {}
        for k in S:
            held[k] = {iid: res[k][f['name']]['thresholds'] for f in folds for iid in f['held_ids']}
            assert all(not set(res[k][f['name']]['fit_ids']) & set(f['held_ids']) for f in folds)
            full[k] = res[k]['full']['thresholds']
            unsup[k] = [dict(fold=f['name'], class_id=c) for f in folds for c in res[k][f['name']]['unsupported_classes'] if c in PROTECTED]
        m = {k: dict(full40_fixed=caches[k].metrics(THRESHOLDS), full40_refit=caches[k].metrics(full[k]), merged_held40=caches[k].metrics(held[k])) for k in S}
        rep = {(r['model'], r['scope']): r for r in csv.DictReader(open(C2R/'comparison.csv', encoding='utf8'))}
        lab = dict(B0='B0', C1='C1_B0+NB1_routed', FT2_2026='FT2_shifted_context_EMA60', C2_2026='C2_FT2+B0_routed')
        rr = {k: {s: m[k][s]['TP'] == int(rep[(lab[k], s)]['TP']) and m[k][s]['FP'] == int(rep[(lab[k], s)]['FP']) and abs(aps[k]['AP50_95']-float(rep[(lab[k], s)]['AP50_95_500'])) <= 1e-9
                  for s in ['full40_fixed', 'full40_refit', 'merged_held40']} for k in lab}
        write_json(RF/'reference_reproduction.json', dict(at=now(), all_match=all(all(v.values()) for v in rr.values()), references=rr, note='reused predictions + thresholds; metrics recomputed vs reports/c2_ft2_b0_routing_v1/comparison.csv'))
        assert all(all(v.values()) for v in rr.values())
        rows, pcs = [], []
        for k in S:
            for s in ['full40_fixed', 'full40_refit', 'merged_held40']:
                rows.append(dict(system=k, scope=s, **{x: m[k][s][x] for x in KEYS}, AP50=aps[k]['AP50'], AP50_95_500=aps[k]['AP50_95'], detectors=2 if k.startswith(('C1', 'C2')) else 1))
                pcs += [dict(system=k, scope=s, **c) for c in m[k][s]['per_class']]
        write_csv(RF/'comparison_all_seeds.csv', rows, list(rows[0]))
        write_csv(RF/'per_class_all_seeds.csv', pcs, list(pcs[0]))
        gates = {}
        for k in [x for x in S if x.startswith(('FT2_', 'C2_'))]:
            A, B = aps[k]['AP50_95'], aps['B0']['AP50_95']
            g = dict(full_vs_deployed=gate(m[k]['full40_refit'], m['B0']['full40_fixed'], A, B), full_vs_B0_refit=gate(m[k]['full40_refit'], m['B0']['full40_refit'], A, B, True),
                     held_vs_deployed=gate(m[k]['merged_held40'], m['B0']['full40_fixed'], A, B), held_vs_B0_refit=gate(m[k]['merged_held40'], m['B0']['merged_held40'], A, B, True),
                     unsupported_protected=unsup[k]+unsup['B0'])
            nulls = {c: [x for x, v in g[c]['checks'].items() if v is None] for c in COMPS}
            g['status'] = 'INSUFFICIENT_SUPPORT' if any(nulls.values()) or g['unsupported_protected'] else 'PASS' if all(g[c]['passes'] for c in COMPS) else 'FAIL'
            g['same_scope'] = dict(full_vs_B0_refit=g['full_vs_B0_refit']['passes'], held_vs_B0_refit=g['held_vs_B0_refit']['passes'])
            gates[k] = g
        reused_ok = gates['C2_2026']['status'] == read_json(C2R/'gates.json')['C2']['status'] and gates['FT2_2026']['status'] == read_json(FT2R/'gates.json')['FT2']['status']
        write_json(RF/'gates_all_seeds.json', dict(at=now(), gate_sha256=sha(GATES), gates=gates, seed2026_matches_previous_rounds=reused_ok,
                                                   legacy_note='legacy gate unchanged; held_vs_deployed keeps B0 deployed (nodule 18/32); legacy FAIL stays FAIL regardless of the stability verdict'))
        vec = {k: {s: flat(m[k][s], aps[k]) for s in ['full40_refit', 'merged_held40']} for k in S}
        rel = {k: relation(vec[k], vec['C1']) for k in S if k.startswith('C2_')}
        deltas = {sd: {s: {x: (None if vec[f'C2_{sd}'][s][x] is None or vec[f'FT2_{sd}'][s][x] is None else vec[f'C2_{sd}'][s][x]-vec[f'FT2_{sd}'][s][x]) for x in vec['B0'][s]}
                       for s in ['full40_refit', 'merged_held40']} for sd in SEEDS_ALL}
        stats = {}
        for fam in ['FT2', 'C2']:
            stats[fam] = {}
            for s in ['merged_held40', 'full40_refit']:
                stats[fam][s] = {}
                for x in STAT:
                    v = np.array([vec[f'{fam}_{sd}'][s][x] for sd in SEEDS_ALL], float)
                    stats[fam][s][x] = dict(per_seed={str(sd): float(a) for sd, a in zip(SEEDS_ALL, v)}, mean=float(v.mean()), sd=float(v.std(ddof=1)), min=float(v.min()), max=float(v.max()),
                                            B0=vec['B0'][s][x], C1=vec['C1'][s][x])
        cond = {}
        for sd in SEEDS_ALL:
            a, b = vec[f'C2_{sd}']['merged_held40'], vec['B0']['merged_held40']
            cond[str(sd)] = dict(held_vs_B0_refit=gates[f'C2_{sd}']['held_vs_B0_refit']['passes'], recall_gt_B0=a['recall'] > b['recall']+EPS, tiny_gt_B0=a['small_recall'] > b['small_recall']+EPS,
                                 precision_gt_B0=a['precision'] > b['precision']+EPS, FP_lt_B0=a['FP_per_image'] < b['FP_per_image']-EPS, AP_ge_B0=a['AP50_95'] >= b['AP50_95']-EPS,
                                 held_vs_B0_refit_failed=gates[f'C2_{sd}']['held_vs_B0_refit']['failed'])
        valid_new = all((US(s)/'train/run_manifest.json').exists() and read_json(US(s)/'train/run_manifest.json')['status'] == 'COMPLETE' for s in SEEDS_NEW)
        allok = all(all(v for k, v in c.items() if k != 'held_vs_B0_refit_failed') for c in cond.values())
        verdict = 'INCOMPLETE' if not valid_new else 'CONSISTENT_DEVELOPMENT_GAIN' if allok else 'MIXED_SEED_EVIDENCE'
        failing = {sd: [k for k, v in c.items() if k != 'held_vs_B0_refit_failed' and not v] for sd, c in cond.items()}
        write_json(RF/'stability.json', dict(at=now(), verdict=verdict, rule=read_json(CF/'protocol.json')['stability_rule'], conditions=cond, failing=failing, stats=stats,
                                             C1_relation={k: v[0] for k, v in rel.items()}, C1_relation_detail={k: v[1] for k, v in rel.items()}, C2_minus_FT2=deltas,
                                             legacy={k: g['status'] for k, g in gates.items()}, legacy_failed={k: {c: g[c]['failed'] for c in COMPS if not g[c]['passes']} for k, g in gates.items()},
                                             variance_sources=dict(between_seed='SD over 3 training seeds (sample-order/augmentation; same B0 init)', validation_sampling='per-seed paired bootstrap over 8 inferred groups',
                                                                   selection_bias='val40 reused across many rounds; routing chosen after viewing FT2 val; not removable by seeds/bootstrap'),
                                             notes=['3 seeds x the same 40 images are not 120 independent images', 'no best-seed selection; C2_2026 stays the baseline candidate', 'no FT1 counterpart seeds: no multi-seed causal claim about the manifest']))
        task('S-10', 'DONE', f"reference_reproduction.json (all match), comparison_all_seeds.csv, per_class_all_seeds.csv, gates_all_seeds.json ({ {k: g['status'] for k, g in gates.items()} })")
        # ---- S-11 bootstrap + transitions
        task('S-11', 'IN_PROGRESS', 'bootstrap + transitions')
        gt = np.stack([caches['B0'].denominators(f['held_ids'])[0] for f in folds])
        sz = np.stack([caches['B0'].denominators(f['held_ids'])[1] for f in folds])
        ns = np.array([len(f['held_ids']) for f in folds])
        boot = {}
        pairs = [(f'C2_{sd}', 'B0') for sd in SEEDS_ALL]+[(f'C2_{sd}', f'FT2_{sd}') for sd in SEEDS_ALL]+[(f'FT2_{sd}', 'B0') for sd in SEEDS_ALL]
        cnt = {k: np.stack([caches[k].counts(held[k], f['held_ids']) for f in folds]) for k in S}
        rng = np.random.default_rng(SEED)
        idx = [rng.integers(0, 8, 8) for _ in range(2000)]
        samples = {k: np.array([[np.nan if v is None else v for v in flat(metric_counts(cnt[k][ix].sum(0), gt[ix].sum(0), sz[ix].sum(0), int(ns[ix].sum()))).values()] for ix in idx], float)
                   for k in {x for p in pairs for x in p}}
        point = {k: flat(metric_counts(cnt[k].sum(0), gt.sum(0), sz.sum(0), int(ns.sum()))) for k in samples}
        names = list(point['B0'])
        for a, b in pairs:
            d = samples[a]-samples[b]
            boot[f'{a}_minus_{b}'] = {lab_: dict(point=None if point[a][lab_] is None or point[b][lab_] is None else point[a][lab_]-point[b][lab_],
                                                 CI95=np.quantile(d[np.isfinite(d[:, j]), j], [.025, .975]).tolist() if np.isfinite(d[:, j]).any() else None,
                                                 valid_repeats=int(np.isfinite(d[:, j]).sum())) for j, lab_ in enumerate(names) if lab_ in BOOT}
        write_json(RF/'paired_bootstrap.json', dict(at=now(), scope='merged_held40', repeats=2000, seed=SEED, unit='8 inferred groups (fold held sets)', results=boot,
                                                    note='same resampled group indices for every pair; CI = validation-sampling uncertainty of one seed, not between-seed variability'))
        images = {im['id']: im for im in coco['images']}
        hit = {k: caches[k].matched_ids(held[k]) for k in S}
        tr, summ = [], {}
        for a in coco['annotations']:
            x, y, w, h = a['bbox']
            row = dict(annotation_id=a['id'], image_id=a['image_id'], label=LABELS[a['category_id']-1], size=size_bin([x, y, x+w, y+h], images[a['image_id']]),
                       **{f'{k}_TP': a['id'] in hit[k] for k in S})
            row['C2_TP_seed_count'] = sum(row[f'C2_{sd}_TP'] for sd in SEEDS_ALL)
            row['FT2_TP_seed_count'] = sum(row[f'FT2_{sd}_TP'] for sd in SEEDS_ALL)
            tr.append(row)
        write_csv(RF/'GT_status_all_seeds_held.csv', tr, list(tr[0]))
        for fam in ['C2', 'FT2']:
            summ[fam] = {}
            for l in LABELS+['tiny']:
                rs = [r for r in tr if (r['size'] == 'lt8px' if l == 'tiny' else r['label'] == l)]
                summ[fam][l] = {f'TP_in_{n}_of_3_seeds': sum(r[f'{fam}_TP_seed_count'] == n for r in rs) for n in range(4)}
        for sd in SEEDS_NEW:
            for ref in ['B0', 'C2_2026']:
                summ[f'C2_{sd}_vs_{ref}'] = dict(gain=sum(r[f'C2_{sd}_TP'] and not r[f'{ref}_TP'] for r in tr), loss=sum(r[f'{ref}_TP'] and not r[f'C2_{sd}_TP'] for r in tr),
                                                 nodule=dict(gain=sum(r[f'C2_{sd}_TP'] and not r[f'{ref}_TP'] for r in tr if r['label'] == 'nodule'), loss=sum(r[f'{ref}_TP'] and not r[f'C2_{sd}_TP'] for r in tr if r['label'] == 'nodule')),
                                                 hypertrophic=dict(gain=sum(r[f'C2_{sd}_TP'] and not r[f'{ref}_TP'] for r in tr if r['label'] == 'hypertrophic_scar'), loss=sum(r[f'{ref}_TP'] and not r[f'C2_{sd}_TP'] for r in tr if r['label'] == 'hypertrophic_scar')))
        write_json(RF/'transitions_summary.json', dict(at=now(), scope='merged_held40', summary=summ))
        per_group = []
        for f in folds:
            row = dict(fold=f['name'], images=len(f['held_ids']))
            for k in S:
                mm = caches[k].metrics(held[k], f['held_ids'])
                row.update({f'{k}_TP': mm['TP'], f'{k}_FP': mm['FP'], f'{k}_recall': mm['recall']})
            per_group.append(row)
        write_csv(RF/'per_group_all_seeds.csv', per_group, list(per_group[0]))
        write_json(RF/'threshold_search_summary.json', dict(at=now(), **{k: dict(full=full[k], evaluations={n: r['evaluations'] for n, r in res[k].items()}) for k in S if k.endswith(('_43', '_44'))},
                                                             AP={k: dict(AP50=aps[k]['AP50'], AP50_95=aps[k]['AP50_95']) for k in S}))
    task('S-11', 'DONE', f"stability.json ({verdict}), paired_bootstrap.json, GT_status_all_seeds_held.csv, transitions_summary.json, per_group_all_seeds.csv")
    print('VERDICT', verdict, failing, flush=True)
    print('LEGACY', {k: (g['status'], {c: g[c]['failed'] for c in COMPS if not g[c]['passes']}) for k, g in gates.items()}, flush=True)
    print('C1', {k: v[0] for k, v in rel.items()}, flush=True)
    for r in rows:
        if r['scope'] != 'full40_fixed':
            print(r['system'].ljust(9), r['scope'].ljust(14), r['TP'], r['FP'], round(r['recall'], 4), round(r['small_recall'], 4), round(r['precision'], 4), round(r['FP_per_image'], 2), round(r['macro_F1'], 4), round(r['AP50_95_500'], 4), flush=True)


if __name__ == '__main__':
    main()
