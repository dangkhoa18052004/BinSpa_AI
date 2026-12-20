"""F2-10: FT2 threshold search (unchanged V3.1/V4 algorithm, full40 + 8 folds); B0/NB1/C1/FT1 reused; 5 models x 3 scopes;
A legacy gate (4 comparisons, gates.py unchanged); B C1 relation (FT1 plan 8.3 rules); C FT2 vs FT1 (manifest effect, locked rules)."""
import time
from .common import *
import scripts.full_train_lr_pilot_v1.search as pilot_search
from scripts.skin_multicondition_v4.cache import Cache
from scripts.skin_multicondition_v4.gates import gate
from scripts.skin_multicondition_v1.evaluation.evaluator import coco_metrics, validate_predictions

pilot_search.CONFIG = CF  # in-process only: FT2 results record this round's protocol hash; algorithm/budget unchanged; writes only to RF paths given below
EPS = 1e-12
MODELS = ['B0', 'NB1', 'C1', 'FT1', 'FT2']
LABEL = dict(B0='B0', NB1='NB1_EMA60', C1='C1_B0+NB1_routed', FT1='FT1_B0-FT-NB1_EMA60', FT2='FT2_shifted_context_EMA60')
KEYS = ['TP', 'FP', 'FN', 'GT', 'recall', 'small_recall', 'precision', 'FP_per_image', 'macro_recall', 'macro_acne_recall', 'macro_F1']
PROT = dict(nodule=4, hypertrophic_scar=7, atrophic_scar=6, melasma=5)


def strip(recs):
    return [dict(r, predictions=[{a: b for a, b in p.items() if a != 'source'} for p in r['predictions']]) for r in recs]


def load_all():
    coco = read_json(DATA/'coco/val.json')
    folds = read_json(FOLDS)['folds']
    recs = dict(B0=read_jsonl(B0_REC), NB1=read_jsonl(NB1_REC), C1=strip(read_jsonl(C1_REC)), FT1=read_jsonl(FT1_REC), FT2=read_jsonl(FT2_REC))
    return coco, folds, recs


def thresholds(folds, caches, coco, recs, deadline=None):
    src = dict(B0=(PP/'threshold_search', 'B0_P0'), NB1=(NB1R/'threshold_search', 'NB1'), C1=(C1R/'threshold_search', 'SYS'), FT1=(FT1R/'threshold_search', 'FT1'), FT2=(RF/'threshold_search', 'FT2'))
    res = {}
    for k, (d, pre) in src.items():
        res[k] = {}
        for name, fit, held in [('full', None, None)]+[(f['name'], f['fit_ids'], f['held_ids']) for f in folds]:
            path = d/f'{pre}_{name}'
            if (path/'result.json').exists():
                res[k][name] = read_json(path/'result.json')
            else:
                assert k == 'FT2', f'missing reference threshold result {path}'
                assert deadline is None or time.monotonic() < deadline-60, 'INCOMPLETE_RESOURCE CPU'
                res[k][name] = pilot_search.search(coco, recs['FT2'], caches['B0'], path, fit, held)
    for n, r in res['FT2'].items():
        assert r['protocol_sha256'] == sha(CF/'protocol.json') and r['evaluations'] <= 21000
    for n, r in res['FT1'].items():
        assert r['protocol_sha256'] == FT1_PROTOCOL_SHA
    return res


def scopes(folds, caches, res):
    held_maps, unsupported, full_th = {}, {}, {}
    for k in MODELS:
        held_maps[k], unsupported[k] = {}, []
        for f in folds:
            r = res[k][f['name']]
            assert not set(r['fit_ids']) & set(f['held_ids'])
            held_maps[k].update({iid: r['thresholds'] for iid in f['held_ids']})
            unsupported[k] += [dict(fold=f['name'], class_id=c) for c in r['unsupported_classes'] if c in PROTECTED]
        full_th[k] = res[k]['full']['thresholds']
    m = {k: dict(full40_fixed=caches[k].metrics(THRESHOLDS), full40_refit=caches[k].metrics(full_th[k]), merged_held40=caches[k].metrics(held_maps[k])) for k in MODELS}
    return m, held_maps, full_th, unsupported


def vec(mm, ap):
    d = {k: mm[k] for k in ['recall', 'small_recall', 'precision', 'macro_acne_recall', 'macro_F1']}
    d['AP50_95'] = ap
    d['FP_per_image'] = mm['FP_per_image']
    for k in range(8):
        d[f'recall_{LABELS[k]}'] = mm['per_class'][k]['recall']
        d[f'precision_{LABELS[k]}'] = mm['per_class'][k]['precision']
    return d


def relation(m, aps, cand='FT2'):
    """FT1 plan 8.3: candidate vs C1 in full40_refit and merged_held40 (higher better except FP_per_image)."""
    per = {}
    for s in ['full40_refit', 'merged_held40']:
        a, c = vec(m[cand][s], aps[cand]['AP50_95']), vec(m['C1'][s], aps['C1']['AP50_95'])
        rows = {}
        for k in a:
            if a[k] is None or c[k] is None:
                rows[k] = {cand: a[k], 'C1': c[k], 'delta': None, 'status': 'UNDEFINED'}
                continue
            d = (c[k]-a[k]) if k == 'FP_per_image' else (a[k]-c[k])   # positive = candidate better
            rows[k] = {cand: a[k], 'C1': c[k], f'delta_{cand}_minus_C1': a[k]-c[k], 'status': 'better' if d > EPS else 'worse' if d < -EPS else 'equal'}
        per[s] = rows
    if any(r['status'] == 'UNDEFINED' for s in per for r in per[s].values()):
        cls = 'INSUFFICIENT_SUPPORT'
    else:
        worse = {s: [k for k, r in per[s].items() if r['status'] == 'worse'] for s in per}
        better = {s: [k for k, r in per[s].items() if r['status'] == 'better'] for s in per}
        strict = [k for k in ['recall', 'small_recall', 'precision', 'FP_per_image', 'AP50_95'] if per['merged_held40'][k]['status'] == 'better']
        if not worse['full40_refit'] and not worse['merged_held40'] and strict:
            cls = 'OBSERVED_DOMINANCE_OVER_C1'
        elif not worse['full40_refit'] and not worse['merged_held40'] and not better['full40_refit'] and not better['merged_held40']:
            cls = 'MATCHED_C1_OBSERVED'
        elif not better['full40_refit'] and not better['merged_held40']:
            cls = 'BELOW_C1_OBSERVED'
        else:
            cls = 'TRADEOFF_WITH_C1'
    return cls, per


def manifest_effect(m, aps):
    """C: FT2 vs FT1 (locked rules in evaluation_lock.json -> FT2_vs_FT1)."""
    deltas = {}
    for s in ['full40_refit', 'merged_held40']:
        a, b, z = vec(m['FT2'][s], aps['FT2']['AP50_95']), vec(m['FT1'][s], aps['FT1']['AP50_95']), vec(m['B0'][s], aps['B0']['AP50_95'])
        deltas[s] = {k: dict(FT2=a[k], FT1=b[k], B0=z[k], C1=vec(m['C1'][s], aps['C1']['AP50_95'])[k], delta_FT2_minus_FT1=None if a[k] is None or b[k] is None else a[k]-b[k],
                             delta_FT2_minus_B0=None if a[k] is None or z[k] is None else a[k]-z[k]) for k in a}
    prot = {}
    for lab, c in PROT.items():
        k = f'recall_{lab}'
        up = [deltas[s][k]['delta_FT2_minus_FT1'] > EPS for s in deltas]
        down = [deltas[s][k]['delta_FT2_minus_FT1'] <= EPS for s in deltas]
        tol = .01 if lab == 'atrophic_scar' else 0.
        h = m['FT2']['merged_held40']['per_class'][c]
        prot[lab] = dict(recovery_vs_FT1='RECOVERED_VS_FT1' if all(up) else 'NOT_RECOVERED' if all(down) else 'MIXED',
                         level_vs_B0='AT_OR_ABOVE_B0' if deltas['merged_held40'][k]['FT2'] >= deltas['merged_held40'][k]['B0']-tol-EPS else 'BELOW_B0',
                         held=dict(FT2=f"{h['TP']}/{h['GT']}", FT1=f"{m['FT1']['merged_held40']['per_class'][c]['TP']}/{h['GT']}", B0=f"{m['B0']['merged_held40']['per_class'][c]['TP']}/{h['GT']}",
                                   C1=f"{m['C1']['merged_held40']['per_class'][c]['TP']}/{h['GT']}"),
                         refit=dict(FT2=f"{m['FT2']['full40_refit']['per_class'][c]['TP']}/{h['GT']}", FT1=f"{m['FT1']['full40_refit']['per_class'][c]['TP']}/{h['GT']}",
                                    B0=f"{m['B0']['full40_refit']['per_class'][c]['TP']}/{h['GT']}", C1=f"{m['C1']['full40_refit']['per_class'][c]['TP']}/{h['GT']}"))
    tiny = dict(FT2=m['FT2']['merged_held40']['small_recall'], FT1=m['FT1']['merged_held40']['small_recall'], B0=m['B0']['merged_held40']['small_recall'], C1=m['C1']['merged_held40']['small_recall'])
    tiny['kept_vs_FT1'] = tiny['FT2'] >= tiny['FT1']-EPS
    tiny['kept_vs_B0'] = tiny['FT2'] >= tiny['B0']-EPS
    return dict(deltas=deltas, protected=prot, tiny_held=tiny)


def main():
    protected_check()
    ev = read_json(RF/'evaluation_lock.json')
    assert ev['status'] == 'LOCKED' and all(sha(ROOT/f) == h for f, h in ev['evaluator_code'].items()), 'evaluator code changed after lock'
    assert read_json(RF/'reference_reproduction.json')['all_match']
    task('F2-10', 'IN_PROGRESS', 'threshold search + gates')
    with session('cpu', 'F2-10_evaluate') as deadline:
        coco, folds, recs = load_all()
        caches = {k: Cache(coco, v) for k, v in recs.items()}
        aps = {k: coco_metrics(coco, validate_predictions(coco, v, 500), 500) for k, v in recs.items()}
        res = thresholds(folds, caches, coco, recs, deadline)
        m, held_maps, full_th, unsupported = scopes(folds, caches, res)
        assert m['B0']['full40_refit']['TP'] == 1796 and m['B0']['merged_held40']['TP'] == 1780 and m['C1']['merged_held40']['TP'] == 1884 and m['FT1']['merged_held40']['TP'] == 1883
        assert m['FT2']['full40_refit']['TP'] == res['FT2']['full']['fit_metrics']['TP']
        rows, per_class, per_size = [], [], []
        how = dict(full40_fixed='historical B0 thresholds (descriptive)', full40_refit='fit-only refit on 40 (selection optimism)', merged_held40='8 group folds fit35/held5 (primary development analysis)')
        for k in MODELS:
            for s in ['full40_fixed', 'full40_refit', 'merged_held40']:
                mm = m[k][s]
                rows.append(dict(model=LABEL[k], scope=s, threshold_method=how[s], **{x: mm[x] for x in KEYS}, AP50=aps[k]['AP50'], AP50_95_500=aps[k]['AP50_95'],
                                 passes_per_image=20.75 if k == 'C1' else 10.375, detectors=2 if k == 'C1' else 1))
                per_class += [dict(model=LABEL[k], scope=s, **c, AP50=aps[k]['per_class'][c['label']]['AP50'], AP50_95=aps[k]['per_class'][c['label']]['AP50_95']) for c in mm['per_class']]
                per_size += [dict(model=LABEL[k], scope=s, size=z, **v) for z, v in mm['per_size'].items()]
        write_csv(RF/'comparison.csv', rows, list(rows[0]))
        write_csv(RF/'per_class.csv', per_class, list(per_class[0]))
        write_csv(RF/'per_size.csv', per_size, list(per_size[0]))
        A, B = aps['FT2']['AP50_95'], aps['B0']['AP50_95']
        g = dict(full_vs_deployed=gate(m['FT2']['full40_refit'], m['B0']['full40_fixed'], A, B),
                 full_vs_B0_refit=gate(m['FT2']['full40_refit'], m['B0']['full40_refit'], A, B, True),
                 held_vs_deployed=gate(m['FT2']['merged_held40'], m['B0']['full40_fixed'], A, B),
                 held_vs_B0_refit=gate(m['FT2']['merged_held40'], m['B0']['merged_held40'], A, B, True),
                 unsupported_protected=unsupported['FT2']+unsupported['B0'])
        comps = ['full_vs_deployed', 'full_vs_B0_refit', 'held_vs_deployed', 'held_vs_B0_refit']
        nulls = {c: [k for k, v in g[c]['checks'].items() if v is None] for c in comps}
        g['status'] = 'INSUFFICIENT_SUPPORT' if any(nulls.values()) or g['unsupported_protected'] else 'PASS' if all(g[c]['passes'] for c in comps) else 'FAIL'
        g['not_estimable'] = nulls
        ft1g = read_json(FT1R/'gates.json')['FT1']
        write_json(RF/'gates.json', dict(at=now(), gate_function='skin_multicondition_v4.gates.gate (unchanged)', gate_sha256=sha(GATES),
                                         comparators={'deployed': 'B0 P0 at historical thresholds on full40 (kept for held_vs_deployed to preserve history; not same-scope)', 'B0_refit': 'B0 refit same scope'},
                                         FT2=g, FT1_reference={c: dict(passes=ft1g[c]['passes'], failed=ft1g[c]['failed']) for c in comps}, FT1_status=ft1g['status'],
                                         B0_reference_scopes=dict(full40_fixed=m['B0']['full40_fixed']['recall'], merged_held40=m['B0']['merged_held40']['recall'])))
        cls, per = relation(m, aps)
        write_json(RF/'c1_relation.json', dict(at=now(), classification=cls, eps=EPS, rule='FT1 plan 8.3 (locked in evaluation_lock.json)', scopes=per, FT1_classification=read_json(FT1R/'c1_relation.json')['classification'],
                                               cost_note='C1 = 2 detectors (20.75 passes/image), FT2 = 1 detector (10.375); speed claims only from same-session timing (F2-11)', C1_role='research benchmark kept unchanged'))
        eff = manifest_effect(m, aps)
        write_json(RF/'ft2_vs_ft1.json', dict(at=now(), comparison='FT2 (shifted_context_v1 pool/schedule) minus FT1 (NB1 pool/schedule); same init/recipe/budget/seed/inference', **eff,
                                              rule=read_json(RF/'evaluation_lock.json')['FT2_vs_FT1'], limitation='one seed per arm; val40 reused across rounds; not an independent confirmation'))
        write_json(RF/'threshold_search/summary.json', dict(at=now(), FT2_full=full_th['FT2'], FT2_held={str(k): v for k, v in held_maps['FT2'].items()},
                                                             evaluations={n: r['evaluations'] for n, r in res['FT2'].items()}, unsupported=unsupported,
                                                             references=dict(B0=str(PP/'threshold_search'), NB1=str(NB1R/'threshold_search'), C1=str(C1R/'threshold_search'), FT1=str(FT1R/'threshold_search')),
                                                             AP={k: dict(AP50=aps[k]['AP50'], AP50_95=aps[k]['AP50_95']) for k in aps}))
    task('F2-10', 'DONE', f"comparison.csv, per_class.csv, per_size.csv, gates.json (legacy {g['status']}), c1_relation.json ({cls}), ft2_vs_ft1.json")
    print('GATES', g['status'], {c: g[c]['failed'] for c in comps}, 'C1', cls, flush=True)
    print('PROTECTED', {k: (v['recovery_vs_FT1'], v['level_vs_B0'], v['held']) for k, v in eff['protected'].items()}, eff['tiny_held'], flush=True)
    for r in rows:
        print(r['model'][:12].ljust(12), r['scope'].ljust(14), r['TP'], r['FP'], round(r['recall'], 4), round(r['small_recall'], 4), round(r['precision'], 4), round(r['FP_per_image'], 2), round(r['macro_F1'], 4), round(r['AP50_95_500'], 4), flush=True)


if __name__ == '__main__':
    main()
