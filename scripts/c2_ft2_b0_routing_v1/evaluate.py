"""C2-06: reproduce B0/C1/FT2 reference metrics from their predictions + stored thresholds; C2 threshold search (unchanged V3.1/V4, full40 + 8 folds);
4 systems x 3 scopes; legacy gate (4 comparisons, gates.py unchanged); C2 vs C1 (FT1 plan 8.3 rules); C2 vs FT2 deltas."""
import csv
import time
from .common import *
import scripts.full_train_lr_pilot_v1.search as pilot_search
from scripts.skin_multicondition_v4.cache import Cache
from scripts.skin_multicondition_v4.gates import gate
from scripts.skin_multicondition_v1.evaluation.evaluator import coco_metrics, validate_predictions

pilot_search.CONFIG = CF  # in-process only: C2 results record this round's protocol hash; writes only to RF paths given below
EPS = 1e-12
MODELS = ['B0', 'C1', 'FT2', 'C2']
LABEL = dict(B0='B0', C1='C1_B0+NB1_routed', FT2='FT2_shifted_context_EMA60', C2='C2_FT2+B0_routed')
KEYS = ['TP', 'FP', 'FN', 'GT', 'recall', 'small_recall', 'precision', 'FP_per_image', 'macro_recall', 'macro_acne_recall', 'macro_F1']
PROT = dict(nodule=4, hypertrophic_scar=7, atrophic_scar=6, melasma=5)
FT2_PROTOCOL_SHA = 'd8cd2edcbabca5fae6d02aa2d9646ee213f68971663225fee47d2ac3b964fab9'


def strip(recs):
    return [dict(r, predictions=[{a: b for a, b in p.items() if a != 'source'} for p in r['predictions']]) for r in recs]


def load_all():
    coco = read_json(DATA/'coco/val.json')
    folds = read_json(FOLDS)['folds']
    recs = dict(B0=read_jsonl(B0_REC), C1=strip(read_jsonl(C1_REC)), FT2=read_jsonl(FT2_REC), C2=strip(read_jsonl(C2_REC)))
    return coco, folds, recs


SRC = dict(B0=(PP/'threshold_search', 'B0_P0'), C1=(C1R/'threshold_search', 'SYS'), FT2=(FT2R/'threshold_search', 'FT2'), C2=(RF/'threshold_search', 'C2'))


def thresholds(folds, caches, coco, recs, deadline=None, allow_search=False):
    res = {}
    for k, (d, pre) in SRC.items():
        res[k] = {}
        for name, fit, held in [('full', None, None)]+[(f['name'], f['fit_ids'], f['held_ids']) for f in folds]:
            path = d/f'{pre}_{name}'
            if (path/'result.json').exists():
                res[k][name] = read_json(path/'result.json')
            else:
                assert k == 'C2' and allow_search, f'missing threshold result {path}'
                assert deadline is None or time.monotonic() < deadline-60, 'INCOMPLETE_RESOURCE CPU'
                res[k][name] = pilot_search.search(coco, recs['C2'], caches['B0'], path, fit, held)
    for r in res['C2'].values():
        assert r['protocol_sha256'] == sha(CF/'protocol.json') and r['evaluations'] <= 21000
    for r in res['FT2'].values():
        assert r['protocol_sha256'] == FT2_PROTOCOL_SHA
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


def relation(m, aps, cand='C2'):
    per = {}
    for s in ['full40_refit', 'merged_held40']:
        a, c = vec(m[cand][s], aps[cand]['AP50_95']), vec(m['C1'][s], aps['C1']['AP50_95'])
        rows = {}
        for k in a:
            if a[k] is None or c[k] is None:
                rows[k] = {cand: a[k], 'C1': c[k], 'status': 'UNDEFINED'}
                continue
            d = (c[k]-a[k]) if k == 'FP_per_image' else (a[k]-c[k])
            rows[k] = {cand: a[k], 'C1': c[k], f'delta_{cand}_minus_C1': a[k]-c[k], 'status': 'better' if d > EPS else 'worse' if d < -EPS else 'equal'}
        per[s] = rows
    if any(r['status'] == 'UNDEFINED' for s in per for r in per[s].values()):
        return 'INSUFFICIENT_SUPPORT', per
    worse = {s: [k for k, r in per[s].items() if r['status'] == 'worse'] for s in per}
    better = {s: [k for k, r in per[s].items() if r['status'] == 'better'] for s in per}
    strict = [k for k in ['recall', 'small_recall', 'precision', 'FP_per_image', 'AP50_95'] if per['merged_held40'][k]['status'] == 'better']
    if not worse['full40_refit'] and not worse['merged_held40'] and strict:
        return 'OBSERVED_DOMINANCE_OVER_C1', per
    if not worse['full40_refit'] and not worse['merged_held40'] and not better['full40_refit'] and not better['merged_held40']:
        return 'MATCHED_C1_OBSERVED', per
    if not better['full40_refit'] and not better['merged_held40']:
        return 'BELOW_C1_OBSERVED', per
    return 'TRADEOFF_WITH_C1', per


def reproduce(m, aps):
    rep = {(r['model'], r['scope']): r for r in csv.DictReader(open(FT2R/'comparison.csv', encoding='utf8'))}
    out = {}
    for k in ['B0', 'C1', 'FT2']:
        out[k] = {s: dict(TP=m[k][s]['TP'], FP=m[k][s]['FP'], reported_TP=int(rep[(LABEL[k], s)]['TP']), reported_FP=int(rep[(LABEL[k], s)]['FP']),
                          AP=aps[k]['AP50_95'], reported_AP=float(rep[(LABEL[k], s)]['AP50_95_500']),
                          match=m[k][s]['TP'] == int(rep[(LABEL[k], s)]['TP']) and m[k][s]['FP'] == int(rep[(LABEL[k], s)]['FP']) and abs(aps[k]['AP50_95']-float(rep[(LABEL[k], s)]['AP50_95_500'])) <= 1e-9)
                  for s in ['full40_fixed', 'full40_refit', 'merged_held40']}
    return out


def main():
    protected_check()
    lock = read_json(RF/'protocol_lock.json')
    assert sha(CF/'protocol.json') == lock['protocol_sha256'] and all(sha(ROOT/f) == h for f, h in lock['evaluator_code'].items()), 'protocol/evaluator changed after lock'
    assert read_json(RF/'merge_trace_summary.json')['status'] == 'PASS' and read_json(RF/'online_parity.json')['status'] == 'PASS'
    task('C2-06', 'IN_PROGRESS', 'reference reproduction + threshold search + gates')
    with session('cpu', 'C2-06_evaluate') as deadline:
        coco, folds, recs = load_all()
        caches = {k: Cache(coco, v) for k, v in recs.items()}
        aps = {k: coco_metrics(coco, validate_predictions(coco, v, 500), 500) for k, v in recs.items()}
        # references first (no C2 threshold result needed)
        ref_res = {k: {n: read_json(SRC[k][0]/f'{SRC[k][1]}_{n}/result.json') for n in ['full']+[f['name'] for f in folds]} for k in ['B0', 'C1', 'FT2']}
        hm = {k: {iid: ref_res[k][f['name']]['thresholds'] for f in folds for iid in f['held_ids']} for k in ref_res}
        mref = {k: dict(full40_fixed=caches[k].metrics(THRESHOLDS), full40_refit=caches[k].metrics(ref_res[k]['full']['thresholds']), merged_held40=caches[k].metrics(hm[k])) for k in ref_res}
        rr = reproduce(mref, aps)
        rr_ok = all(s['match'] for v in rr.values() for s in v.values())
        write_json(RF/'reference_reproduction.json', dict(at=now(), all_match=rr_ok, references=rr, prediction_hashes=dict(B0=sha(B0_REC), C1=sha(C1_REC), FT2=sha(FT2_REC)),
                                                          note='B0/C1/FT2 predictions + stored thresholds reused (no re-inference/re-search); metrics recomputed and compared with reports/ft2_shifted_context_v1/comparison.csv'))
        assert rr_ok, 'reference reproduction failed'
        res = thresholds(folds, caches, coco, recs, deadline, allow_search=True)
        m, held_maps, full_th, unsupported = scopes(folds, caches, res)
        assert m['C2']['full40_refit']['TP'] == res['C2']['full']['fit_metrics']['TP']
        rows, per_class, per_size = [], [], []
        how = dict(full40_fixed='historical B0 thresholds (descriptive)', full40_refit='fit-only refit on 40 (selection optimism)', merged_held40='8 group folds fit35/held5 (primary development analysis)')
        for k in MODELS:
            for s in ['full40_fixed', 'full40_refit', 'merged_held40']:
                mm = m[k][s]
                rows.append(dict(model=LABEL[k], scope=s, threshold_method=how[s], **{x: mm[x] for x in KEYS}, AP50=aps[k]['AP50'], AP50_95_500=aps[k]['AP50_95'],
                                 passes_per_image=20.75 if k in ('C1', 'C2') else 10.375, detectors=2 if k in ('C1', 'C2') else 1))
                per_class += [dict(model=LABEL[k], scope=s, **c, AP50=aps[k]['per_class'][c['label']]['AP50'], AP50_95=aps[k]['per_class'][c['label']]['AP50_95'],
                                   source=(ROUTE2[LABELS.index(c['label'])] if k == 'C2' else ROUTE[LABELS.index(c['label'])] if k == 'C1' else k)) for c in mm['per_class']]
                per_size += [dict(model=LABEL[k], scope=s, size=z, **v) for z, v in mm['per_size'].items()]
        write_csv(RF/'comparison.csv', rows, list(rows[0]))
        write_csv(RF/'per_class.csv', per_class, list(per_class[0]))
        write_csv(RF/'per_size.csv', per_size, list(per_size[0]))
        A, B = aps['C2']['AP50_95'], aps['B0']['AP50_95']
        g = dict(full_vs_deployed=gate(m['C2']['full40_refit'], m['B0']['full40_fixed'], A, B),
                 full_vs_B0_refit=gate(m['C2']['full40_refit'], m['B0']['full40_refit'], A, B, True),
                 held_vs_deployed=gate(m['C2']['merged_held40'], m['B0']['full40_fixed'], A, B),
                 held_vs_B0_refit=gate(m['C2']['merged_held40'], m['B0']['merged_held40'], A, B, True),
                 unsupported_protected=unsupported['C2']+unsupported['B0'])
        comps = ['full_vs_deployed', 'full_vs_B0_refit', 'held_vs_deployed', 'held_vs_B0_refit']
        nulls = {c: [k for k, v in g[c]['checks'].items() if v is None] for c in comps}
        g['status'] = 'INSUFFICIENT_SUPPORT' if any(nulls.values()) or g['unsupported_protected'] else 'PASS' if all(g[c]['passes'] for c in comps) else 'FAIL'
        g['not_estimable'] = nulls
        refg = dict(FT2=read_json(FT2R/'gates.json')['FT2'], C1=read_json(C1R/'gates.json')['SYSTEM'])
        write_json(RF/'gates.json', dict(at=now(), gate_function='skin_multicondition_v4.gates.gate (unchanged)', gate_sha256=sha(GATES),
                                         comparators={'deployed': 'B0 P0 at historical thresholds on full40 (kept for held_vs_deployed to preserve history; not same-scope)', 'B0_refit': 'B0 refit same scope'},
                                         C2=g, references={k: dict(status=v.get('status'), failed={c: v[c]['failed'] for c in comps if c in v}) for k, v in refg.items()}))
        cls, per = relation(m, aps)
        write_json(RF/'c1_relation.json', dict(at=now(), classification=cls, eps=EPS, rule='FT1 plan 8.3 (locked)', scopes=per, cost_note='C1 and C2 both 2 detectors (20.75 passes/image)'))
        deltas = {}
        for s in ['full40_refit', 'merged_held40']:
            a, f, b, c = (vec(m[k][s], aps[k]['AP50_95']) for k in ['C2', 'FT2', 'B0', 'C1'])
            deltas[s] = {k: dict(C2=a[k], FT2=f[k], B0=b[k], C1=c[k], delta_C2_minus_FT2=None if a[k] is None or f[k] is None else a[k]-f[k],
                                 delta_C2_minus_B0=None if a[k] is None or b[k] is None else a[k]-b[k], delta_C2_minus_C1=None if a[k] is None or c[k] is None else a[k]-c[k]) for k in a}
        prot = {}
        for lab, c in PROT.items():
            prot[lab] = {s: {k: f"{m[k][s]['per_class'][c]['TP']}/{m[k][s]['per_class'][c]['GT']}" for k in MODELS} for s in ['full40_refit', 'merged_held40']}
            prot[lab]['precision_held'] = {k: m[k]['merged_held40']['per_class'][c]['precision'] for k in MODELS}
            prot[lab]['source_in_C2'] = ROUTE2[c]
        write_json(RF/'c2_vs_ft2.json', dict(at=now(), comparison='C2 (FT2 + B0 for nodule/hypertrophic) vs FT2 alone, B0, C1; same search/folds/evaluator', deltas=deltas, protected=prot,
                                             cost=dict(C2_detectors=2, FT2_detectors=1, passes_per_image=dict(C2=20.75, FT2=10.375), latency='performance.json (C2-08)')))
        write_json(RF/'threshold_search/summary.json', dict(at=now(), C2_full=full_th['C2'], C2_held={str(k): v for k, v in held_maps['C2'].items()}, evaluations={n: r['evaluations'] for n, r in res['C2'].items()},
                                                             unsupported=unsupported, B0_full=full_th['B0'], B0_held={str(k): v for k, v in held_maps['B0'].items()},
                                                             FT2_full=full_th['FT2'], FT2_held={str(k): v for k, v in held_maps['FT2'].items()},
                                                             references={k: str(SRC[k][0]) for k in ['B0', 'C1', 'FT2']}, AP={k: dict(AP50=aps[k]['AP50'], AP50_95=aps[k]['AP50_95']) for k in aps}))
    task('C2-06', 'DONE', f"reference_reproduction.json (all match), comparison.csv, per_class.csv, per_size.csv, gates.json (legacy {g['status']}), c1_relation.json ({cls}), c2_vs_ft2.json")
    print('GATES', g['status'], {c: g[c]['failed'] for c in comps}, 'C1', cls, flush=True)
    print('PROTECTED', {k: (v['merged_held40'], v['full40_refit']) for k, v in prot.items()}, flush=True)
    for r in rows:
        print(r['model'][:12].ljust(12), r['scope'].ljust(14), r['TP'], r['FP'], round(r['recall'], 4), round(r['small_recall'], 4), round(r['precision'], 4), round(r['FP_per_image'], 2), round(r['macro_F1'], 4), round(r['AP50_95_500'], 4), flush=True)


if __name__ == '__main__':
    main()
