"""PIA-06: same bounded threshold search for all 4 cells (full40 + 8 held folds = 36 problems), fixed diagnostic, gates."""
from .common import *
import scripts.full_train_lr_pilot_v1.search as pilot_search
from scripts.skin_multicondition_v4.cache import Cache
from scripts.skin_multicondition_v4.gates import gate
from scripts.skin_multicondition_v1.evaluation.evaluator import coco_metrics, validate_predictions
from .p0check import PILOT_NAME

pilot_search.CONFIG = CP  # result.protocol_sha256 records this round's locked protocol; algorithm/budget untouched


def records_path(w, p):
    return PILOT_R/'validation'/PILOT_NAME[w]/'predictions.jsonl' if p == 'P0' else RP/'predictions'/cell(w, p)/'predictions.jsonl'


def load():
    coco = read_json(DATA/'coco/val.json')
    recs = {cell(w, p): read_jsonl(records_path(w, p)) for w, p in CELLS}
    caches = {c: Cache(coco, r) for c, r in recs.items()}
    aps = {}
    for c, r in recs.items():
        ap = coco_metrics(coco, validate_predictions(coco, r, 500), 500)
        aps[c] = dict(AP50=ap['AP50'], AP500=ap['AP50_95'], per_class=ap.get('per_class'))
    return coco, recs, caches, aps


def solve(coco, recs, caches, deadline):
    folds = read_json(ROOT/'reports/skin_multicondition_v3_1/fold_manifest.json')['folds']
    ref = caches['B0_P0']
    fits, held_maps, unsupported, equivalence = {}, {}, {}, {}
    for c in recs:
        held_maps[c], unsupported[c] = {}, []
        path = RP/'threshold_search'/f'{c}_full'
        r = read_json(path/'result.json') if (path/'result.json').exists() else pilot_search.search(coco, recs[c], ref, path)
        assert r['protocol_sha256'] == sha(CP/'protocol.json') and r['evaluations'] <= 21000
        fits[c] = r
        probs = [('full', r)]
        for f in folds:
            assert time.monotonic() < deadline-60, 'INCOMPLETE_BUDGET'
            path = RP/'threshold_search'/f"{c}_{f['name']}"
            rf = read_json(path/'result.json') if (path/'result.json').exists() else pilot_search.search(coco, recs[c], ref, path, f['fit_ids'], f['held_ids'])
            assert rf['protocol_sha256'] == sha(CP/'protocol.json') and rf['evaluations'] <= 21000
            assert not set(rf['fit_ids']) & set(f['held_ids'])
            held_maps[c].update({iid: rf['thresholds'] for iid in f['held_ids']})
            unsupported[c] += [dict(fold=f['name'], class_id=k) for k in rf['unsupported_classes'] if k in PROTECTED]
            probs.append((f['name'], rf))
        assert set(held_maps[c]) == set(ref.ids)
        if c.endswith('P0'):
            old = PILOT_NAME[c.split('_')[0]]
            eq = []
            for name, rr in probs:
                po = read_json(PILOT_R/'threshold_search'/f'{old}_{name if name != "full" else "full"}'/'result.json')
                eq.append(dict(problem=name, thresholds_equal=po['thresholds'] == rr['thresholds'], evaluations_equal=po['evaluations'] == rr['evaluations'],
                               grid_sha_equal=po['grid_sha256'] == rr['grid_sha256'], fit_counts_equal=po['fit_metrics']['TP'] == rr['fit_metrics']['TP'] and po['fit_metrics']['FP'] == rr['fit_metrics']['FP']))
            equivalence[c] = dict(problems=eq, all_equal=all(all(v for k, v in e.items() if k != 'problem') for e in eq), pilot_source=str(PILOT_R/'threshold_search'))
        print('SEARCH', c, flush=True)
    return fits, held_maps, unsupported, equivalence


def main():
    for w in WEIGHTS:
        assert (RP/'predictions'/cell(w, 'P1')/'predictions.jsonl').exists()
    protected_check()
    task('PIA-06', 'IN_PROGRESS', '36 threshold problems')
    with session('cpu', 'PIA-06_threshold_search_and_gates') as deadline:
        coco, recs, caches, aps = load()
        fits, held_maps, unsupported, equivalence = solve(coco, recs, caches, deadline)
        fixed = {c: caches[c].metrics(THRESHOLDS) for c in recs}
        full = {c: fits[c]['fit_metrics'] for c in recs}
        held = {c: caches[c].metrics(held_maps[c]) for c in recs}
        rows, per_class = [], []
        for c in recs:
            for scope, m, method in [('full40_fixed', fixed[c], 'historical B0 thresholds (diagnostic only)'), ('full40_refit', full[c], 'same fit-only bounded refit on 40'),
                                     ('merged_held40', held[c], '8 source-group folds fit35/held5')]:
                rows.append(dict(cell=c, weights=c.split('_')[0], profile=c.split('_')[1], scope=scope, threshold_method=method,
                                 **{k: m[k] for k in ['TP', 'FP', 'FN', 'GT', 'recall', 'small_recall', 'precision', 'FP_per_image', 'macro_recall', 'macro_acne_recall', 'macro_F1']},
                                 AP50=aps[c]['AP50'], AP500=aps[c]['AP500']))
                per_class += [dict(cell=c, scope=scope, **pc) for pc in m['per_class']]
        write_csv(RP/'comparison.csv', rows, list(rows[0]))
        write_csv(RP/'per_class.csv', per_class, list(per_class[0]))
        base = 'B0_P0'
        gates = {}
        for c in ['B0_P1', 'C_P0', 'C_P1']:
            g = dict(full_vs_deployed=gate(full[c], fixed[base], aps[c]['AP500'], aps[base]['AP500']),
                     full_vs_B0_new=gate(full[c], full[base], aps[c]['AP500'], aps[base]['AP500'], True),
                     held_vs_deployed=gate(held[c], fixed[base], aps[c]['AP500'], aps[base]['AP500']),
                     held_vs_B0_new=gate(held[c], held[base], aps[c]['AP500'], aps[base]['AP500'], True))
            if c == 'C_P1':
                g['full_vs_B0_P1_refit'] = gate(full[c], full['B0_P1'], aps[c]['AP500'], aps['B0_P1']['AP500'], True)
                g['held_vs_B0_P1_refit'] = gate(held[c], held['B0_P1'], aps[c]['AP500'], aps['B0_P1']['AP500'], True)
            g['unsupported_protected'] = unsupported[c]+unsupported[base]
            g['passes'] = all(v['passes'] for k, v in g.items() if isinstance(v, dict) and 'passes' in v) and not g['unsupported_protected']
            gates[c] = g
        pilot_g = read_json(PILOT_R/'gates.json')['candidate']
        c_p0_reproduces = all(gates['C_P0'][k]['failed'] == pilot_g[k]['failed'] for k in ['full_vs_deployed', 'full_vs_B0_new', 'held_vs_deployed', 'held_vs_B0_new'])
        write_json(RP/'gates.json', dict(at=now(), comparator_mapping={'deployed': 'B0_P0 at historical thresholds', 'B0_new': 'B0_P0 refit same scope', 'B0_P1_refit': 'only for C_P1 (weights effect at same profile)'},
                                         gate_function='skin_multicondition_v4.gates.gate unchanged', cells=gates, C_P0_reproduces_pilot_gates=c_p0_reproduces))
        write_json(RP/'threshold_search/summary.json', dict(at=now(), problems=36, full_thresholds={c: fits[c]['thresholds'] for c in recs}, held_thresholds={c: {str(k): v for k, v in held_maps[c].items()} for c in recs},
                                                            evaluations={c: fits[c]['evaluations'] for c in recs}, unsupported=unsupported, P0_equivalence_with_pilot=equivalence,
                                                            reuse_note='B0_P0/C_P0 recomputed with identical code/budget/reference; equality with pilot results is the provenance proof',
                                                            AP={c: dict(AP50=aps[c]['AP50'], AP500=aps[c]['AP500']) for c in recs}, global_optimum_claimed=False))
        assert all(e['all_equal'] for e in equivalence.values()), equivalence
        assert c_p0_reproduces
    task('PIA-06', 'DONE', '36 problems same method; P0 18 equal pilot; comparison/per_class/gates')
    for c, g in gates.items():
        print(c, g['passes'], {k: v['failed'] for k, v in g.items() if isinstance(v, dict) and 'failed' in v}, flush=True)


if __name__ == '__main__':
    main()
