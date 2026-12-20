"""NB1-09: same V3.1/V4 threshold search (full40 + 8 held folds) for NB1, B0 results reused with proven provenance; gates, per-class, transitions, bootstrap."""
from collections import Counter
import numpy as np
from .common import *
import scripts.full_train_lr_pilot_v1.search as pilot_search
from scripts.skin_multicondition_v4.cache import Cache, metric_counts
from scripts.skin_multicondition_v4.gates import gate
from scripts.skin_multicondition_v1.evaluation.evaluator import coco_metrics, validate_predictions
from scripts.skin_multicondition_v1.error_analysis import size_bin

pilot_search.CONFIG = CN  # results record NB1's locked protocol hash; algorithm/budget untouched

B0_REC = PILOT_R/'validation/B0/predictions.jsonl'
NB1_REC = RN/'validation/NB1/predictions.jsonl'


def main():
    protected_check()
    task('NB1-09', 'IN_PROGRESS', 'threshold search + gates')
    with session('cpu', 'NB1-09_evaluate') as deadline:
        coco = read_json(DATA/'coco/val.json')
        folds = read_json(FOLDS)['folds']
        ev = read_json(RN/'evaluation_lock.json')
        assert sha(B0_REC) == ev['B0_predictions']['sha256'] and sha(FOLDS) == ev['folds']['sha256']
        recs = dict(B0=read_jsonl(B0_REC), NB1=read_jsonl(NB1_REC))
        caches = {k: Cache(coco, v) for k, v in recs.items()}
        aps = {k: coco_metrics(coco, validate_predictions(coco, v, 500), 500) for k, v in recs.items()}
        # B0 refit/held: reuse post-pilot results (identical records, search code, folds, reference; proven equal to pilot)
        b0 = {'full': read_json(PP/'threshold_search/B0_P0_full/result.json')}
        for f in folds:
            b0[f['name']] = read_json(PP/f"threshold_search/B0_P0_{f['name']}/result.json")
        assert all(sha(PP/f"threshold_search/B0_P0_{n}/result.json") == ev['B0_threshold_hashes'][f'B0_P0_{n}'] for n in b0)
        nb = {}
        path = RN/'threshold_search/NB1_full'
        nb['full'] = read_json(path/'result.json') if (path/'result.json').exists() else pilot_search.search(coco, recs['NB1'], caches['B0'], path)
        for f in folds:
            assert time.monotonic() < deadline-60
            path = RN/f"threshold_search/NB1_{f['name']}"
            nb[f['name']] = read_json(path/'result.json') if (path/'result.json').exists() else pilot_search.search(coco, recs['NB1'], caches['B0'], path, f['fit_ids'], f['held_ids'])
        for n, r in nb.items():
            assert r['protocol_sha256'] == sha(CN/'protocol.json') and r['evaluations'] <= 21000
        held_maps = {k: {} for k in ['B0', 'NB1']}
        unsupported = {k: [] for k in ['B0', 'NB1']}
        for k, res in [('B0', b0), ('NB1', nb)]:
            for f in folds:
                r = res[f['name']]
                assert not set(r['fit_ids']) & set(f['held_ids'])
                held_maps[k].update({iid: r['thresholds'] for iid in f['held_ids']})
                unsupported[k] += [dict(fold=f['name'], class_id=c) for c in r['unsupported_classes'] if c in PROTECTED]
        fixed = {k: caches[k].metrics(THRESHOLDS) for k in caches}
        full = {'B0': b0['full']['fit_metrics'], 'NB1': nb['full']['fit_metrics']}
        held = {k: caches[k].metrics(held_maps[k]) for k in caches}
        assert full['B0']['TP'] == 1796 and held['B0']['TP'] == 1780
        rows, per_class = [], []
        for k, label in [('B0', 'B0'), ('NB1', 'NB1_EMA60')]:
            for scope, m, how in [('full40_fixed', fixed[k], 'historical B0 thresholds (descriptive)'), ('full40_refit', full[k], 'fit-only refit on 40 (selection optimism)'), ('merged_held40', held[k], '8 group folds fit35/held5')]:
                rows.append(dict(model=label, scope=scope, threshold_method=how, **{x: m[x] for x in ['TP', 'FP', 'FN', 'GT', 'recall', 'small_recall', 'precision', 'FP_per_image', 'macro_recall', 'macro_acne_recall', 'macro_F1']},
                                 AP50=aps[k]['AP50'], AP500=aps[k]['AP50_95']))
                per_class += [dict(model=label, scope=scope, **c, AP50_95=(aps[k].get('per_class') or {}).get(c['label'], {}).get('AP50_95') if isinstance(aps[k].get('per_class'), dict) else None) for c in m['per_class']]
        write_csv(RN/'comparison.csv', rows, list(rows[0]))
        write_csv(RN/'per_class.csv', per_class, list(per_class[0]))
        g = dict(full_vs_deployed=gate(full['NB1'], fixed['B0'], aps['NB1']['AP50_95'], aps['B0']['AP50_95']),
                 full_vs_B0_refit=gate(full['NB1'], full['B0'], aps['NB1']['AP50_95'], aps['B0']['AP50_95'], True),
                 held_vs_deployed=gate(held['NB1'], fixed['B0'], aps['NB1']['AP50_95'], aps['B0']['AP50_95']),
                 held_vs_B0_refit=gate(held['NB1'], held['B0'], aps['NB1']['AP50_95'], aps['B0']['AP50_95'], True),
                 unsupported_protected=unsupported['NB1']+unsupported['B0'])
        g['passes'] = all(g[x]['passes'] for x in ['full_vs_deployed', 'full_vs_B0_refit', 'held_vs_deployed', 'held_vs_B0_refit']) and not g['unsupported_protected']
        write_json(RN/'gates.json', dict(at=now(), gate_function='skin_multicondition_v4.gates.gate (unchanged)', gate_sha256=sha(ROOT/'scripts/skin_multicondition_v4/gates.py'),
                                         comparators={'deployed': 'B0 P0 at historical thresholds', 'B0_refit': 'B0 P0 refit same scope'}, NB1=g))
        write_json(RN/'threshold_search/summary.json', dict(at=now(), NB1_full=nb['full']['thresholds'], NB1_held={str(k): v for k, v in held_maps['NB1'].items()},
                                                             B0_full=b0['full']['thresholds'], B0_source=str(PP/'threshold_search'), B0_reuse_proof='same B0 predictions sha, search code, folds, reference; post-pilot showed equality with pilot',
                                                             evaluations=dict(NB1={n: r['evaluations'] for n, r in nb.items()}), unsupported=unsupported, AP={k: dict(AP50=aps[k]['AP50'], AP50_95=aps[k]['AP50_95']) for k in aps}))
        # GT transitions (all GT), full and held
        images = {im['id']: im for im in coco['images']}
        gmap = {int(k): v for k, v in read_json(FOLDS)['group_mapping'].items()}
        tr = []
        for scope, th in [('merged_held40', held_maps), ('full40_refit', {'B0': b0['full']['thresholds'], 'NB1': nb['full']['thresholds']})]:
            hit = {k: caches[k].matched_ids(th[k]) for k in caches}
            for a in coco['annotations']:
                x, y, w, h = a['bbox']
                b, n = a['id'] in hit['B0'], a['id'] in hit['NB1']
                tr.append(dict(scope=scope, annotation_id=a['id'], image_id=a['image_id'], group_id=gmap[a['image_id']], label=LABELS[a['category_id']-1],
                               size=size_bin([x, y, x+w, y+h], images[a['image_id']]), B0_TP=b, NB1_TP=n, transition={(True, True): 'both', (True, False): 'loss', (False, True): 'gain', (False, False): 'neither'}[(b, n)]))
        write_csv(RN/'GT_transitions.csv', tr, list(tr[0]))
        trans = {}
        for scope in ['merged_held40', 'full40_refit']:
            for lab in LABELS+['tiny_all']:
                c = Counter(r['transition'] for r in tr if r['scope'] == scope and (r['size'] == 'lt8px' if lab == 'tiny_all' else r['label'] == lab))
                trans[f'{scope}|{lab}'] = dict(c)
        # per image / group deltas (held)
        per_img = []
        for im in coco['images']:
            mb = caches['B0'].metrics(held_maps['B0'], [im['id']])
            mn = caches['NB1'].metrics(held_maps['NB1'], [im['id']])
            per_img.append(dict(image_id=im['id'], group_id=gmap[im['id']], GT=mb['GT'], B0_TP=mb['TP'], NB1_TP=mn['TP'], B0_FP=mb['FP'], NB1_FP=mn['FP'], dTP=mn['TP']-mb['TP'], dFP=mn['FP']-mb['FP']))
        write_csv(RN/'per_image_held.csv', per_img, list(per_img[0]))
        # paired group bootstrap
        gt = np.stack([caches['B0'].denominators(f['held_ids'])[0] for f in folds])
        sz = np.stack([caches['B0'].denominators(f['held_ids'])[1] for f in folds])
        ns = np.array([len(f['held_ids']) for f in folds])
        labels = ['recall', 'small_recall', 'precision', 'FP_per_image', 'nodule_recall', 'atrophic_scar_recall', 'hypertrophic_scar_recall', 'macro_F1']
        boot = {}
        for scope, th in [('merged_held40', held_maps), ('full40_refit', {'B0': b0['full']['thresholds'], 'NB1': nb['full']['thresholds']})]:
            cnt = {k: np.stack([caches[k].counts(th[k], f['held_ids']) for f in folds]) for k in caches}
            rng = np.random.default_rng(SEED)
            S = {k: [] for k in caches}
            for _ in range(2000):
                ix = rng.integers(0, 8, 8)
                for k in caches:
                    m = metric_counts(cnt[k][ix].sum(0), gt[ix].sum(0), sz[ix].sum(0), int(ns[ix].sum()))
                    S[k].append([m['recall'], m['small_recall'], m['precision'], m['FP_per_image'], *[m['per_class'][c]['recall'] for c in PROTECTED], m['macro_F1']])
            d = np.array(S['NB1'], float)-np.array(S['B0'], float)
            boot[scope] = {lab: dict(CI95=np.quantile(d[np.isfinite(d[:, j]), j], [.025, .975]).tolist(), mean=float(np.nanmean(d[:, j])), valid_repeats=int(np.isfinite(d[:, j]).sum())) for j, lab in enumerate(labels)}
        write_json(RN/'paired_group_bootstrap.json', dict(at=now(), repeats=2000, seed=SEED, comparison='NB1_EMA60 - B0', unit='8 inferred source groups (development val reused; not patients)', results=boot))
        write_json(RN/'transitions_summary.json', dict(at=now(), transitions=trans))
    task('NB1-09', 'DONE', f"gates NB1 passes={g['passes']}; comparison/per_class/GT_transitions/bootstrap")
    print('GATES', g['passes'], {k: g[k]['failed'] for k in ['full_vs_deployed', 'full_vs_B0_refit', 'held_vs_deployed', 'held_vs_B0_refit']}, flush=True)
    for r in rows:
        print(r['model'], r['scope'], r['TP'], r['FP'], round(r['recall'], 4), round(r['small_recall'], 4), round(r['precision'], 4), round(r['FP_per_image'], 2), round(r['AP500'], 4), flush=True)


if __name__ == '__main__':
    main()
