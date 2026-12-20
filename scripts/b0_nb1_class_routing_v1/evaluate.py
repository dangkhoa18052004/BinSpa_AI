"""R-04: same V3.1/V4 threshold search (full40 + 8 held folds) for the routed system; B0 reference reused with proof; gates, per-class, transitions, bootstrap."""
from collections import Counter
import numpy as np
from .common import *
import scripts.full_train_lr_pilot_v1.search as pilot_search
from scripts.skin_multicondition_v4.cache import Cache, metric_counts
from scripts.skin_multicondition_v4.gates import gate
from scripts.skin_multicondition_v1.evaluation.evaluator import coco_metrics, validate_predictions
from scripts.skin_multicondition_v1.error_analysis import size_bin

pilot_search.CONFIG = CR  # results record this round's protocol hash; search algorithm/budget unchanged

B0_REC = PILOT_R/'validation/B0/predictions.jsonl'
SYS_REC = RR/'predictions/predictions.jsonl'


def strip(recs):
    return [dict(r, predictions=[{k: v for k, v in p.items() if k != 'source'} for p in r['predictions']]) for r in recs]


def main():
    protected_check()
    task('R-04', 'IN_PROGRESS', 'search + gates')
    with session('cpu', 'R-04_evaluate') as deadline:
        coco = read_json(DATA/'coco/val.json')
        folds = read_json(FOLDS)['folds']
        ev = read_json(NB1R/'evaluation_lock.json')
        assert sha(B0_REC) == ev['B0_predictions']['sha256'] and sha(FOLDS) == ev['folds']['sha256']
        recs = dict(B0=read_jsonl(B0_REC), SYS=strip(read_jsonl(SYS_REC)))
        caches = {k: Cache(coco, v) for k, v in recs.items()}
        aps = {k: coco_metrics(coco, validate_predictions(coco, v, 500), 500) for k, v in recs.items()}
        b0 = {'full': read_json(PP/'threshold_search/B0_P0_full/result.json')}
        for f in folds:
            b0[f['name']] = read_json(PP/f"threshold_search/B0_P0_{f['name']}/result.json")
        assert all(sha(PP/f"threshold_search/B0_P0_{n}/result.json") == ev['B0_threshold_hashes'][f'B0_P0_{n}'] for n in b0)
        b0_repro = dict(full_TP=b0['full']['fit_metrics']['TP'], full_FP=b0['full']['fit_metrics']['FP'], fixed=caches['B0'].metrics(THRESHOLDS)['TP'], AP50_95=aps['B0']['AP50_95'])
        assert b0_repro['full_TP'] == 1796 and b0_repro['fixed'] == 1796 and abs(aps['B0']['AP50_95']-0.11379541560661177) <= 1e-6
        sy = {}
        path = RR/'threshold_search/SYS_full'
        sy['full'] = read_json(path/'result.json') if (path/'result.json').exists() else pilot_search.search(coco, recs['SYS'], caches['B0'], path)
        for f in folds:
            assert time.monotonic() < deadline-60
            path = RR/f"threshold_search/SYS_{f['name']}"
            sy[f['name']] = read_json(path/'result.json') if (path/'result.json').exists() else pilot_search.search(coco, recs['SYS'], caches['B0'], path, f['fit_ids'], f['held_ids'])
        assert all(r['protocol_sha256'] == sha(CR/'protocol.json') and r['evaluations'] <= 21000 for r in sy.values())
        held_maps = {k: {} for k in recs}
        unsupported = {k: [] for k in recs}
        for k, res in [('B0', b0), ('SYS', sy)]:
            for f in folds:
                r = res[f['name']]
                assert not set(r['fit_ids']) & set(f['held_ids'])
                held_maps[k].update({iid: r['thresholds'] for iid in f['held_ids']})
                unsupported[k] += [dict(fold=f['name'], class_id=c) for c in r['unsupported_classes'] if c in PROTECTED]
        full_th = {'B0': b0['full']['thresholds'], 'SYS': sy['full']['thresholds']}
        fixed = {k: caches[k].metrics(THRESHOLDS) for k in recs}
        full = {k: caches[k].metrics(full_th[k]) for k in recs}
        held = {k: caches[k].metrics(held_maps[k]) for k in recs}
        assert full['B0']['TP'] == 1796 and held['B0']['TP'] == 1780
        rows, per_class = [], []
        for k, label in [('B0', 'B0'), ('SYS', 'B0+NB1_routed')]:
            for scope, m, how in [('full40_fixed', fixed[k], 'historical B0 thresholds (descriptive)'), ('full40_refit', full[k], 'fit-only refit on 40 (selection optimism)'), ('merged_held40', held[k], '8 group folds fit35/held5')]:
                rows.append(dict(model=label, scope=scope, threshold_method=how, **{x: m[x] for x in ['TP', 'FP', 'FN', 'GT', 'recall', 'small_recall', 'precision', 'FP_per_image', 'macro_recall', 'macro_acne_recall', 'macro_F1']},
                                 AP50=aps[k]['AP50'], AP500=aps[k]['AP50_95']))
                per_class += [dict(model=label, scope=scope, **c, AP50=aps[k]['per_class'][c['label']]['AP50'], AP50_95=aps[k]['per_class'][c['label']]['AP50_95']) for c in m['per_class']]
        write_csv(RR/'comparison.csv', rows, list(rows[0]))
        write_csv(RR/'per_class.csv', per_class, list(per_class[0]))
        g = dict(full_vs_deployed=gate(full['SYS'], fixed['B0'], aps['SYS']['AP50_95'], aps['B0']['AP50_95']),
                 full_vs_B0_refit=gate(full['SYS'], full['B0'], aps['SYS']['AP50_95'], aps['B0']['AP50_95'], True),
                 held_vs_deployed=gate(held['SYS'], fixed['B0'], aps['SYS']['AP50_95'], aps['B0']['AP50_95']),
                 held_vs_B0_refit=gate(held['SYS'], held['B0'], aps['SYS']['AP50_95'], aps['B0']['AP50_95'], True),
                 unsupported_protected=unsupported['SYS']+unsupported['B0'])
        g['passes'] = all(g[x]['passes'] for x in ['full_vs_deployed', 'full_vs_B0_refit', 'held_vs_deployed', 'held_vs_B0_refit']) and not g['unsupported_protected']
        write_json(RR/'gates.json', dict(at=now(), gate_function='skin_multicondition_v4.gates.gate (unchanged)', gate_sha256=sha(ROOT/'scripts/skin_multicondition_v4/gates.py'),
                                         comparators={'deployed': 'B0 P0 historical thresholds', 'B0_refit': 'B0 P0 refit same scope'}, SYSTEM=g))
        write_json(RR/'B0_reproduction.json', dict(at=now(), status='PASS', **b0_repro, cache_sha256=sha(B0_REC), raw_reuse=read_json(RR/'cache_audit.json')['B0_raw_reuse']['reproduces_cache_exactly'],
                                                   threshold_source=str(PP/'threshold_search'), threshold_hashes_match_NB1_evaluation_lock=True))
        write_json(RR/'threshold_search/summary.json', dict(at=now(), SYS_full=full_th['SYS'], SYS_held={str(k): v for k, v in held_maps['SYS'].items()}, B0_full=full_th['B0'],
                                                             B0_held={str(k): v for k, v in held_maps['B0'].items()}, evaluations={n: r['evaluations'] for n, r in sy.items()}, unsupported=unsupported,
                                                             AP={k: dict(AP50=aps[k]['AP50'], AP50_95=aps[k]['AP50_95']) for k in aps}))
        images = {im['id']: im for im in coco['images']}
        gmap = {int(k): v for k, v in read_json(FOLDS)['group_mapping'].items()}
        tr = []
        for scope, th in [('merged_held40', held_maps), ('full40_refit', full_th)]:
            hit = {k: caches[k].matched_ids(th[k]) for k in caches}
            for a in coco['annotations']:
                x, y, w, h = a['bbox']
                b, s = a['id'] in hit['B0'], a['id'] in hit['SYS']
                tr.append(dict(scope=scope, annotation_id=a['id'], image_id=a['image_id'], group_id=gmap[a['image_id']], label=LABELS[a['category_id']-1], routed_to=ROUTE[a['category_id']-1],
                               size=size_bin([x, y, x+w, y+h], images[a['image_id']]), B0_TP=b, SYS_TP=s,
                               transition={(True, True): 'both', (True, False): 'B0_TP_system_lost', (False, True): 'B0_missed_system_gained', (False, False): 'neither'}[(b, s)]))
        write_csv(RR/'GT_transitions.csv', tr, list(tr[0]))
        trans = {f'{scope}|{lab}': dict(Counter(r['transition'] for r in tr if r['scope'] == scope and (r['size'] == 'lt8px' if lab == 'tiny_all' else r['label'] == lab)))
                 for scope in ['merged_held40', 'full40_refit'] for lab in LABELS+['tiny_all']}
        write_json(RR/'transitions_summary.json', dict(at=now(), transitions=trans))
        gt = np.stack([caches['B0'].denominators(f['held_ids'])[0] for f in folds])
        sz = np.stack([caches['B0'].denominators(f['held_ids'])[1] for f in folds])
        ns = np.array([len(f['held_ids']) for f in folds])
        labels = ['recall', 'small_recall', 'precision', 'FP_per_image', 'nodule_recall', 'atrophic_scar_recall', 'hypertrophic_scar_recall', 'melasma_recall', 'macro_F1']
        boot, groups = {}, {}
        for scope, th in [('merged_held40', held_maps), ('full40_refit', full_th)]:
            cnt = {k: np.stack([caches[k].counts(th[k], f['held_ids']) for f in folds]) for k in caches}
            groups[scope] = []
            for j, f in enumerate(folds):
                mb = metric_counts(cnt['B0'][j], gt[j], sz[j], int(ns[j]))
                ms = metric_counts(cnt['SYS'][j], gt[j], sz[j], int(ns[j]))
                groups[scope].append(dict(fold=f['name'], images=int(ns[j]), GT=int(gt[j].sum()), dTP=ms['TP']-mb['TP'], dFP=ms['FP']-mb['FP'], d_recall=ms['recall']-mb['recall'], d_precision=ms['precision']-mb['precision']))
            rng = np.random.default_rng(2026)
            S = {k: [] for k in caches}
            for _ in range(2000):
                ix = rng.integers(0, 8, 8)
                for k in caches:
                    m = metric_counts(cnt[k][ix].sum(0), gt[ix].sum(0), sz[ix].sum(0), int(ns[ix].sum()))
                    S[k].append([m['recall'], m['small_recall'], m['precision'], m['FP_per_image'], *[m['per_class'][c]['recall'] for c in [4, 6, 7, 5]], m['macro_F1']])
            d = np.array(S['SYS'], float)-np.array(S['B0'], float)
            boot[scope] = {lab: dict(CI95=np.quantile(d[np.isfinite(d[:, j]), j], [.025, .975]).tolist(), mean=float(np.nanmean(d[:, j])), valid_repeats=int(np.isfinite(d[:, j]).sum())) for j, lab in enumerate(labels)}
        write_json(RR/'paired_group_bootstrap.json', dict(at=now(), repeats=2000, seed=2026, comparison='routed system - B0', unit='8 inferred source groups (development val reused; not patients)', results=boot, per_group=groups))
    task('R-04', 'DONE', f"gates pass={g['passes']}")
    print('GATES', g['passes'], {k: g[k]['failed'] for k in ['full_vs_deployed', 'full_vs_B0_refit', 'held_vs_deployed', 'held_vs_B0_refit']}, flush=True)
    for r in rows:
        print(r['model'], r['scope'], r['TP'], r['FP'], round(r['recall'], 4), round(r['small_recall'], 4), round(r['precision'], 4), round(r['FP_per_image'], 2), round(r['macro_F1'], 4), round(r['AP500'], 4), flush=True)


if __name__ == '__main__':
    main()
