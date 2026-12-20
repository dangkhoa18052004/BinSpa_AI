"""E3: pre-train coverage/exposure statistics for design arms A (B0 RR pool) and B (B0 RR pool + 464 FT2 shift windows).
Sampler = B0 RR ParentSampler (train_recovery.py): per epoch 190 full + 190 tile draws; parent uniform over parents with >=1 tile, tile uniform
within parent. Expected values are analytic. No image is written, no pool is built.
python -m scripts.c2_post_lineage_development_v1.pool_stats"""
from collections import Counter, defaultdict
import numpy as np
from .common import *

BUDGETS = {'7_epochs_B0_selected_length': 7, '30_epochs_B0_nominal_schedule': 30}
TILE_DRAWS_PER_EPOCH = 190


def load_pools():
    rr = read_jsonl(RR_POOL)
    f2 = read_jsonl(FT2_POOL)
    rr_tiles = [r for r in rr if r['kind'] == 'tile']
    shifts = [r for r in f2 if r['id'].startswith('shift_')]
    f2_tiles = {(r['parent_image_id'], tuple(r['window'])) for r in f2 if r['id'].startswith('tile_')}
    rr_windows = {(r['parent_image_id'], tuple(r['window'])) for r in rr_tiles}
    check = dict(rr_tiles=len(rr_tiles), rr_full=sum(r['kind'] == 'full' for r in rr), ft2_P0_tiles=len(f2_tiles), shift_windows=len(shifts),
                 rr_tiles_subset_of_ft2_P0=rr_windows <= f2_tiles, ft2_P0_minus_rr=len(f2_tiles-rr_windows),
                 ft2_P0_minus_rr_empty=sum(1 for r in f2 if r['id'].startswith('tile_') and (r['parent_image_id'], tuple(r['window'])) not in rr_windows
                                           and not r['annotations']),
                 shift_window_duplicates_rr=len({(r['parent_image_id'], tuple(r['window'])) for r in shifts} & rr_windows))
    return dict(A=rr_tiles, B=rr_tiles+shifts), check


def stats(tiles, train, budget):
    by_parent = defaultdict(list)
    for t in tiles:
        by_parent[t['parent_image_id']].append(t)
    P = len(by_parent)
    draw = {t['id']: TILE_DRAWS_PER_EPOCH/P/len(by_parent[t['parent_image_id']]) for t in tiles}   # expected draws per epoch
    intact, partial, expo = defaultdict(int), defaultdict(int), defaultdict(float)
    expo_parent = defaultdict(lambda: defaultdict(float))
    for t in tiles:
        for a in t['annotations']:
            aid, rf = a['annotation_id'], a['retained_fraction']
            if rf >= 1-1e-9:
                intact[aid] += 1
            elif rf >= .5:
                partial[aid] += 1
            expo[aid] += draw[t['id']]*budget
            expo_parent[train[aid]['cls']][t['parent_image_id']] += draw[t['id']]*budget
    out = {}
    for k, name in enumerate(LABELS):
        ids = [a for a in train if train[a]['cls'] == k]
        e = np.array([expo.get(a, 0.) for a in ids])
        par = sorted(expo_parent[k].values(), reverse=True)
        out[name] = dict(GT=len(ids), images=len({train[a]['img'] for a in ids}),
                         intact_tile_coverage=sum(intact.get(a, 0) > 0 for a in ids),
                         partial_only_coverage=sum(intact.get(a, 0) == 0 and partial.get(a, 0) > 0 for a in ids),
                         full_only=sum(intact.get(a, 0) == 0 and partial.get(a, 0) == 0 for a in ids),
                         context_exposure_total=float(e.sum()), full_exposure_total=float(len(ids)*budget),
                         exposure_per_GT_median=float(np.median(e)), exposure_per_GT_p10=float(np.percentile(e, 10)),
                         exposure_per_GT_p90=float(np.percentile(e, 90)), share_GT_zero_context=float((e == 0).mean()),
                         share_GT_context_exposure_below_1=float((e < 1).mean()),
                         top10_parent_share_of_context_exposure=float(sum(par[:10])/sum(par)) if par else None)
    d = np.array(list(draw.values()))*budget
    general = dict(tile_parents=P, parents_without_tile=190-P, tiles=len(tiles), tiles_per_parent_median=float(np.median([len(v) for v in by_parent.values()])),
                   tiles_per_parent_max=max(len(v) for v in by_parent.values()), full_inputs=190*budget, context_inputs=TILE_DRAWS_PER_EPOCH*budget,
                   full_to_context=1.0, expected_draws_per_tile_over_budget=dict(min=float(d.min()), median=float(np.median(d)), max=float(d.max())),
                   share_tiles_expected_below_1_draw=float((d < 1).mean()),
                   fallback='none: parents without tiles get no context draw in this sampler (their GT are seen only in full)')
    return dict(general=general, classes=out)


def main():
    assert_locked()
    with cpu_session('E3_pool_stats'):
        coco = read_json(TRAIN)
        train = {a['id']: dict(cls=a['category_id']-1, img=a['image_id']) for a in coco['annotations']}
        pools, check = load_pools()
        res = dict(at=now(), pool_check=check, arms={})
        rows = []
        for arm, tiles in pools.items():
            res['arms'][arm] = {}
            for bname, b in BUDGETS.items():
                s = stats(tiles, train, b)
                res['arms'][arm][bname] = s
                for name, c in s['classes'].items():
                    rows.append(dict(arm=arm, budget=bname, label=name, **c))
        res['claim_limit'] = 'B changes coverage AND exposure distribution (same 190 tile draws/epoch, more tiles per parent); no isolated coverage effect can be claimed.'
        write_json(RF/'pool_design_stats.json', res)
        write_csv(RF/'pool_design_stats_by_class.csv', rows)
        print('E3 done', check)


if __name__ == '__main__':
    main()
