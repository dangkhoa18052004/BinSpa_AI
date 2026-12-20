"""Coverage/exposure accounting by annotation ID for a (pool, order) pair. Context = tile views in slots 1-3 only;
FULL_FALLBACK inputs in context slots are counted separately and never as tile coverage."""
from collections import Counter, defaultdict
import numpy as np
from .common import *
from scripts.skin_multicondition_v1.error_analysis import size_bin

SIZES = ['lt8px', '8_16px', '16_32px', 'ge32px']


def train_index():
    tr = read_json(DATA/'coco/train.json')
    ims = {i['id']: i for i in tr['images']}
    anns = {a['id']: a for a in tr['annotations']}
    groups = {r['parent_image_id']: r['group_id'] for r in read_jsonl(OLD_POOL) if r['kind'] == 'full'}
    return tr, ims, anns, groups


def per_annotation(pool, order, ims, anns, groups):
    rows = {r['id']: r for r in pool}
    in_tile = defaultdict(list)          # ann -> [(tile id, retained)]
    for r in pool:
        if r['kind'] == 'tile':
            for a in r['annotations']:
                in_tile[a['annotation_id']].append((r['id'], a['retained_fraction']))
    ctx_exp, ctx_intact, full_exp, fb_exp = Counter(), Counter(), Counter(), Counter()
    tiles_used = defaultdict(set)
    for o in order:
        r = rows[o['view_id']]
        for a in r['annotations']:
            i = a['annotation_id']
            if o['slot'] == 0:
                full_exp[i] += 1
            elif r['kind'] == 'tile':
                ctx_exp[i] += 1
                tiles_used[i].add(r['id'])
                if a['retained_fraction'] >= 1-1e-9:
                    ctx_intact[i] += 1
            else:
                fb_exp[i] += 1
    out = {}
    for i, a in anns.items():
        im = ims[a['image_id']]
        x, y, w, h = a['bbox']
        side = max(w, h)
        out[i] = dict(annotation_id=i, label=LABELS[a['category_id']-1], class_id=a['category_id']-1, parent_id=a['image_id'], group_id=groups[a['image_id']],
                      size_bin_full1280=size_bin([x, y, x+w, y+h], im), long_side_src_px=side, long_side_full_view_px=side*S/max(im['width'], im['height']),
                      long_side_tile_view_px=side*S/TILE, pool_tiles=len(in_tile[i]), pool_tiles_intact=sum(f >= 1-1e-9 for _, f in in_tile[i]),
                      in_context_pool=bool(in_tile[i]), context_exposures=ctx_exp[i], context_intact_exposures=ctx_intact[i], distinct_tiles_used=len(tiles_used[i]),
                      full_exposures=full_exp[i], fallback_context_exposures=fb_exp[i], seen_in_context=ctx_exp[i] > 0,
                      status='context' if ctx_exp[i] > 0 else 'full_only')
    return out


def summarize(per, pool, order):
    tiles = [r for r in pool if r['kind'] == 'tile']
    use = Counter(o['view_id'] for o in order if o['slot'] > 0 and o['view_kind'] == 'tile')
    tpp = Counter(r['parent_image_id'] for r in tiles)
    parents = sorted({r['parent_image_id'] for r in pool})
    rows = []
    for k, lab in enumerate(LABELS+['tiny_all']):
        sel = [v for v in per.values() if (v['size_bin_full1280'] == 'lt8px' if lab == 'tiny_all' else v['label'] == lab)]
        ctx = [v for v in sel if v['seen_in_context']]
        e = np.array([v['context_exposures'] for v in sel])
        par = Counter()
        for v in sel:
            par[v['parent_id']] += v['context_exposures']
        tot = sum(par.values())
        rows.append(dict(label=lab, GT=len(sel), context_unique=len(ctx), context_fraction=len(ctx)/len(sel) if sel else None,
                         context_intact_unique=sum(v['context_intact_exposures'] > 0 for v in sel), full_only=len(sel)-len(ctx),
                         parents_with_class=len({v['parent_id'] for v in sel}), parents_contributing_context=len({v['parent_id'] for v in ctx}),
                         groups_contributing_context=len({v['group_id'] for v in ctx}), context_exposures=int(e.sum()),
                         exposures_per_seen_GT_median=float(np.median([v['context_exposures'] for v in ctx])) if ctx else None,
                         exposures_per_seen_GT_p10=float(np.quantile([v['context_exposures'] for v in ctx], .1)) if ctx else None,
                         exposures_per_seen_GT_p90=float(np.quantile([v['context_exposures'] for v in ctx], .9)) if ctx else None,
                         exposures_per_seen_GT_max=int(max([v['context_exposures'] for v in ctx])) if ctx else None,
                         top5_parent_share=sum(sorted(par.values(), reverse=True)[:5])/tot if tot else None,
                         top10_parent_share=sum(sorted(par.values(), reverse=True)[:10])/tot if tot else None,
                         seen_GT_tile_view_long_side_median_px=float(np.median([v['long_side_tile_view_px'] for v in ctx])) if ctx else None,
                         full_only_full_view_long_side_median_px=float(np.median([v['long_side_full_view_px'] for v in sel if not v['seen_in_context']])) if len(sel) > len(ctx) else None,
                         full_exposures=int(sum(v['full_exposures'] for v in sel)), fallback_context_exposures=int(sum(v['fallback_context_exposures'] for v in sel))))
    clipped = sum(1 for r in tiles for a in r['annotations'] if a['retained_fraction'] < 1-1e-9)
    struct = dict(parents=len(parents), tiles=len(tiles), tiles_per_parent=dict(min=min(tpp.get(p, 0) for p in parents), median=float(np.median([tpp.get(p, 0) for p in parents])), max=max(tpp.get(p, 0) for p in parents)),
                  parents_full_fallback=[p for p in parents if tpp.get(p, 0) == 0], parents_lt3_tiles=sum(1 for p in parents if 0 < tpp.get(p, 0) < 3),
                  empty_unverified_negative_tiles=sum(bool(r.get('empty_unverified_negative')) for r in tiles), clipped_GT_instances_in_tiles=clipped,
                  clipped_GT_unique=len({a['annotation_id'] for r in tiles for a in r['annotations'] if a['retained_fraction'] < 1-1e-9}),
                  tile_use=dict(min=min(use.values()), median=float(np.median(list(use.values()))), max=max(use.values()), unused_tiles=sum(1 for r in tiles if use[r['id']] == 0)),
                  fallback_context_inputs=sum(1 for o in order if o['slot'] > 0 and o['view_kind'] == 'full'),
                  inputs=len(order), context_inputs=sum(o['slot'] > 0 for o in order), tile_context_inputs=sum(o['slot'] > 0 and o['view_kind'] == 'tile' for o in order))
    return rows, struct
