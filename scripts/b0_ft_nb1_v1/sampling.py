"""FT-02: reuse NB1 pool/order (hash-identical), data parity on 32 rule-selected inputs (FT1 config vs NB1 config and vs NB1's actual
training trace), train-only coverage/exposure audit. Equivalence check only; sampling is not modified."""
from collections import Counter, defaultdict
import numpy as np
from .common import *
from scripts.nb1_parent_context_v1.data import Inputs


def select(order, pool):
    """Fixed rule (written before any FT1 metric): first window, last window, first occurrence of each input type, then evenly spaced fill to 32."""
    rows = {r['id']: r for r in pool}
    idx = list(range(8))+list(range(len(order)-8, len(order)))
    kinds = {
        'full_slot': lambda o: o['slot'] == 0, 'tile_context': lambda o: o['view_kind'] == 'tile',
        'FULL_FALLBACK_NO_SAFE_TILE': lambda o: o['tag'] == 'FULL_FALLBACK_NO_SAFE_TILE',
        'empty_unverified_negative': lambda o: rows[o['view_id']].get('empty_unverified_negative'),
        'tile_clipped_GT': lambda o: o['view_kind'] == 'tile' and any(a['retained_fraction'] < 1 for a in rows[o['view_id']]['annotations']),
        'tile_nodule': lambda o: o['view_kind'] == 'tile' and any(a['class_id'] == 4 for a in rows[o['view_id']]['annotations']),
        'tile_hypertrophic': lambda o: o['view_kind'] == 'tile' and any(a['class_id'] == 7 for a in rows[o['view_id']]['annotations']),
        'repeated_tile_parent_lt3': lambda o: o['view_kind'] == 'tile' and sum(r['parent_image_id'] == o['parent_id'] and r['kind'] == 'tile' for r in pool) < 3,
    }
    reason = {i: 'first_window' if i < 8 else 'last_window' for i in idx}
    for name, f in kinds.items():
        j = next((i for i, o in enumerate(order) if i not in reason and f(o)), None)
        if j is not None:
            idx.append(j)
            reason[j] = 'first_'+name
    step = len(order)//(32-len(idx)+1)
    k = step
    while len(idx) < 32:
        if k not in reason:
            idx.append(k)
            reason[k] = 'evenly_spaced'
        k += step
    return sorted(idx), reason


def main():
    protected_check()
    task('FT-02', 'IN_PROGRESS', 'sampling/parity/coverage')
    with session('cpu', 'FT-02_sampling'):
        pool, order = read_jsonl(CF/'pool_manifest.jsonl'), read_jsonl(CF/'sample_order.jsonl')
        pool0, order0 = read_jsonl(NB1C/'pool_manifest.jsonl'), read_jsonl(NB1C/'sample_order.jsonl')
        nsl = read_json(NB1R/'sampling_lock.json')
        assert sha(CF/'pool_manifest.jsonl') == sha(NB1C/'pool_manifest.jsonl') == nsl['pool_sha256']
        assert sha(CF/'sample_order.jsonl') == sha(NB1C/'sample_order.jsonl') == nsl['order_sha256']
        assert len(order) == 45600 and len(order)//8 == UPDATES
        write_json(RF/'sampling_lock.json', dict(at=now(), pool_sha256=sha(CF/'pool_manifest.jsonl'), order_sha256=sha(CF/'sample_order.jsonl'), source=dict(pool=str(NB1C/'pool_manifest.jsonl'), order=str(NB1C/'sample_order.jsonl')),
                                                  NB1_sampling_lock_sha256=sha(NB1R/'sampling_lock.json'), byte_identical=True, regenerated=False,
                                                  inputs=len(order), updates=len(order)//8, per_epoch=760, NB1_stats={k: nsl[k] for k in ['tile_usage_min', 'tile_usage_max', 'fallback_inputs', 'repeated_tile_within_epoch_inputs', 'unique_parents', 'unique_groups', 'same_parent_microbatches']}))
        # ---- parity
        idx, reason = select(order, pool)
        A, B = Inputs(pool, order, limit_GiB=1.), Inputs(pool0, order0, limit_GiB=1.)
        trace = {r['step']: r for r in read_jsonl(NB1U/'train/trace.jsonl')}
        rows = []
        for i in idx:
            o = order[i]
            a, b = A.item(o), B.item(order0[i])
            t = trace[i//8+1]
            rows.append(dict(index=i, reason=reason[i], view_id=o['view_id'], kind=A.pool[o['view_id']]['kind'], epoch=o['epoch'], position=o['position'], seed=o['augmentation_seed'],
                             tensor_equal=bool((a['img'] == b['img']).all()), boxes_equal=bool(np.array_equal(a['boxes'], b['boxes'])), cls_equal=bool(np.array_equal(a['cls'], b['cls'])),
                             ids_equal=bool(np.array_equal(a['ids'], b['ids'])), flags_equal=a['flags'] == b['flags'], GT=len(a['ids']), affine=a['flags']['affine'], flip=a['flags']['flip'],
                             NB1_trace_view=t['views'][i % 8] == o['view_id'], NB1_trace_affine=t['affine'][i % 8] == a['flags']['affine']))
        flips_ok = []
        for w in sorted({i//8 for i in idx if i < 8 or i >= len(order)-8}):
            fl = sum(A.item(order[8*w+j])['flags']['flip'] for j in range(8))
            flips_ok.append(dict(step=w+1, flips=fl, NB1_trace_flips=trace[w+1]['flips'], equal=fl == trace[w+1]['flips']))
        ok = all(all(v for k, v in r.items() if k.endswith(('_equal', 'trace_view', 'trace_affine'))) for r in rows) and all(f['equal'] for f in flips_ok)
        write_json(RF/'data_parity.json', dict(at=now(), status='PASS' if ok else 'FAIL', rule='first window + last window + first occurrence of each input type + evenly spaced fill to 32 (fixed before any FT1 metric)',
                                               inputs=rows, window_flip_counts=flips_ok, kinds_covered=dict(Counter(r['reason'] for r in rows)),
                                               method='same data.py code on FT1 byte-copied config vs NB1 config (tensors/boxes/classes/ids/flags), plus view/affine/flip vs NB1 main-run trace.jsonl',
                                               note='no semantic change of transforms; identical code object'))
        # ---- coverage / exposure (train only)
        prow = {r['id']: r for r in pool}
        uniq = defaultdict(set)
        ctx_exp = Counter()
        full_exp = Counter()
        tile_use = Counter()
        parent_ctx = defaultdict(Counter)
        for o in order:
            r = prow[o['view_id']]
            for a in r['annotations']:
                if o['slot'] == 0:
                    full_exp[a['class_id']] += 1
                else:
                    ctx_exp[a['class_id']] += 1
                    parent_ctx[a['class_id']][o['parent_id']] += 1
                    if r['kind'] == 'tile':
                        uniq[a['class_id']].add(a['annotation_id'])
            if r['kind'] == 'tile':
                tile_use[o['view_id']] += 1
        gt = Counter(a['category_id']-1 for a in read_json(DATA/'coco/train.json')['annotations'])
        tiles_per_parent = Counter(r['parent_image_id'] for r in pool if r['kind'] == 'tile')
        per_class = []
        for k, lab in enumerate(LABELS):
            tot = sum(parent_ctx[k].values())
            top = sum(v for _, v in parent_ctx[k].most_common(10))
            per_class.append(dict(label=lab, GT=gt[k], unique_GT_in_scheduled_tiles=len(uniq[k]), unique_fraction=len(uniq[k])/gt[k], full_exposures=full_exp[k], context_exposures=ctx_exp[k],
                                  context_parents=len(parent_ctx[k]), top10_parent_share_of_context=top/tot if tot else None))
        nb1cov = read_json(NB1R/'coverage.json')
        cov = dict(at=now(), scope='train190 only', parents=190, full_views=sum(r['kind'] == 'full' for r in pool), safe_tiles=sum(r['kind'] == 'tile' for r in pool),
                   empty_unverified_negative_tiles=sum(bool(r.get('empty_unverified_negative')) for r in pool), parents_full_fallback=sorted(p for p in range(1, 300) if p in {r['parent_image_id'] for r in pool} and tiles_per_parent[p] == 0),
                   parents_with_1_2_tiles=sum(1 for p, n in tiles_per_parent.items() if n < 3), tile_usage=dict(min=min(tile_use.values()), max=max(tile_use.values()), median=float(np.median(list(tile_use.values()))),
                   tiles_used=len(tile_use)), per_class=per_class,
                   NB1_reference=dict(safe_tiles=nb1cov['safe_tiles'], geometric_tiles=nb1cov['geometric_tiles'], excluded_tiles=nb1cov['excluded_tiles'], empty_unverified_negative_tiles=nb1cov['empty_unverified_negative_tiles'],
                                      parents_full_fallback=nb1cov['parents_full_fallback'], parents_pool_lt3=len(nb1cov['parents_pool_lt3'])),
                   limitations=['nodule and hypertrophic only partly covered by safe tiles; whole-tile rejection when any GT <50% visible', 'tiles of 28 parents repeated (15-180 uses each)',
                                '3 empty tiles flagged unverified negatives (not verified)', '45,600 inputs from 190 images; 34 inferred groups, not patients'],
                   modified=False)
        write_json(RF/'coverage_audit.json', cov)
        eq = cov['safe_tiles'] == nb1cov['safe_tiles'] and cov['empty_unverified_negative_tiles'] == nb1cov['empty_unverified_negative_tiles'] and cov['parents_full_fallback'] == nb1cov['parents_full_fallback'] \
            and cov['parents_with_1_2_tiles'] == len(nb1cov['parents_pool_lt3']) and cov['tile_usage']['min'] == nsl['tile_usage_min'] and cov['tile_usage']['max'] == nsl['tile_usage_max']
    task('FT-02', 'DONE' if ok and eq else 'BLOCKED', f"sampling_lock.json (byte-identical), data_parity.json ({'PASS' if ok else 'FAIL'}, 32 inputs + NB1 trace), coverage_audit.json (matches NB1={eq})")
    print('PARITY', ok, 'COVERAGE_EQ', eq, [(c['label'], c['unique_GT_in_scheduled_tiles'], c['GT']) for c in per_class], flush=True)


if __name__ == '__main__':
    main()
