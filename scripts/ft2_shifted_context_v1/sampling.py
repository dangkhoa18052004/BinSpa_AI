"""F2-02: sampling lock (FT2 pool/order byte copies, not regenerated), order integrity, data parity on 32 rule-selected inputs:
old views (full_*, tile_*) -> FT2 config vs FT1 config through the same data.py with the same seed (tensor/boxes/classes/ids/flags equal);
shift_* views -> geometry recomputed directly from the source image and train.json (crop, resize, boxes, classes, ids, retained fraction),
plus augmentation consistency (tiles: no affine; flip mirrors boxes). Train-only coverage/exposure audit. Sampling is not modified."""
from collections import Counter, defaultdict
import cv2
import numpy as np
from .common import *
from scripts.nb1_parent_context_v1.data import Inputs, S
from scripts.nb1_parent_context_v1.schedule import seed_of
from scripts.skin_multicondition_v1.recall_recovery import read_bgr
from scripts.skin_multicondition_v1.error_analysis import size_bin


def select(order, pool, ims, cls_of):
    """Fixed rule (written before any FT2 metric): first window, last window, first occurrence of each input type, then evenly spaced fill to 32."""
    rows = {r['id']: r for r in pool}
    tiny = lambda a: size_bin(a['original_box'], ims[rows_parent[a['annotation_id']]]) == 'lt8px'
    rows_parent = {a['annotation_id']: r['parent_image_id'] for r in pool for a in r['annotations']}
    shift = lambda o: o['view_id'].startswith('shift_')
    old_tile = lambda o: o['view_id'].startswith('tile_')
    clipped = lambda o: any(a['retained_fraction'] < 1-1e-9 for a in rows[o['view_id']]['annotations'])
    has = lambda o, c: any(a['class_id'] == c for a in rows[o['view_id']]['annotations'])
    idx = list(range(8))+list(range(len(order)-8, len(order)))
    kinds = {
        'full_slot': lambda o: o['slot'] == 0, 'old_tile_context': old_tile, 'shift_context': shift,
        'FULL_FALLBACK_NO_SAFE_TILE': lambda o: o['tag'] == 'FULL_FALLBACK_NO_SAFE_TILE',
        'empty_unverified_negative': lambda o: rows[o['view_id']].get('empty_unverified_negative'),
        'old_tile_clipped_GT': lambda o: old_tile(o) and clipped(o), 'shift_clipped_GT': lambda o: shift(o) and clipped(o),
        'old_tile_nodule': lambda o: old_tile(o) and has(o, 4), 'shift_nodule': lambda o: shift(o) and has(o, 4),
        'old_tile_hypertrophic': lambda o: old_tile(o) and has(o, 7), 'shift_hypertrophic': lambda o: shift(o) and has(o, 7),
        'shift_tiny': lambda o: shift(o) and any(tiny(a) for a in rows[o['view_id']]['annotations']),
        'shift_melasma': lambda o: shift(o) and has(o, 5), 'shift_atrophic': lambda o: shift(o) and has(o, 6),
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


def shift_geometry(row, item_cache, aug, src_cache, anns, ims):
    """Independent recomputation of a shifted window from the source image + train.json (no pool tile_box used)."""
    pid = row['parent_image_id']
    if src_cache.get('pid') != pid:
        src_cache.update(pid=pid, img=read_bgr(row['source']))
    img = src_cache['img']
    x0, y0, x1, y1 = row['window']
    im = ims[pid]
    dims_ok = [img.shape[1], img.shape[0]] == [im['width'], im['height']] and x1-x0 == TILE_ and y1-y0 == TILE_ and x0 >= 0 and y0 >= 0 and x1 <= im['width'] and y1 <= im['height']
    ref = cv2.resize(img[y0:y1, x0:x1], (S, S), interpolation=cv2.INTER_LINEAR)
    pixels_equal = bool(np.array_equal(ref, item_cache['img']))
    exp_ids, exp_boxes, exp_cls, retained = [], [], [], []
    for a in sorted(anns[pid], key=lambda a: a['id']):
        bx, by, bw, bh = a['bbox']
        cx0, cy0, cx1, cy1 = max(bx, x0), max(by, y0), min(bx+bw, x1), min(by+bh, y1)
        if cx1 <= cx0 or cy1 <= cy0:
            continue
        fr = (cx1-cx0)*(cy1-cy0)/(bw*bh)
        exp_ids.append(a['id'])
        exp_cls.append(a['category_id']-1)
        retained.append(fr)
        exp_boxes.append([(cx0-x0)*S/TILE_, (cy0-y0)*S/TILE_, (cx1-x0)*S/TILE_, (cy1-y0)*S/TILE_])
    order_ids = [int(i) for i in item_cache['ids']]
    pos = {i: k for k, i in enumerate(exp_ids)}
    same_set = sorted(order_ids) == sorted(exp_ids)
    box_diff = max([float(np.abs(np.array(exp_boxes[pos[i]])-item_cache['boxes'][k]).max()) for k, i in enumerate(order_ids)] or [0.]) if same_set else None
    cls_ok = same_set and [exp_cls[pos[i]] for i in order_ids] == [int(c) for c in aug['cls']]
    b0, b1 = item_cache['boxes'], aug['boxes']
    flip_ok = bool(np.allclose(b1, np.stack([S-b0[:, 2], b0[:, 1], S-b0[:, 0], b0[:, 3]], 1) if len(b0) else b0)) if aug['flags']['flip'] else bool(np.array_equal(b0, b1))
    return dict(dims_inside=dims_ok, pixels_equal_independent_resize=pixels_equal, ids_equal_source_GT_intersecting=same_set, max_box_diff_px=box_diff, classes_equal_train_json=bool(cls_ok),
                min_retained=min(retained) if retained else None, no_truncated_lt50=all(r >= .5 for r in retained), no_affine=aug['flags']['affine'] == 'none', flip_boxes_consistent=flip_ok,
                ids_after_augment_equal=list(aug['ids']) == order_ids)


TILE_ = 1920


def main():
    protected_check()
    task('F2-02', 'IN_PROGRESS', 'sampling/parity/coverage')
    with session('cpu', 'F2-02_sampling'):
        pool, order = read_jsonl(CF/'pool_manifest.jsonl'), read_jsonl(CF/'sample_order.jsonl')
        pool1, order1 = read_jsonl(FT1C/'pool_manifest.jsonl'), read_jsonl(FT1C/'sample_order.jsonl')
        assert sha(CF/'pool_manifest.jsonl') == sha(DC/'pool_manifest.jsonl') == POOL_SHA
        assert sha(CF/'sample_order.jsonl') == sha(DC/'sample_order.jsonl') == ORDER_SHA
        tr = read_json(DATA/'coco/train.json')
        ims = {i['id']: i for i in tr['images']}
        anns = tr['annotations']
        by_img = defaultdict(list)
        for a in anns:
            by_img[a['image_id']].append(a)
        cls_of = {a['id']: a['category_id']-1 for a in anns}
        rows = {r['id']: r for r in pool}
        # ---- order integrity
        per_epoch = Counter(o['epoch'] for o in order)
        integ = dict(inputs=len(order), updates=len(order)//8, epochs=len(per_epoch), per_epoch_760=all(v == 760 for v in per_epoch.values()),
                     four_per_parent_per_epoch=all(Counter(o['parent_id'] for o in order if o['epoch'] == e) == Counter({p: 4 for p in ims}) for e in range(1, 61)),
                     full_slots=sum(o['slot'] == 0 for o in order), seeds_equal_rule=all(o['augmentation_seed'] == seed_of(o['epoch'], o['position']) for o in order),
                     positions_sequential=all(o['position'] == i % 760 for i, o in enumerate(order)), views_in_pool=all(o['view_id'] in rows for o in order),
                     parent_matches_view=all(rows[o['view_id']]['parent_image_id'] == o['parent_id'] for o in order),
                     same_parent_microbatches=sum(order[i]['parent_id'] == order[i+1]['parent_id'] for i in range(0, len(order), 2)),
                     view_kind_counts=dict(Counter('shift' if o['view_id'].startswith('shift_') else o['view_kind'] for o in order)),
                     fallback_inputs=sum(o['tag'] == 'FULL_FALLBACK_NO_SAFE_TILE' for o in order),
                     annotation_ids_valid=all(a['annotation_id'] in cls_of and cls_of[a['annotation_id']] == a['class_id'] for r in pool for a in r['annotations']))
        integ_ok = integ['inputs'] == 45600 and integ['updates'] == UPDATES and integ['epochs'] == 60 and integ['per_epoch_760'] and integ['four_per_parent_per_epoch'] and integ['full_slots'] == 11400 \
            and integ['seeds_equal_rule'] and integ['views_in_pool'] and integ['parent_matches_view'] and integ['annotation_ids_valid'] and integ['positions_sequential']
        write_json(RF/'sampling_lock.json', dict(at=now(), pool_sha256=sha(CF/'pool_manifest.jsonl'), order_sha256=sha(CF/'sample_order.jsonl'),
                                                  source=dict(pool=str(DC/'pool_manifest.jsonl'), order=str(DC/'sample_order.jsonl')), design_lock_pool_sha256=read_json(DR/'design_lock.json')['pool_sha256'],
                                                  schedule_summary_order_sha256=read_json(DR/'schedule_summary.json')['order_sha256'], byte_identical=True, regenerated=False, integrity=integ, integrity_ok=integ_ok))
        # ---- parity
        idx, reason = select(order, pool, ims, cls_of)
        A, B = Inputs(pool, order, limit_GiB=1.), Inputs(pool1, order1, limit_GiB=1.)
        res, src_cache = [], {}
        for i in idx:
            o = order[i]
            a = A.item(o)
            r = dict(index=i, reason=reason[i], view_id=o['view_id'], kind=rows[o['view_id']]['kind'], origin=rows[o['view_id']].get('origin'), epoch=o['epoch'], position=o['position'],
                     seed=o['augmentation_seed'], GT=len(a['ids']), affine=a['flags']['affine'], flip=a['flags']['flip'], repeat_identical=None)
            a2 = A.item(o)
            r['repeat_identical'] = bool((a['img'] == a2['img']).all()) and np.array_equal(a['boxes'], a2['boxes']) and a['flags'] == a2['flags']
            if o['view_id'].startswith('shift_'):
                r['check'] = 'shift_vs_source'
                r.update(shift_geometry(rows[o['view_id']], A.cache.get(o['view_id']), a, src_cache, by_img, ims))
                r['ok'] = r['repeat_identical'] and r['dims_inside'] and r['pixels_equal_independent_resize'] and r['ids_equal_source_GT_intersecting'] and r['max_box_diff_px'] is not None and r['max_box_diff_px'] <= 1e-6 \
                    and r['classes_equal_train_json'] and r['no_truncated_lt50'] and r['no_affine'] and r['flip_boxes_consistent'] and r['ids_after_augment_equal']
            else:
                b = B.item(o)  # same view row in the FT1 pool, same seed -> identical processing expected
                r['check'] = 'old_view_vs_FT1_config'
                r.update(tensor_equal=bool((a['img'] == b['img']).all()), boxes_equal=bool(np.array_equal(a['boxes'], b['boxes'])), cls_equal=bool(np.array_equal(a['cls'], b['cls'])),
                         ids_equal=bool(np.array_equal(a['ids'], b['ids'])), flags_equal=a['flags'] == b['flags'], row_equal_FT1={k: v for k, v in rows[o['view_id']].items() if k != 'origin'} == B.pool[o['view_id']],
                         cls_equal_train_json=[int(c) for c in a['cls']] == [cls_of[int(x)] for x in a['ids']])
                r['ok'] = r['repeat_identical'] and all(r[k] for k in ['tensor_equal', 'boxes_equal', 'cls_equal', 'ids_equal', 'flags_equal', 'row_equal_FT1', 'cls_equal_train_json'])
            res.append(r)
        kinds_ok = all(any(r['reason'] == 'first_'+k for r in res) for k in ['full_slot', 'old_tile_context', 'shift_context', 'FULL_FALLBACK_NO_SAFE_TILE', 'shift_clipped_GT', 'shift_nodule', 'shift_hypertrophic', 'shift_tiny'])
        ok = all(r['ok'] for r in res) and kinds_ok and integ_ok
        # all 464 shifted windows: un-augmented geometry vs source (cheap, deterministic)
        allshift, sc = [], {}
        C = Inputs(pool, order, limit_GiB=.2)
        for r in sorted((r for r in pool if r.get('origin') == 'shifted_v1'), key=lambda r: (r['parent_image_id'], r['id'])):
            it = C.cache.get(r['id'])
            g = shift_geometry(r, it, dict(boxes=it['boxes'], ids=it['ids'], cls=np.array([cls_of[int(x)] for x in it['ids']]), flags=dict(flip=False, affine='none')), sc, by_img, ims)
            allshift.append(g['dims_inside'] and g['pixels_equal_independent_resize'] and g['ids_equal_source_GT_intersecting'] and (g['max_box_diff_px'] or 0) <= 1e-6 and g['classes_equal_train_json'] and g['no_truncated_lt50'])
        ok = ok and all(allshift)
        write_json(RF/'data_parity.json', dict(at=now(), status='PASS' if ok else 'FAIL', rule='first window + last window + first occurrence of each input type + evenly spaced fill to 32 (fixed before any FT2 metric)',
                                               inputs=res, kinds_covered=dict(Counter(r['reason'] for r in res)), kinds_required_present=kinds_ok,
                                               all_shift_windows_geometry=dict(checked=len(allshift), ok=sum(allshift)),
                                               method=dict(old_views='same data.py code: FT2 config vs FT1 config, same view row and same augmentation seed -> tensor/boxes/classes/ids/flags equal',
                                                           shift_views='source image crop + independent cv2 INTER_LINEAR resize 1920->1280 vs cached view (pixel-exact); boxes recomputed from train.json bbox clipped to window x 1280/1920; classes from train.json; retained >= 0.5; tiles: no affine; flip mirrors boxes'),
                                               note='no semantic change of transforms; identical code object; tensors of shift_* not compared with old views'))
        # ---- coverage / exposure (train only), FT1-comparable definitions
        uniq, ctx_exp, full_exp, tile_use, parent_ctx = defaultdict(set), Counter(), Counter(), Counter(), defaultdict(Counter)
        for o in order:
            r = rows[o['view_id']]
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
        gt = Counter(a['category_id']-1 for a in anns)
        ft1cov = read_json(FT1R/'coverage_audit.json')
        per_class = []
        for k, lab in enumerate(LABELS):
            tot = sum(parent_ctx[k].values())
            per_class.append(dict(label=lab, GT=gt[k], unique_GT_in_scheduled_tiles=len(uniq[k]), FT1_unique=ft1cov['per_class'][k]['unique_GT_in_scheduled_tiles'], unique_fraction=len(uniq[k])/gt[k],
                                  full_exposures=full_exp[k], context_exposures=ctx_exp[k], FT1_context_exposures=ft1cov['per_class'][k]['context_exposures'], context_parents=len(parent_ctx[k]),
                                  top10_parent_share_of_context=sum(v for _, v in parent_ctx[k].most_common(10))/tot if tot else None))
        tpp = Counter(r['parent_image_id'] for r in pool if r['kind'] == 'tile')
        cov = dict(at=now(), scope='train190 only', parents=190, full_views=sum(r['kind'] == 'full' for r in pool), safe_tiles=sum(r['kind'] == 'tile' for r in pool),
                   P0_tiles=sum(r.get('origin') == 'P0_grid' for r in pool), shifted_windows=sum(r.get('origin') == 'shifted_v1' for r in pool),
                   empty_unverified_negative_tiles=sum(bool(r.get('empty_unverified_negative')) for r in pool), parents_full_fallback=sorted(p for p in ims if tpp[p] == 0),
                   tile_usage=dict(min=min(tile_use.values()), max=max(tile_use.values()), median=float(np.median(list(tile_use.values()))), tiles_used=len(tile_use)), per_class=per_class,
                   design_reference=str(DR/'COVERAGE_COMPARISON.csv'), modified=False)
        write_json(RF/'coverage_audit.json', cov)
        d = {r['label']: r for r in __import__('csv').DictReader(open(DR/'COVERAGE_COMPARISON.csv', encoding='utf8'))}
        eq = all(c['unique_GT_in_scheduled_tiles'] == int(d[c['label']]['new_context_unique']) for c in per_class)
    task('F2-02', 'DONE' if ok and eq else 'BLOCKED', f"sampling_lock.json (byte copies, integrity {integ_ok}), data_parity.json ({'PASS' if ok else 'FAIL'}: 32 inputs + all 464 shift windows vs source), coverage_audit.json (= design {eq})")
    print('PARITY', ok, kinds_ok, integ_ok, sum(allshift), len(allshift), 'COVERAGE_EQ', eq, [(c['label'], c['FT1_unique'], c['unique_GT_in_scheduled_tiles'], c['GT']) for c in per_class], flush=True)
    for r in res:
        if not r['ok']:
            print('BAD', r, flush=True)


if __name__ == '__main__':
    main()
