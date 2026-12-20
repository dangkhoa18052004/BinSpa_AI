"""D07: train-side evidence from manifests/annotations only (no inference on train, no per-val-case train search)."""
from .core import *
import csv
from collections import Counter, defaultdict

BINS = [(0, 8, 'lt8'), (8, 16, '8_16'), (16, 32, '16_32'), (32, 1e9, 'ge32')]


def b(x):
    return next(n for lo, hi, n in BINS if lo <= x < hi)


def cross_class_pairs(coco):
    by = defaultdict(list)
    for a in coco['annotations']:
        x, y, w, h = a['bbox']; by[a['image_id']].append((a['category_id']-1, [x, y, x+w, y+h]))
    c = Counter(); c1 = Counter()
    for v in by.values():
        if len(v) < 2: continue
        bb = np.array([q[1] for q in v]); I = iou(bb, bb)
        for i in range(len(v)):
            for j in range(i+1, len(v)):
                if v[i][0] != v[j][0]:
                    key = '|'.join(sorted([LABELS[v[i][0]], LABELS[v[j][0]]]))
                    if I[i, j] >= .5: c[key] += 1
                    elif I[i, j] >= .1: c1[key] += 1
    return c, c1


def main():
    assert not (RF/'TRAIN_SIDE_EVIDENCE.md').exists()
    with session('D07_train') as check:
        tr = read_json(DATA/'coco/train.json'); va = read_json(DATA/'coco/val.json')
        counts = {}
        for name, co in [('train', tr), ('val', va)]:
            ims = {i['id']: i for i in co['images']}; c = Counter()
            for a in co['annotations']:
                x, y, w, h = a['bbox']; c[(a['category_id']-1, size_bin([x, y, x+w, y+h], ims[a['image_id']]))] += 1
            counts[name] = c
        pool = {}
        for line in (ROOT/'configs/nb2_rfdetr_context_v1/pool_manifest.jsonl').open(encoding='utf8'):
            r = json.loads(line); pool[r['id']] = r
        trims = {i['id']: i for i in tr['images']}
        exp = defaultdict(Counter); sides = defaultdict(list); n = 0
        for line in (ROOT/'configs/nb2_rfdetr_context_v1/sample_order.jsonl').open(encoding='utf8'):
            o = json.loads(line); v = pool[o['view_id']]; w0, h0, w1, h1 = v['window']; s = 1280/max(w1-w0, h1-h0)
            for a in v['annotations']:
                tb = a['tile_box']; side = np.sqrt(max(tb[2]-tb[0], 0)*max(tb[3]-tb[1], 0))*s
                exp[a['class_id']][(v['kind'], b(side))] += 1
                if n % 7 == 0: sides[(a['class_id'], v['kind'])].append(side)
            n += 1
            if n % 5000 == 0: check()
        # inference-side input px for val GT (best pass = largest input side among full + containing tile windows)
        coco, ims = load_coco(); gts = gt_table(coco, ims)
        fn = {(int(r['annotation_id'])): r for r in csv.DictReader((RF/'FN_BY_ANNOTATION.csv').open(encoding='utf8')) if r['seed'] == '2026'}
        val_rows = []
        for im in ims:
            with np.load(RAW[2026]/f'{im["id"]}.npz') as z: wins = z['windows'].tolist()
            for g in gts.get(im['id'], []):
                side_src = np.sqrt((g['box'][2]-g['box'][0])*(g['box'][3]-g['box'][1]))
                best = side_src*1280/max(im['width'], im['height'])
                for w in wins[1:]:
                    if w[0] <= g['box'][0] and w[1] <= g['box'][1] and w[2] >= g['box'][2] and w[3] >= g['box'][3]:
                        best = max(best, side_src*1280/max(w[2]-w[0], w[3]-w[1]))
                val_rows.append(dict(cls=g['cls'], size=g['size'], best_input=best, FN=g['id'] in fn, primary=fn[g['id']]['primary'] if g['id'] in fn else 'TP'))
        pairs_tr, near_tr = cross_class_pairs(tr); pairs_va, near_va = cross_class_pairs(va)
        # tables
        rows = []
        for k in range(8):
            e = exp[k]; tot = sum(e.values())
            val_k = [r for r in val_rows if r['cls'] == k]
            row = dict(class_id=k, label=LABELS[k], train_GT=sum(counts['train'][(k, s)] for s in SIZES), train_tiny=counts['train'][(k, 'lt8px')],
                       val_GT=sum(counts['val'][(k, s)] for s in SIZES), val_tiny=counts['val'][(k, 'lt8px')], exposure_instances=tot,
                       exposure_share=None, tile_exposure_frac=sum(v for (kind, _), v in e.items() if kind == 'tile')/tot if tot else None,
                       exposure_input_lt8=sum(v for (_, bb), v in e.items() if bb == 'lt8')/tot if tot else None,
                       exposure_input_8_16=sum(v for (_, bb), v in e.items() if bb == '8_16')/tot if tot else None,
                       median_input_side_tile=float(np.median(sides[(k, 'tile')])) if sides[(k, 'tile')] else None,
                       median_input_side_full=float(np.median(sides[(k, 'full')])) if sides[(k, 'full')] else None,
                       val_median_best_input_side=float(np.median([r['best_input'] for r in val_k])) if val_k else None,
                       val_best_input_lt8_frac=float(np.mean([r['best_input'] < 8 for r in val_k])) if val_k else None)
            rows.append(row)
        tot_all = sum(r['exposure_instances'] for r in rows)
        for r in rows: r['exposure_share'] = r['exposure_instances']/tot_all
        write_csv(RF/'TRAIN_EXPOSURE_BY_CLASS.csv', rows, list(rows[0]))
        # val FN rate by best input side bin (RF classes) and no-same-class share
        fnb = []
        for bb in [n for _, _, n in BINS]:
            rr = [r for r in val_rows if r['cls'] in RF_CLASSES and b(r['best_input']) == bb]
            fnb.append(dict(best_input_bin=bb, GT=len(rr), FN=sum(r['FN'] for r in rr), FN_rate=sum(r['FN'] for r in rr)/len(rr) if rr else None,
                            no_same_class_or_routing=sum(r['primary'] in ('ROUTING_REMOVED', 'WRONG_CLASS_CANDIDATE', 'LOCALIZATION_NEAR_MISS', 'NO_MATCHING_CACHED_PROPOSAL') for r in rr)))
        # tiny train exposure at the input scale (all RF classes)
        tiny_train = Counter(); tiny_val = Counter()
        for k in RF_CLASSES:
            for (kind, bb), v in exp[k].items(): tiny_train[bb] += v
        for r in val_rows:
            if r['cls'] in RF_CLASSES and r['size'] == 'lt8px': tiny_val[b(r['best_input'])] += 1
        summary = dict(at=now(), exposure_inputs=n, per_class=rows, val_FN_by_best_input_bin=fnb, RF_exposure_input_bins=dict(tiny_train),
                       val_tiny_RF_best_input_bins=dict(tiny_val), cross_class_IoU_ge_0_5_pairs=dict(train=dict(pairs_tr.most_common()), val=dict(pairs_va.most_common())),
                       cross_class_IoU_0_1_to_0_5_pairs=dict(train=dict(near_tr.most_common(10)), val=dict(near_va.most_common(10))),
                       limits='affine on full views (11580 inputs) changes scale stochastically; sides here are pre-augmentation. No inference on train. Existing B0 train fit (reports/model_diagnostics_after_v4) is a different model.')
        write_once(RF/'TRAIN_SIDE_EVIDENCE.json', summary)
        print(json.dumps({k: v for k, v in summary.items() if k != 'per_class'}, indent=1)[:4000])
        for r in rows: print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == '__main__':
    main()
