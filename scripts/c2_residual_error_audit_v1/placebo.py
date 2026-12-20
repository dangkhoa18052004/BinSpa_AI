"""Addendum 2: placebo (chance) control for same-class IoU>=.5 hits of C2_2026 routed raw proposals.
python -m scripts.c2_residual_error_audit_v1.placebo"""
import pickle
from collections import Counter, defaultdict
import numpy as np
from scripts.skin_multicondition_v1.evaluation.evaluator import iou
from .common import *
from .trace import load_raw, replay

BANDS = ['>=1', '0.75-1', '0.5-0.75', '0.25-0.5', '0-0.25', 'none']


def band(r):
    return 'none' if r <= 0 else '>=1' if r >= 1 else '0.75-1' if r >= .75 else '0.5-0.75' if r >= .5 else '0.25-0.5' if r >= .25 else '0-0.25'


def placebos(box, all_gt, W, H):
    x0, y0, x1, y1 = box
    w, h = x1-x0, y1-y0
    out = []
    for m in (4, 6, 8):
        d = m*max(w, h, 10.)
        for dx, dy in [(d, 0), (-d, 0), (0, d), (0, -d)]:
            b = [x0+dx, y0+dy, x1+dx, y1+dy]
            if b[0] < 0 or b[1] < 0 or b[2] > W or b[3] > H:
                continue
            if len(all_gt) and iou([b], all_gt).max() >= .1:
                continue
            out.append(b)
            if len(out) == 2:
                return out
    return out


def best_ratio(A, k, box, t):
    m = A['classes'] == k
    if not m.any():
        return 0., -1
    o = iou(A['boxes'][m], [box])[:, 0]
    hit = o >= .5
    if not hit.any():
        return 0., -1
    s = A['scores'][m][hit]
    st = A['stage'][m][hit]
    i = int(s.argmax())
    return float(s[i]/t), int(st[i])


def main():
    assert_protocol_locked()
    with cpu_session('placebo'):
        d = pickle.load(open(RF/'_trace.pkl', 'rb'))
        tp = {aid for (n, aid) in d['out']['tp_box'] if n == 'C2_2026'}
        gt_rows = d['gt_rows']
        TH = d['TH']['C2_2026']
        coco, raw, info = load_raw()
        gts = defaultdict(list)
        for a in coco['annotations']:
            gts[a['image_id']].append(a)
        rows = []
        for im in coco['images']:
            iid = im['id']
            A = replay(2026, iid, raw)
            thr = TH['held'][iid]
            allb = [[a['bbox'][0], a['bbox'][1], a['bbox'][0]+a['bbox'][2], a['bbox'][1]+a['bbox'][3]] for a in gts[iid]]
            for a, b in zip(gts[iid], allb):
                k = a['category_id']-1
                r, st = best_ratio(A, k, b, thr[k])
                ps = placebos(b, allb, im['width'], im['height'])
                pr = [best_ratio(A, k, p, thr[k])[0] for p in ps]
                rows.append(dict(annotation_id=a['id'], label=LABELS[k], size_bin=gt_rows[a['id']]['size_bin'], TP=a['id'] in tp, gt_ratio=r, gt_stage=st, placebo_ratios=pr))
        res = {}
        for name, filt in [('FN_all', lambda r: not r['TP']), ('FN_tiny', lambda r: not r['TP'] and r['size_bin'] == 'lt8px'),
                           ('FN_non_tiny', lambda r: not r['TP'] and r['size_bin'] != 'lt8px'), ('TP_all', lambda r: r['TP'])] + \
                          [(f'FN_{l}', (lambda l: lambda r: not r['TP'] and r['label'] == l)(l)) for l in LABELS]:
            rs = [r for r in rows if filt(r)]
            g = Counter(band(r['gt_ratio']) for r in rs)
            p = Counter(band(x) for r in rs for x in r['placebo_ratios'])
            npl = sum(len(r['placebo_ratios']) for r in rs)
            res[name] = dict(n_GT=len(rs), n_placebo=npl, GT_without_valid_placebo=sum(not r['placebo_ratios'] for r in rs),
                             GT_rate={b: g[b]/len(rs) if rs else None for b in BANDS}, placebo_rate={b: p[b]/npl if npl else None for b in BANDS},
                             verdict={b: (None if not rs or not npl or g[b] == 0 else ('not_distinguishable_from_chance' if p[b]/npl >= .5*g[b]/len(rs) else 'location_specific_signal')) for b in BANDS[:-1]})
        write_json(RF/'placebo_control.json', dict(at=now(), addendum='configs/c2_residual_error_audit_v1/protocol_addendum_2.json', system='C2_2026 routed raw proposals, merged-held fold thresholds',
                                                   rule='band verdict not_distinguishable_from_chance when placebo rate >= 0.5 x FN-GT rate', results=res))
        with open(RF/'_placebo_rows.pkl', 'wb') as fh:
            pickle.dump(rows, fh)
    for k in ['FN_all', 'FN_tiny', 'FN_non_tiny', 'TP_all']:
        v = res[k]
        print(k, v['n_GT'], v['n_placebo'], {b: (round(v['GT_rate'][b], 3), round(v['placebo_rate'][b], 3)) for b in BANDS}, flush=True)


if __name__ == '__main__':
    main()
