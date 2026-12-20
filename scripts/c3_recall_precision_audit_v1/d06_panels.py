"""D06: locked hash/round-robin sampling of <=120 seed2026 cases; context+detail panes at source resolution."""
from .common import *
import csv
import hashlib
from collections import defaultdict
import numpy as np
import cv2

QUOTAS = [('papule_FN', 24), ('papule_FP', 24), ('tiny_other_FN', 24), ('hypertrophic_FN', 8), ('hypertrophic_FP', 8),
          ('atrophic_FN', 8), ('atrophic_FP', 8), ('nodule_FN', 8), ('nodule_FP', 8)]
PANE = 256


def rank(q, key):
    return hashlib.sha256(f'c3rpa|{q}|{key}'.encode()).hexdigest()


def pick(q, items, n):
    by = defaultdict(list)
    for it in items: by[it['image_id']].append(it)
    for v in by.values(): v.sort(key=lambda it: rank(q, it['key']))
    order = sorted(by, key=lambda i: by[i][0] and rank(q, by[i][0]['key']))
    out = []; r = 0
    while len(out) < n and any(len(by[i]) > r for i in order):
        for i in order:
            if len(by[i]) > r and len(out) < n: out.append(by[i][r])
        r += 1
    return out


def crop(img, box, margin, minside):
    x0, y0, x1, y1 = box; cx, cy = (x0+x1)/2, (y0+y1)/2
    side = max((x1-x0), (y1-y0))*margin; side = max(side, minside)
    h, w = img.shape[:2]
    a, b = int(max(0, cx-side/2)), int(max(0, cy-side/2)); c, d = int(min(w, cx+side/2)), int(min(h, cy+side/2))
    return (a, b, c, d)


def pane(img, win, boxes):
    a, b, c, d = win; sub = img[b:d, a:c].copy()
    s = PANE/max(sub.shape[:2])
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_NEAREST
    sub = cv2.resize(sub, (max(1, round(sub.shape[1]*s)), max(1, round(sub.shape[0]*s))), interpolation=interp)
    for bx, col in boxes:
        p = [int(round((bx[0]-a)*s)), int(round((bx[1]-b)*s)), int(round((bx[2]-a)*s)), int(round((bx[3]-b)*s))]
        cv2.rectangle(sub, (p[0]-1, p[1]-1), (p[2]+1, p[3]+1), col, 1)
    out = np.full((PANE, PANE, 3), 255, np.uint8); out[:sub.shape[0], :sub.shape[1]] = sub
    return out, s


def main():
    assert not (RF/'panels/PANEL_INDEX.csv').exists()
    with session('D06_panels') as check:
        fn = [r for r in csv.DictReader((RF/'FN_BY_ANNOTATION.csv').open(encoding='utf8')) if r['seed'] == '2026']
        fp = [r for r in csv.DictReader((RF/'FP_BY_PREDICTION.csv').open(encoding='utf8')) if r['seed'] == '2026']
        coco = read_json(DATA/'coco/val.json'); ims = {im['id']: im for im in coco['images']}
        ann = {a['id']: a for a in coco['annotations']}
        preds = {r['image_id']: r for r in read_jsonl(CONT/'seed2026/predictions.jsonl')}
        pools = dict(papule_FN=[r for r in fn if r['class_id'] == '2'], papule_FP=[r for r in fp if r['class_id'] == '2'],
                     tiny_other_FN=[r for r in fn if r['size'] == 'lt8px' and r['class_id'] not in ('2', '4')],
                     hypertrophic_FN=[r for r in fn if r['class_id'] == '7'], hypertrophic_FP=[r for r in fp if r['class_id'] == '7'],
                     atrophic_FN=[r for r in fn if r['class_id'] == '6'], atrophic_FP=[r for r in fp if r['class_id'] == '6'],
                     nodule_FN=[r for r in fn if r['class_id'] == '4'], nodule_FP=[r for r in fp if r['class_id'] == '4'])
        cases = []
        for q, n in QUOTAS:
            items = [dict(r, image_id=int(r['image_id']), key=r['annotation_id'] if 'FN' in q else f"{r['image_id']}:{r['prediction_index']}") for r in pools[q]]
            got = pick(q, items, n)
            for g in got: g['quota'] = q
            cases += got
            print(q, 'available', len(items), 'picked', len(got), flush=True)
        out = RF/'panels'; out.mkdir(parents=True, exist_ok=True); rows = []; cache = {}
        for n, c in enumerate(cases):
            check(); iid = c['image_id']
            if iid not in cache: cache = {iid: cv2.imread(str(DATA/ims[iid]['file_name']), cv2.IMREAD_COLOR)}
            img = cache[iid]
            if 'FN' in c['quota']:
                a = ann[int(c['annotation_id'])]; x, y, w, h = a['bbox']; box = [x, y, x+w, y+h]; main = (box, (0, 200, 0))
            else:
                box = json.loads(c['bbox_xyxy']); main = (box, (0, 0, 230))
            # other boxes nearby: GT (green) and operating preds (red/blue) for context
            th = read_json(CONT/'thresholds_by_seed.json')['held_thresholds']['2026'][str(iid)] if n == 0 or cases[n-1]['image_id'] != iid else th
            others = [([a2['bbox'][0], a2['bbox'][1], a2['bbox'][0]+a2['bbox'][2], a2['bbox'][1]+a2['bbox'][3]], (0, 160, 0)) for a2 in coco['annotations'] if a2['image_id'] == iid]
            others += [(p['bbox_xyxy'], (200, 120, 0)) for p in preds[iid]['predictions'] if p['detector_score'] >= th[p['class_id']]]
            ctx_win = crop(img, box, 6, 256); det_win = crop(img, box, 2.5, 48)
            near = lambda win: [o for o in others if o[0][2] > win[0] and o[0][0] < win[2] and o[0][3] > win[1] and o[0][1] < win[3]]
            p1, s1 = pane(img, ctx_win, near(ctx_win)+[main]); p2, s2 = pane(img, det_win, [main])
            tile = np.full((PANE+34, 2*PANE+6, 3), 255, np.uint8); tile[34:, :PANE] = p1; tile[34:, PANE+6:] = p2
            cap1 = f"#{n:03d} {c['quota']} img{iid} {c['label']}"
            cap2 = (f"{c['primary'][:18]} side{float(c['side1280']):.1f} r{c['score_ratio_S1'] or '-'}" if 'FN' in c['quota'] else
                    f"{c['kind'][:22]} r{float(c['score_ratio']):.2f} GT:{c['nearest_GT_label'][:10]}")
            cv2.putText(tile, cap1, (2, 13), cv2.FONT_HERSHEY_SIMPLEX, .42, (0, 0, 0), 1); cv2.putText(tile, cap2, (2, 29), cv2.FONT_HERSHEY_SIMPLEX, .42, (0, 0, 0), 1)
            c['tile'] = tile
            rows.append(dict(case=n, quota=c['quota'], image_id=iid, key=c['key'], label=c['label'], detail=c.get('primary', c.get('kind')), rank=rank(c['quota'], c['key']),
                             context_window=json.dumps(ctx_win), detail_window=json.dumps(det_win), context_scale=round(s1, 4), detail_scale=round(s2, 4),
                             sheet=n//12))
        for sh in range(0, len(cases), 12):
            ts = [c['tile'] for c in cases[sh:sh+12]]
            while len(ts) % 2: ts.append(np.full_like(ts[0], 255))
            grid = np.vstack([np.hstack([ts[i], np.full((ts[0].shape[0], 8, 3), 255, np.uint8), ts[i+1]]) for i in range(0, len(ts), 2)])
            cv2.imwrite(str(out/f'sheet_{sh//12:02d}.jpg'), grid, [cv2.IMWRITE_JPEG_QUALITY, 92])
        write_csv(out/'PANEL_INDEX.csv', rows, list(rows[0]))
        write_json(out/'PANEL_LEGEND.json', dict(green='target GT (FN case) / other GT thin', red='FP prediction (FP case)', orange='other operating predictions seed2026',
                                                 left='context (6x box, >=256px source)', right='detail (2.5x box, >=48px source); upscale nearest, downscale area; no super-resolution',
                                                 r='score/held threshold', note='non-expert visual notes only; no label change'))


if __name__ == '__main__':
    main()
