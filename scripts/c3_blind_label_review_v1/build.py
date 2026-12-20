"""c3_blind_label_review_v1: sample + render the blind C3 review module from existing caches (CPU only, no model).

Follows configs/c3_blind_label_review_v1/PROTOCOL.json, hash-locked in reports/c3_blind_label_review_v1/PROTOCOL_LOCK.json
BEFORE this script first ran. Refuses to run if the protocol or inputs changed, or if items already exist (write-once).
Never writes answers. python scripts/c3_blind_label_review_v1/build.py
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import csv
import hashlib
import json
import random
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import cv2

T0 = time.perf_counter()
ROOT = Path(__file__).resolve().parents[2]
V = 'c3_blind_label_review_v1'
RF = ROOT/'reports'/V
INT = RF/'internal'
PKG = RF/'goi_review_mu'
LOCK = RF/'PROTOCOL_LOCK.json'
DATA = ROOT/'datasets/skin_multicondition_v1'
AUD = ROOT/'reports/c3_recall_precision_audit_v1'
CONT = ROOT/'reports/c3_s1t1_seed_stability_v1/continuation_01'
LABELS = ['closed_comedo', 'open_comedo', 'papule', 'pustule', 'nodule', 'melasma', 'atrophic_scar', 'hypertrophic_scar']
SIZES = ['lt8px', '8_16px', '16_32px', 'ge32px']
PANE, GAP, OVL = 380, 12, 1600
CYAN = (255, 230, 0)  # BGR
N = dict(PP=30, B1=40, B2=40, A=60)


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def hrank(branch, key):
    return hashlib.sha256(f'c3lr|{branch}|{key}'.encode()).hexdigest()


def iou(a, b):
    ix = max(0., min(a[2], b[2])-max(a[0], b[0])); iy = max(0., min(a[3], b[3])-max(a[1], b[1])); i = ix*iy
    u = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i
    return i/u if u > 0 else 0.


def inside(a, b):
    """fraction of a's area inside b"""
    ix = max(0., min(a[2], b[2])-max(a[0], b[0])); iy = max(0., min(a[3], b[3])-max(a[1], b[1]))
    ar = (a[2]-a[0])*(a[3]-a[1])
    return ix*iy/ar if ar > 0 else 0.


def same_region(a, b):
    if iou(a, b) >= .3:
        return True
    d = np.hypot((a[0]+a[2])/2-(b[0]+b[2])/2, (a[1]+a[3])/2-(b[1]+b[3])/2)
    return d < .5*max(a[2]-a[0], a[3]-a[1], b[2]-b[0], b[3]-b[1])


def round_robin(branch, items):
    by = defaultdict(list)
    for it in items:
        by[it['image_id']].append(it)
    for v in by.values():
        v.sort(key=lambda it: hrank(branch, it['key']))
    order = sorted(by, key=lambda i: hrank(branch, by[i][0]['key']))
    out, r = [], 0
    while any(len(by[i]) > r for i in order):
        out += [by[i][r] for i in order if len(by[i]) > r]
        r += 1
    return out


def hamilton(sizes, n):
    tot = sum(sizes.values()); q = {k: n*v/tot for k, v in sizes.items()}
    a = {k: min(int(q[k]), sizes[k]) for k in sizes}
    for k in sorted(sizes, key=lambda k: (-(q[k]-int(q[k])), k)):
        if sum(a.values()) >= n:
            break
        if a[k] < sizes[k]:
            a[k] += 1
    return a


def main():
    # ---- guards
    lock = json.loads(LOCK.read_text(encoding='utf8'))
    for group in ('protocol', 'inputs'):
        for f, h in lock[group].items():
            assert sha_file(ROOT/f) == h, f'locked file changed: {f}'
    assert not (INT/'ITEM_KEY.csv').exists() and not PKG.exists(), 'items already built (write-once)'
    P = json.loads((ROOT/'configs'/V/'PROTOCOL.json').read_text(encoding='utf8'))

    # ---- inputs
    coco = json.loads((DATA/'coco/val.json').read_text(encoding='utf8'))
    ims = {im['id']: im for im in coco['images']}
    ann = {a['id']: a for a in coco['annotations']}
    gt_by = defaultdict(list)
    for a in coco['annotations']:
        x, y, w, h = a['bbox']; gt_by[a['image_id']].append([x, y, x+w, y+h])
    fp_all = list(csv.DictReader((AUD/'FP_BY_PREDICTION.csv').open(encoding='utf8')))
    fp = [r for r in fp_all if r['seed'] == '2026']
    fp_other = {s: defaultdict(list) for s in ('43', '44')}
    for r in fp_all:
        if r['seed'] in fp_other:
            fp_other[r['seed']][(int(r['image_id']), r['class_id'])].append(json.loads(r['bbox_xyxy']))
    ov = {int(r['annotation_id']): r for r in csv.DictReader((AUD/'SEED_ERROR_OVERLAP.csv').open(encoding='utf8'))}
    held = json.loads((CONT/'thresholds_by_seed.json').read_text(encoding='utf8'))['held_thresholds']
    oper = defaultdict(list)
    for s in ('2026', '43', '44'):
        for line in (CONT/f'seed{s}/predictions.jsonl').open(encoding='utf8'):
            r = json.loads(line); th = held[s][str(r['image_id'])]
            oper[r['image_id']] += [p['bbox_xyxy'] for p in r['predictions'] if p['detector_score'] >= th[p['class_id']]]
    nont = defaultdict(list)
    for r in csv.DictReader((ROOT/'reports/c2_label_lineage_audit_v1/annotation_lineage.csv').open(encoding='utf8')):
        if r['split'] == 'val' and r['target'] == 'False':
            nont[int(r['source_id'])].append(json.loads(r['poly_bbox_raw']))

    def fp_item(r, branch):
        b = json.loads(r['bbox_xyxy'])
        rec = sum(bool(fp_other[s].get((int(r['image_id']), r['class_id']))) and max(iou(b, c) for c in fp_other[s][(int(r['image_id']), r['class_id'])]) >= .5 for s in ('43', '44'))
        return dict(branch=branch, image_id=int(r['image_id']), key=f"{r['image_id']}:{r['prediction_index']}", box=b, src_class=r['label'],
                    src='FP', recurrence='2of2' if rec == 2 else 'lt2', tiny=r['pred_tiny'] == 'True', score_ratio=float(r['score_ratio']),
                    nearest_GT_label=r['nearest_GT_label'], nonTarget_label=r['nonTarget_label'])

    def gt_item(aid, branch):
        a = ann[aid]; x, y, w, h = a['bbox']; o = ov[aid]
        return dict(branch=branch, image_id=a['image_id'], key=str(aid), box=[x, y, x+w, y+h], src_class=o['label'], src='GT',
                    size=o['size'], FN_seeds=int(o['FN_seeds']), primary_seed2026=o['primary_seed2026'])

    kept, log = [], []

    def collide(it):
        for k in kept:
            if k['image_id'] == it['image_id'] and same_region(k['box'], it['box']):
                return k
        return None

    def take(branch, ordered, n):
        got = []
        for it in ordered:
            if len(got) >= n:
                break
            c = collide(it)
            if c:
                log.append(dict(branch=branch, skipped=it['key'], collides_with=f"{c['branch']}:{c['key']}")); continue
            it['uid'] = f'{branch}:{it["key"]}'; kept.append(it); got.append(it)
        return got

    # ---- A' census with region merge
    pool_Ap = [fp_item(r, 'A_prime') for r in fp if r['kind'] == 'UNMATCHED_UNVERIFIED' and r['nonTarget_overlap'] == 'True']
    for it in sorted(pool_Ap, key=lambda it: hrank('A_prime', it['key'])):
        c = collide(it)
        if c and c['branch'] == 'A_prime':
            c.setdefault('members', []).append(it['key']); log.append(dict(branch='A_prime', merged=it['key'], into=c['key'])); continue
        if c:
            log.append(dict(branch='A_prime', skipped=it['key'], collides_with=f"{c['branch']}:{c['key']}")); continue
        it['uid'] = f'A_prime:{it["key"]}'; it['members'] = [it['key']]; kept.append(it)

    # ---- PP
    pool_PP = [fp_item(r, 'PP') for r in fp if r['label'] == 'papule' and r['kind'] == 'OVERLAP_OTHER_CLASS_GT' and r['nearest_GT_label'] in ('pustule', 'closed_comedo')]
    strata = defaultdict(list)
    for it in pool_PP:
        strata[it['nearest_GT_label']].append(it)
    alloc_PP = hamilton({k: len(v) for k, v in strata.items()}, N['PP'])
    for k in sorted(strata):
        take('PP', round_robin(f'PP', strata[k]), alloc_PP[k])

    # ---- B1, B2
    pool_B1 = [a for a, o in ov.items() if o['label'] == 'papule' and o['FN_seeds'] == '3' and o['primary_seed2026'] == 'BELOW_THRESHOLD']
    pool_B2 = [a for a, o in ov.items() if o['size'] == 'lt8px' and o['class_id'] != '4' and o['FN_seeds'] == '3' and a not in set(pool_B1)]
    B1 = take('B1', round_robin('B1', [gt_item(a, 'B1') for a in pool_B1]), N['B1'])
    B2 = take('B2', round_robin('B2', [gt_item(a, 'B2') for a in pool_B2]), N['B2'])

    # ---- F matched 1:1
    tp = [gt_item(a, 'F') for a, o in ov.items() if o['primary_seed2026'] == 'TP']
    used, F, short = set(), [], []
    for b in B1+B2:
        done = False
        for dist in range(len(SIZES)):
            sz = [s for s in SIZES if abs(SIZES.index(s)-SIZES.index(b['size'])) == dist]
            cand = [t for t in tp if t['key'] not in used and t['src_class'] == b['src_class'] and t['size'] in sz]
            cand.sort(key=lambda t: (t['image_id'] != b['image_id'], hrank('F', t['key'])))
            for t in cand:
                c = collide(t)
                if c:
                    log.append(dict(branch='F', skipped=t['key'], collides_with=f"{c['branch']}:{c['key']}")); continue
                t = dict(t, uid=f"F:{t['key']}", matched_to=b['uid'], match=('exact' if dist == 0 else f'size_bin_distance_{dist}') + ('_same_image' if t['image_id'] == b['image_id'] else '_other_image'))
                kept.append(t); F.append(t); used.add(t['key']); done = True; break
            if done:
                break
        if not done:
            short.append(b['uid'])

    # ---- A stratified class x recurrence
    pool_A = [fp_item(r, 'A') for r in fp if r['kind'] == 'UNMATCHED_UNVERIFIED' and r['nonTarget_overlap'] == 'False']
    strata = defaultdict(list)
    for it in pool_A:
        strata[f"{it['src_class']}|{it['recurrence']}"].append(it)
    alloc_A = hamilton({k: len(v) for k, v in strata.items()}, N['A'])
    A = []
    for k in sorted(strata):
        A += take('A', round_robin('A', strata[k]), alloc_A[k])

    # ---- C placebo paired with A
    hull = {}
    for iid, bs in gt_by.items():
        pts = np.array([[(b[0]+b[2])/2, (b[1]+b[3])/2] for b in bs], np.float32)
        hull[iid] = cv2.convexHull(pts)
    C, missing = [], []
    for a in A:
        iid = a['image_id']; W, H = ims[iid]['width'], ims[iid]['height']
        x0, y0, x1, y1 = a['box']; w, h = x1-x0, y1-y0; got = None
        for m in (4, 6, 8, 10, 12):
            d = m*max(w, h, 10.)
            dirs = sorted([('E', d, 0), ('W', -d, 0), ('S', 0, d), ('N', 0, -d)], key=lambda t: hrank('C', f"{a['key']}|{t[0]}"))
            for name, dx, dy in dirs:
                b = [x0+dx, y0+dy, x1+dx, y1+dy]
                ok = (b[0] >= 0 and b[1] >= 0 and b[2] <= W and b[3] <= H
                      and all(iou(b, g) < .1 and inside(b, g) < .5 for g in gt_by[iid])
                      and all(iou(b, o) < .1 for o in oper[iid])
                      and all(iou(b, n) < .1 and inside(b, n) < .8 for n in nont[iid])
                      and cv2.pointPolygonTest(hull[iid], ((b[0]+b[2])/2, (b[1]+b[3])/2), False) >= 0)
                if ok:
                    it = dict(branch='C_placebo', image_id=iid, key=f"{a['key']}|{name}{m}", box=b, src='placebo', paired_A=a['uid'], shift=f'{name}x{m}')
                    c = collide(it)
                    if c:
                        log.append(dict(branch='C_placebo', skipped=it['key'], collides_with=f"{c['branch']}:{c['key']}")); continue
                    got = it; break
            if got:
                break
        if got:
            got['uid'] = f"C_placebo:{got['key']}"; kept.append(got); C.append(got)
        else:
            missing.append(a['uid'])

    # ---- QA: no two kept items in the same region
    for i, a in enumerate(kept):
        for b in kept[i+1:]:
            assert not (a['image_id'] == b['image_id'] and same_region(a['box'], b['box'])), (a['uid'], b['uid'])

    # ---- order + repeats
    uniq = list(kept); rng = random.Random(2026); rng.shuffle(uniq)
    nrep = round(.10*len(uniq))
    reps = sorted(uniq, key=lambda it: hrank('R', it['uid']))[:nrep]
    seq = [dict(it=u, repeat=False) for u in uniq]; r2 = random.Random(2027)
    for u in reps:
        i = next(j for j, s in enumerate(seq) if s['it'] is u and not s['repeat'])
        seq.insert(min(i+100+r2.randint(0, 40), len(seq)), dict(it=u, repeat=True))
    pos = {}
    for j, s in enumerate(seq):
        s['code'] = f'MU-{j+1:03d}'
        if not s['repeat']:
            pos[s['it']['uid']] = j
    rep_gaps = [j-pos[s['it']['uid']] for j, s in enumerate(seq) if s['repeat']]

    # ---- render
    if INT.exists():
        assert not any(INT.iterdir()), 'internal/ not empty'
    (PKG/'anh').mkdir(parents=True); (PKG/'toan_canh').mkdir(); INT.mkdir(exist_ok=True)
    ovname = {iid: hashlib.sha256(f'c3lr|ov|{iid}'.encode()).hexdigest()[:12]+'.jpg' for iid in ims}
    marker_qa, items_js, key_rows = [], [], []
    by_img = defaultdict(list)
    for s in seq:
        by_img[s['it']['image_id']].append(s)

    def window(cx, cy, side, W, H):
        side = min(side, W, H)
        a = min(max(0, cx-side/2), W-side); b = min(max(0, cy-side/2), H-side)
        return a, b, side

    def pane(img, cx, cy, sq, side, full):
        H, W = img.shape[:2]; a, b, side = window(cx, cy, side, W, H)
        ia, ib, ic, id_ = int(round(a)), int(round(b)), int(round(a+side)), int(round(b+side))
        sub = img[ib:id_, ia:ic]; s = PANE/max(sub.shape[:2])
        sub = cv2.resize(sub, (PANE, PANE), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_NEAREST)
        sx, sy = PANE/(ic-ia), PANE/(id_-ib)
        p0 = (int(round((cx-sq/2-ia)*sx))-3, int(round((cy-sq/2-ib)*sy))-3); p1 = (int(round((cx+sq/2-ia)*sx))+3, int(round((cy+sq/2-ib)*sy))+3)
        if full:
            cv2.rectangle(sub, p0, p1, CYAN, 2)
        else:
            L = max(6, (p1[0]-p0[0])//4)
            for (x, y, dx, dy) in [(p0[0], p0[1], 1, 1), (p1[0], p0[1], -1, 1), (p0[0], p1[1], 1, -1), (p1[0], p1[1], -1, -1)]:
                cv2.line(sub, (x, y), (x+dx*L, y), CYAN, 2); cv2.line(sub, (x, y), (x, y+dy*L), CYAN, 2)
        return sub, (p0, p1)

    rendered = {}
    for iid in sorted(by_img):
        img = cv2.imread(str(DATA/ims[iid]['file_name']), cv2.IMREAD_COLOR); H, W = img.shape[:2]
        assert (W, H) == (ims[iid]['width'], ims[iid]['height'])
        sc = OVL/max(W, H)
        cv2.imwrite(str(PKG/'toan_canh'/ovname[iid]), cv2.resize(img, (round(W*sc), round(H*sc)), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 85])
        for s in by_img[iid]:
            it = s['it']; x0, y0, x1, y1 = it['box']; cx, cy = (x0+x1)/2, (y0+y1)/2; sq = max(x1-x0, y1-y0)
            if it['uid'] not in rendered:
                ctx, exp = pane(img, cx, cy, sq, max(6*sq, 256), True); det, _ = pane(img, cx, cy, sq, max(2.5*sq, 48), False)
                tile = np.full((PANE, 2*PANE+GAP, 3), 255, np.uint8); tile[:, :PANE] = ctx; tile[:, PANE+GAP:] = det
                rendered[it['uid']] = (tile, exp)
            tile, exp = rendered[it['uid']]
            cv2.imwrite(str(PKG/'anh'/f"{s['code']}.jpg"), tile, [cv2.IMWRITE_JPEG_QUALITY, 92])
            # QA: detect drawn cyan square in the context pane of the written file
            back = cv2.imread(str(PKG/'anh'/f"{s['code']}.jpg"))[:, :PANE].astype(int)
            m = (back[:, :, 0] > 190) & (back[:, :, 1] > 170) & (back[:, :, 2] < 90)
            ys, xs = np.nonzero(m)
            det_box = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] if len(xs) else None
            expd = [exp[0][0]-1, exp[0][1]-1, exp[1][0]+1, exp[1][1]+1]
            err = None if det_box is None else max(abs(a-b) for a, b in zip(det_box, [max(0, expd[0]), max(0, expd[1]), min(PANE-1, expd[2]), min(PANE-1, expd[3])]))
            marker_qa.append(dict(code=s['code'], uid=it['uid'], detected=det_box, expected=expd, max_err_px=err))
            items_js.append(dict(item=s['code'], img=f"anh/{s['code']}.jpg", ov=f"toan_canh/{ovname[iid]}",
                                 mk=[round(cx/W, 5), round(cy/H, 5), round(sq/W, 5), round(sq/H, 5)]))
            key_rows.append(dict(code=s['code'], position=int(s['code'][3:]), uid=it['uid'], branch=it['branch'], repeat=s['repeat'], image_id=iid, key=it['key'],
                                 box_xyxy=json.dumps([round(v, 2) for v in it['box']]), src=it['src'], src_class=it.get('src_class', ''),
                                 recurrence=it.get('recurrence', ''), size=it.get('size', ''), tiny=it.get('tiny', ''), nearest_GT_label=it.get('nearest_GT_label', ''),
                                 nonTarget_label=it.get('nonTarget_label', ''), members=';'.join(it.get('members', [])), matched_to=it.get('matched_to', ''),
                                 match=it.get('match', ''), paired_A=it.get('paired_A', ''), shift=it.get('shift', ''), VAL38=iid not in (155, 86)))
    items_js.sort(key=lambda d: d['item'])
    key_rows.sort(key=lambda d: d['position'])

    # ---- reviewer package data (no branch/class/score/ids)
    cols = ['item', 'reviewer_id', 'reviewed_at', 'K1_presence', 'K2_class', 'K3_second_class', 'comment']
    (PKG/'items.js').write_text('window.ITEMS = '+json.dumps(items_js, separators=(',', ':'))+';\nwindow.FORM_COLUMNS = '+json.dumps(cols)
                                + ';\nwindow.CLASSES8 = '+json.dumps(LABELS)+';\n', encoding='utf8')
    with open(INT/'ITEM_KEY.csv', 'w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, list(key_rows[0])); w.writeheader(); w.writerows(key_rows)

    # ---- QA summary
    js = (PKG/'items.js').read_text(encoding='utf8')
    assert all(set(d) == {'item', 'img', 'ov', 'mk'} for d in items_js)
    leak = [w_ for w_ in ['A_prime', 'placebo', 'branch', 'score', 'B1', 'B2', 'PP', 'annotation', 'image_id'] if w_ in js.split('window.CLASSES8')[0]]
    errs = [q['max_err_px'] for q in marker_qa]
    qa = dict(items_js_keys_only=['item', 'img', 'ov', 'mk'], forbidden_tokens_in_items_js=leak,
              marker_detected_all=all(e is not None for e in errs), marker_max_err_px=max(e for e in errs if e is not None),
              marker_items_err_gt2px=[q for q in marker_qa if q['max_err_px'] is None or q['max_err_px'] > 2],
              same_region_pairs_among_unique=0, placebo_missing=missing, F_shortfall=short,
              repeat_gaps=dict(min=min(rep_gaps), max=max(rep_gaps), lt100=sum(g < 100 for g in rep_gaps)))
    assert not leak, leak
    cnt = Counter(it['branch'] for it in kept)
    summary = dict(at=time.strftime('%Y-%m-%dT%H:%M:%S'), status='NOT_RUN', protocol_sha256=lock['protocol'],
                   pools=dict(A_prime_predictions=len(pool_Ap), PP=len(pool_PP), B1=len(pool_B1), B2=len(pool_B2), F_TP=len(tp), A=len(pool_A)),
                   allocation=dict(PP=alloc_PP, A=alloc_A),
                   unique_items_by_branch=dict(cnt), unique_items=len(kept), repeats=nrep, items_per_reviewer=len(seq),
                   A_prime_regions=cnt['A_prime'], A_prime_merged_predictions=sum(len(it['members'])-1 for it in kept if it['branch'] == 'A_prime'),
                   F_match_types=dict(Counter(f_['match'] for f_ in F)), placebo_missing=len(missing), F_shortfall=len(short),
                   skipped_duplicates=dict(Counter(l_['branch'] for l_ in log if 'skipped' in l_)),
                   A_strata_kept=dict(Counter(f"{it['src_class']}|{it['recurrence']}" for it in A)), A_tiny_kept=sum(it['tiny'] for it in A),
                   B2_class_mix=dict(Counter(it['src_class'] for it in B2)), B1_size_mix=dict(Counter(it['size'] for it in B1)),
                   images_used=len(by_img), items_on_VAL38_drop_images=sum(1 for it in kept if it['image_id'] in (155, 86)),
                   time_estimate_hours={k: round(len(seq)*v/3600, 2) for k, v in P['time_estimate']['seconds_per_item'].items()},
                   cpu_wall_seconds=round(time.perf_counter()-T0, 1))
    (INT/'SELECTION_LOG.json').write_text(json.dumps(log, indent=1), encoding='utf8')
    (INT/'MARKER_QA.json').write_text(json.dumps(marker_qa, indent=0), encoding='utf8')
    (RF/'QA.json').write_text(json.dumps(qa, indent=1, ensure_ascii=False), encoding='utf8')
    (RF/'BUILD_SUMMARY.json').write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding='utf8')
    print(json.dumps(summary, indent=1, ensure_ascii=False)); print(json.dumps({k: v for k, v in qa.items() if k != 'marker_items_err_gt2px'}, indent=1), len(qa['marker_items_err_gt2px']))


if __name__ == '__main__':
    main()
