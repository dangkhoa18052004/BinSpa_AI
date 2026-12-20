"""Step 4: lineage panels (author polygon, polygon min/max, canonical box, training-view box) with context and detail panes.
python -m scripts.c2_label_lineage_audit_v1.panels
Outputs: panel/*.jpg, panel/panel_index.json"""
import csv
import pickle
from collections import defaultdict

import cv2
import numpy as np

from .common import *
from scripts.skin_multicondition_v1.recall_recovery import read_bgr

PANE = 380
HEAD = 44
PER_ROW = 2
ROWS = 4
ABBR = dict(closed_comedo='CC', open_comedo='OC', papule='PA', pustule='PU', nodule='NO', melasma='ME', atrophic_scar='AS', hypertrophic_scar='HS', nevus='nevus', other='other')
FLAGS = ['F_elongated', 'F_lowfill', 'F_lowsolidity', 'F_large_rel', 'F_large_abs', 'F_invalid']
C_POLY, C_PBOX, C_CAN, C_VIEW, C_OTHER, C_NT, C_FP = (0, 230, 0), (0, 255, 255), (255, 0, 255), (255, 255, 0), (235, 235, 235), (0, 140, 255), (40, 40, 255)


def dashed_rect(img, p1, p2, color, th=1, dash=6, gap=4):
    x1, y1 = p1
    x2, y2 = p2
    for (a, b) in [((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))]:
        L = max(abs(b[0]-a[0]), abs(b[1]-a[1]))
        if L == 0:
            continue
        for s in range(0, int(L), dash+gap):
            e = min(s+dash, L)
            pa = (int(round(a[0]+(b[0]-a[0])*s/L)), int(round(a[1]+(b[1]-a[1])*s/L)))
            pb = (int(round(a[0]+(b[0]-a[0])*e/L)), int(round(a[1]+(b[1]-a[1])*e/L)))
            cv2.line(img, pa, pb, color, th, cv2.LINE_AA)


def window(box, W, H, mult, minside):
    cx, cy = (box[0]+box[2])/2, (box[1]+box[3])/2
    side = max(mult*max(box[2]-box[0], box[3]-box[1]), minside)
    side = min(side, max(W, H))
    x0 = int(np.clip(cx-side/2, 0, max(W-side, 0)))
    y0 = int(np.clip(cy-side/2, 0, max(H-side, 0)))
    return x0, y0, int(min(x0+side, W)), int(min(y0+side, H))


def render_pane(img, win, case, others, detail):
    x0, y0, x1, y1 = win
    crop = img[y0:y1, x0:x1]
    s = PANE/max(crop.shape[:2])
    interp = cv2.INTER_NEAREST if s > 2 else (cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    out = cv2.resize(crop, (max(1, int(round(crop.shape[1]*s))), max(1, int(round(crop.shape[0]*s)))), interpolation=interp)
    canvas = np.full((PANE, PANE, 3), 30, np.uint8)
    canvas[:out.shape[0], :out.shape[1]] = out
    T = lambda pts: (np.asarray(pts, float)-[x0, y0])*s
    th = 1 if detail else 1
    for o in others:
        if o['target']:
            b = T(np.reshape(o['clip'], (2, 2)))
            cv2.rectangle(canvas, tuple(np.round(b[0]).astype(int)), tuple(np.round(b[1]).astype(int)), C_OTHER, 1)
        else:
            cv2.polylines(canvas, [np.round(T(o['points'])).astype(np.int32)], True, C_NT, 1, cv2.LINE_AA)
            p = np.round(T(o['points'])).astype(int).min(0)
            cv2.putText(canvas, ABBR[o['label']], (int(p[0]), int(max(p[1]-2, 9))), cv2.FONT_HERSHEY_SIMPLEX, .32, C_NT, 1, cv2.LINE_AA)
    if case.get('points') is not None:
        cv2.polylines(canvas, [np.round(T(case['points'])).astype(np.int32)], True, C_POLY, 2 if detail else 1, cv2.LINE_AA)
        r = T(np.reshape(case['raw'], (2, 2)))
        c = T(np.reshape(case['clip'], (2, 2)))
        cv2.rectangle(canvas, tuple(np.floor(c[0]).astype(int)-1), tuple(np.ceil(c[1]).astype(int)+1), C_CAN, 1)
        dashed_rect(canvas, tuple(np.round(r[0]).astype(int)-3), tuple(np.round(r[1]).astype(int)+3), C_PBOX, 1)
        if case.get('view_box') is not None:
            v = T(np.reshape(case['view_box'], (2, 2)))
            dashed_rect(canvas, tuple(np.round(v[0]).astype(int)-5), tuple(np.round(v[1]).astype(int)+5), C_VIEW, 1, 2, 3)
    if case.get('fp_box') is not None:
        f = T(np.reshape(case['fp_box'], (2, 2)))
        cv2.rectangle(canvas, tuple(np.round(f[0]).astype(int)), tuple(np.round(f[1]).astype(int)), C_FP, 2)
    cv2.putText(canvas, f"{'detail' if detail else 'context'} {x1-x0}x{y1-y0}px x{s:.2f}", (4, PANE-6), cv2.FONT_HERSHEY_SIMPLEX, .38, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def legend(width):
    bar = np.full((34, width, 3), 15, np.uint8)
    items = [('author polygon', C_POLY), ('polygon min/max (dash)', C_PBOX), ('canonical box', C_CAN), ('train-view box mapped back (dot)', C_VIEW),
             ('other target GT', C_OTHER), ('nevus/other polygon', C_NT), ('FP box', C_FP)]
    x = 6
    for t, c in items:
        cv2.rectangle(bar, (x, 10), (x+16, 24), c, 2)
        cv2.putText(bar, t, (x+22, 22), cv2.FONT_HERSHEY_SIMPLEX, .42, (255, 255, 255), 1, cv2.LINE_AA)
        x += 30+int(9.2*len(t))
    return bar


def main():
    assert_protocol_locked()
    with cpu_session('panels'):
        run()


def run():
    F = pickle.load(open(RF/'_flags.pkl', 'rb'))
    rows, geom, med = F['rows'], F['geom'], F['med']
    by_aid = {r['annotation_id']: r for r in rows}
    by_img = defaultdict(list)
    for r in rows:
        by_img[r['source_id']].append(dict(aid=r['annotation_id'], target=r['target'], label=r['source_label'], clip=geom[r['annotation_id']]['clip'], points=geom[r['annotation_id']]['points']))

    def ann_case(aid, group, extra=''):
        r = by_aid[aid]
        g = geom[aid]
        vb = None
        if r['split'] == 'train' and r.get('B_tile_example'):
            pass
        fl = ','.join(k[2:] for k in FLAGS if r[k])
        status = ''
        if r['split'] == 'val':
            status = 'C2 TP' if r.get('C2_2026_TP') else f"C2 FN {r.get('C2_primary_error', '')[:3]}"
        elif 'train_TP' in r:
            status = f"B0-train {'TP' if r['train_TP'] else ('hit<thr' if r['train_raw_hit'] else 'no-hit')}"
        cap1 = f"{group} ann {aid} img {r['source_id']} {r['split']} | src '{r['source_label']}' -> cls {r['mapped_class_id']} | {status} {extra}"
        cap2 = (f"poly {r['n_vertices']}v fill {r['fill'] if r['fill'] is None else round(r['fill'], 2)} sol {r['solidity'] if r['solidity'] is None else round(r['solidity'], 2)} | "
                f"box {r['w']:.0f}x{r['h']:.0f}px asp {r['aspect']:.1f} | 1280full {r['side_1280_full']:.1f}px | dev {max(r['dev_manifest_bbox'], r.get('dev_coco') or 0, r.get('dev_yolo') or 0):.0e} | {fl or '-'}")
        return dict(case_id=f'{group}-{aid}', group=group, annotation_id=aid, image_id=r['source_id'], points=g['points'], raw=g['raw'], clip=g['clip'],
                    view_box=view_box(r), box=g['clip'], cap=[cap1, cap2])

    def view_box(r):
        ex = r.get('B_tile_example')
        if not ex:
            return None
        rid, _ = ex
        man = rr_rows.get(rid)
        if man is None:
            return None
        a = next(a for a in man['annotations'] if a['annotation_id'] == r['annotation_id'])
        x0, y0 = man['window'][:2]
        tb = a['tile_box']
        return [tb[0]+x0, tb[1]+y0, tb[2]+x0, tb[3]+y0]

    rr_rows = {r['id']: r for r in read_jsonl(RR/'manifest.jsonl')}
    groups = []
    # ---- validation, all nodule / hypertrophic
    for lab, gname in [('nodule', 'VN'), ('hypertrophic_scar', 'VH')]:
        ids = sorted((r['annotation_id'] for r in rows if r['split'] == 'val' and r['source_label'] == lab), key=lambda a: (by_aid[a]['source_id'], a))
        groups.append((gname, [ann_case(a, gname) for a in ids]))
    # ---- prior flagged cases (annotations not already in VN/VH, and FP cases)
    tc = list(csv.DictReader((RF/'targeted_cases.csv').open(encoding='utf-8')))
    fps = {(f['image_id'], f['top500_rank']): f for f in csv.DictReader((RF/'fp_vs_dropped.csv').open(encoding='utf-8')) if f['system'] == 'C2_2026'}
    pr = []
    for t in tc:
        if t.get('annotation_id') and by_aid[int(t['annotation_id'])]['source_label'] not in ('nodule', 'hypertrophic_scar'):
            pr.append(ann_case(int(t['annotation_id']), 'VP', f"prior {t['case_id']}"))
        elif t.get('pred_key'):
            iid, rank = t['pred_key'].split('|')
            f = fps[(iid, rank)]
            pr.append(fp_case(f, 'VP', f"prior {t['case_id']}"))
    groups.append(('VP', pr))
    # ---- FP over non-target author shapes (sample per protocol)
    nt = [f for f in fps.values() if f['category'] != 'none']
    order = sorted(nt, key=lambda f: h(f"{f['image_id']}|{f['top500_rank']}"))
    byc = defaultdict(list)
    for f in order:
        byc[f['label']].append(f)
    sel = []
    while len(sel) < 16 and any(byc.values()):
        for k in sorted(byc):
            if byc[k] and len(sel) < 16:
                sel.append(byc[k].pop(0))
    groups.append(('VF', [fp_case(f, 'VF') for f in sel]))
    # ---- train random + extremes
    for lab, gname in [('nodule', 'TN'), ('hypertrophic_scar', 'TH')]:
        tr = [r for r in rows if r['split'] == 'train' and r['source_label'] == lab]
        o = sorted(tr, key=lambda r: h(r['annotation_id']))
        per = defaultdict(list)
        for r in o:
            per[r['source_id']].append(r)
        img_order = sorted(per, key=lambda i: h(per[i][0]['annotation_id']))
        rnd = []
        while len(rnd) < 16:
            for i in img_order:
                if per[i] and len(rnd) < 16:
                    rnd.append(per[i].pop(0)['annotation_id'])
        chosen = set(rnd)
        ext = []
        for key, rev, tag in [('aspect', True, 'ext-aspect'), ('area', True, 'ext-area'), ('fill', False, 'ext-fill')]:
            cand = sorted([r for r in tr if r[key] is not None and (key != 'fill' or r['polygon_valid'])], key=lambda r: r[key], reverse=rev)
            k = 0
            for r in cand:
                if k == 6:
                    break
                if r['annotation_id'] in chosen:
                    continue
                chosen.add(r['annotation_id'])
                ext.append((r['annotation_id'], tag))
                k += 1
        groups.append((gname+'r', [ann_case(a, gname+'r', 'random') for a in rnd]))
        groups.append((gname+'x', [ann_case(a, gname+'x', t) for a, t in ext]))
    PANEL.mkdir(parents=True, exist_ok=True)
    index = []
    cache = {}

    def img_of(i):
        if i not in cache:
            cache.clear()
            cache[i] = read_bgr(AUTHOR/'images'/f'{i}.jpg')
        return cache[i]
    for gname, cases in groups:
        for si in range(0, len(cases), PER_ROW*ROWS):
            chunk = cases[si:si+PER_ROW*ROWS]
            Wsheet = PER_ROW*2*PANE+(PER_ROW-1)*12
            sheet = [legend(Wsheet)]
            for ri in range(0, len(chunk), PER_ROW):
                row_imgs = []
                for c in chunk[ri:ri+PER_ROW]:
                    img = img_of(c['image_id'])
                    H, W = img.shape[:2]
                    others = [o for o in by_img[c['image_id']] if o['aid'] != c.get('annotation_id')]
                    ctx = render_pane(img, window(c['box'], W, H, 4, 240), c, others, False)
                    det = render_pane(img, window(c['box'], W, H, 1.6, 40), c, others, True)
                    head = np.full((HEAD, 2*PANE, 3), 0, np.uint8)
                    for li, t in enumerate(c['cap']):
                        cv2.putText(head, t[:118], (4, 17+li*20), cv2.FONT_HERSHEY_SIMPLEX, .40, (255, 255, 255), 1, cv2.LINE_AA)
                    row_imgs.append(np.vstack([head, np.hstack([ctx, det])]))
                while len(row_imgs) < PER_ROW:
                    row_imgs.append(np.zeros_like(row_imgs[0]))
                sep = np.full((row_imgs[0].shape[0], 12, 3), 60, np.uint8)
                line = row_imgs[0]
                for x in row_imgs[1:]:
                    line = np.hstack([line, sep, x])
                sheet.append(line)
                sheet.append(np.full((8, Wsheet, 3), 60, np.uint8))
            name = f"{gname}_{si//(PER_ROW*ROWS)+1:02d}.jpg"
            cv2.imwrite(str(PANEL/name), np.vstack(sheet), [cv2.IMWRITE_JPEG_QUALITY, 90])
            for pos, c in enumerate(chunk):
                index.append(dict(sheet=name, position=pos, case_id=c['case_id'], group=gname, annotation_id=c.get('annotation_id'), image_id=c['image_id'],
                                  pred_key=c.get('pred_key'), caption=c['cap']))
    # ---- near-duplicate pairs, full frames side by side
    for a, b in [(155, 256), (86, 68)]:
        panes = []
        for i in (a, b):
            img = read_bgr(AUTHOR/'images'/f'{i}.jpg')
            H, W = img.shape[:2]
            s = 760/max(H, W)
            out = cv2.resize(img, (int(W*s), int(H*s)), interpolation=cv2.INTER_AREA)
            for o in by_img[i]:
                if o['label'] in ('nodule', 'hypertrophic_scar'):
                    cv2.polylines(out, [np.round(np.asarray(o['points'])*s).astype(np.int32)], True, C_POLY if o['label'] == 'nodule' else C_CAN, 2, cv2.LINE_AA)
            cv2.putText(out, f"img {i} {by_aid[by_img[i][0]['aid']]['split']} {by_aid[by_img[i][0]['aid']]['group_id']} (green=nodule, magenta=hypertrophic)", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 2, cv2.LINE_AA)
            canvas = np.full((760, 760, 3), 30, np.uint8)
            canvas[:out.shape[0], :out.shape[1]] = out
            panes.append(canvas)
        name = f'ND_{a}_{b}.jpg'
        cv2.imwrite(str(PANEL/name), np.hstack([panes[0], np.full((760, 12, 3), 60, np.uint8), panes[1]]), [cv2.IMWRITE_JPEG_QUALITY, 90])
        index.append(dict(sheet=name, position=0, case_id=f'ND-{a}-{b}', group='ND', image_id=[a, b]))
    write_json(PANEL/'panel_index.json', dict(at=now(), sheets=sorted({i['sheet'] for i in index}), cases=index,
                                              groups={g: len(c) for g, c in groups}, render=dict(pane=PANE, context='max(4 x long side, 240) px', detail='max(1.6 x long side, 40) px'),
                                              selection='protocol samples_and_panels; train random = sha256(c2lla|annotation_id) round-robin over parent images; extremes by aspect, area, fill'))
    print({g: len(c) for g, c in groups}, len({i['sheet'] for i in index}), 'sheets')


def fp_case(f, group, extra=''):
    box = json.loads(f['bbox_xyxy'])
    nt = f"{f['nonTarget_label']} {f['nonTarget_annotation_id']} IoU {float(f['max_IoU_nonTarget']):.2f} in {float(f['max_inside_fraction_nonTarget']):.2f}" if f['nonTarget_annotation_id'] else 'no nevus/other overlap'
    return dict(case_id=f"{group}-{f['image_id']}|{f['top500_rank']}", group=group, pred_key=f"{f['image_id']}|{f['top500_rank']}", image_id=int(f['image_id']),
                points=None, fp_box=box, box=box,
                cap=[f"{group} FP C2_2026 img {f['image_id']} rank {f['top500_rank']} | pred '{f['label']}' | {f['kind']} {extra}",
                     f"box {box[2]-box[0]:.0f}x{box[3]-box[1]:.0f}px | {nt} | recur other seeds {f['recurrence_count_other_seeds']} B0 {f['recurs_in_B0_FP']}"])


if __name__ == '__main__':
    main()
