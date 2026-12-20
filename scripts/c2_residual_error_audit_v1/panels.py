"""Step 4: deterministic panels (protocol 'panels'): selection by sha256 order, round-robin over groups, no score/severity choice.
python -m scripts.c2_residual_error_audit_v1.panels"""
import csv
import json
from collections import defaultdict
import cv2
import numpy as np
from .common import *
from .trace import PRIMARY

PANEL = RF/'panel'
GREEN, WHITE, YELLOW, MAGENTA, CYAN, RED = (0, 220, 0), (255, 255, 255), (0, 230, 255), (255, 0, 255), (255, 255, 0), (0, 0, 255)
FPK = ['no_gt_overlap_recur_both_seeds', 'no_gt_overlap_other', 'wrong_class', 'localization_same_class', 'duplicate', 'localization_other_class']
COLS, PER_SHEET, TW, CW, CAP = 3, 12, 225, 300, 58


def load_csv(p):
    return list(csv.DictReader(open(p, encoding='utf8')))


def ordered(rows, key):
    """round-robin over groups (sorted by name); within a group ascending sha256 of the key"""
    by = defaultdict(list)
    for r in rows:
        by[r['group_id']].append(r)
    for g in by:
        by[g].sort(key=lambda r: h(key(r)))
    out, i = [], 0
    gs = sorted(by)
    while any(by[g] for g in gs):
        g = gs[i % len(gs)]
        if by[g]:
            out.append(by[g].pop(0))
        i += 1
    return out


def select(rows, stratum, order, per, total, key):
    strata = {s: ordered([r for r in rows if stratum(r) == s], key)[:per] for s in order}
    out, i = [], 0
    while len(out) < total and any(strata.values()):
        s = order[i % len(order)]
        if strata[s]:
            out.append(strata[s].pop(0))
        i += 1
    return out


def operating(recs, held, iid):
    t = held[iid]
    return [p for p in recs[iid]['predictions'] if p['detector_score'] >= t[p['class_id']]]


def box_draw(img, b, x0, y0, s, color, th=1, text=None):
    p = [int(round((b[0]-x0)*s)), int(round((b[1]-y0)*s)), int(round((b[2]-x0)*s)), int(round((b[3]-y0)*s))]
    cv2.rectangle(img, (p[0], p[1]), (p[2], p[3]), color, th)
    if text:
        cv2.putText(img, text, (max(p[0], 0), max(p[1]-3, 9)), cv2.FONT_HERSHEY_SIMPLEX, .36, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, text, (max(p[0], 0), max(p[1]-3, 9)), cv2.FONT_HERSHEY_SIMPLEX, .36, color, 1, cv2.LINE_AA)


def cell(case, img, gts, ops, cache_thumb):
    H, W = img.shape[:2]
    tb = case['target_box']
    cx, cy = (tb[0]+tb[2])/2, (tb[1]+tb[3])/2
    S = float(np.clip(5*max(tb[2]-tb[0], tb[3]-tb[1]), 120, 1600))
    x0, y0 = int(np.clip(cx-S/2, 0, max(W-S, 0))), int(np.clip(cy-S/2, 0, max(H-S, 0)))
    x1, y1 = int(min(x0+S, W)), int(min(y0+S, H))
    crop = cv2.resize(img[y0:y1, x0:x1], (CW, CW), interpolation=cv2.INTER_CUBIC if S < CW else cv2.INTER_AREA)
    s = CW/(x1-x0)
    inside = lambda b: b[2] > x0 and b[0] < x1 and b[3] > y0 and b[1] < y1
    for g in gts:
        if inside(g['box']) and g['id'] != case.get('gt_id'):
            box_draw(crop, g['box'], x0, y0, s, WHITE, 1)
    near = sorted([p for p in ops if inside(p['bbox_xyxy'])], key=lambda p: np.hypot((p['bbox_xyxy'][0]+p['bbox_xyxy'][2])/2-cx, (p['bbox_xyxy'][1]+p['bbox_xyxy'][3])/2-cy))
    for n, p in enumerate(near):
        col = YELLOW if p['class_id'] == case['class_id'] else MAGENTA
        txt = f"{LABELS[p['class_id']][:5]} {p['detector_score']:.2f}" if n < 3 else None
        box_draw(crop, p['bbox_xyxy'], x0, y0, s, col, 1, txt)
    if case.get('gt_id') is not None:
        box_draw(crop, tb, x0, y0, s, GREEN, 2)
    else:
        box_draw(crop, tb, x0, y0, s, RED, 2)
    if case.get('ref_box'):
        box_draw(crop, case['ref_box'], x0, y0, s, CYAN, 1, case.get('ref_text'))
    th = cache_thumb
    ts = th.shape[0]/H
    thumb = th.copy()
    cv2.rectangle(thumb, (int(x0*ts), int(y0*ts)), (max(int(x1*ts), int(x0*ts)+3), max(int(y1*ts), int(y0*ts)+3)), RED, 2)
    thumb = cv2.resize(thumb, (TW, CW))
    c = np.full((CW+CAP, TW+CW, 3), 255, np.uint8)
    c[:CW, :TW] = thumb
    c[:CW, TW:] = crop
    for k, line in enumerate(case['caption'][:4]):
        cv2.putText(c, line[:78], (3, CW+13+k*14), cv2.FONT_HERSHEY_SIMPLEX, .37, (0, 0, 0), 1, cv2.LINE_AA)
    return c


def sheet(cases, title, path, images, gts, ops):
    rows = (len(cases)+COLS-1)//COLS
    cw, ch = TW+CW, CW+CAP
    out = np.full((40+rows*(ch+6), COLS*(cw+6), 3), 235, np.uint8)
    cv2.putText(out, title, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(out, 'green=target GT  white=other GT  yellow=same-class operating box  magenta=other-class operating box  cyan=reference box (best hit / near / other-class)  red=FP box',
                (6, 33), cv2.FONT_HERSHEY_SIMPLEX, .38, (0, 0, 0), 1, cv2.LINE_AA)
    thumbs = {}
    for n, c in enumerate(cases):
        iid = c['image_id']
        if iid not in thumbs:
            im = images[iid]
            thumbs[iid] = cv2.resize(im, (int(im.shape[1]*300/im.shape[0]), 300), interpolation=cv2.INTER_AREA)
        e = cell(c, images[iid], gts[iid], ops[iid], thumbs[iid])
        r, q = divmod(n, COLS)
        out[40+r*(ch+6):40+r*(ch+6)+ch, q*(cw+6):q*(cw+6)+cw] = e
        cv2.putText(out, c['case_id'], (q*(cw+6)+4, 40+r*(ch+6)+14), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(path), out, [cv2.IMWRITE_JPEG_QUALITY, 92])


def f(x):
    return None if x in ('', None, 'None') else float(x)


def fn_case(r, panel, n):
    b = [float(r['gt_w']), float(r['gt_h'])]
    rb = json.loads(r['ref_box_xyxy']) if r['ref_box_xyxy'] not in ('', 'None') else None
    tps = ''.join('1' if r[f'TP_{s}'] == 'True' else '0' for s in ['B0', 'C2_43', 'C2_44'])
    return dict(case_id=f'{panel}-{n:02}', kind='FN', annotation_id=int(r['annotation_id']), gt_id=int(r['annotation_id']), image_id=int(r['image_id']), group_id=r['group_id'],
                class_id=LABELS.index(r['label']), label=r['label'], primary_error=r['primary_error'],
                ref_box=rb, ref_text=f"{r['ref_box_class'][:5]} {float(r['ref_box_score']):.3f}" if rb else None,
                caption=[f"ann {r['annotation_id']} img {r['image_id']} {r['group_id'][-2:]} | {r['label']} {r['size_bin']} {b[0]:.0f}x{b[1]:.0f}px",
                         f"{r['primary_error']} | thr {float(r['fold_threshold']):.3f} | stage {r['removal_stage']}",
                         f"hit s={f(r['best_same_class_score']) or 0:.3f} maxIoU={float(r['best_same_class_IoU']):.2f} view={r['source_view'] or '-'}",
                         f"TP B0/43/44={tps} other={r['best_other_class'][:8] or '-'} {f(r['best_other_class_score']) or 0:.2f}"])


def main():
    assert_protocol_locked()
    PANEL.mkdir(exist_ok=True)
    with cpu_session('panels'):
        coco = read_json(VAL)
        fn = load_csv(RF/'FN_by_annotation.csv')
        fp = [r for r in load_csv(RF/'FP_by_prediction.csv') if r['system'] == 'C2_2026']
        held = thresholds(2026)['held']
        recs = {r['image_id']: r for r in read_jsonl(PRED[2026])}
        gts = defaultdict(list)
        for a in coco['annotations']:
            x, y, w, hh = a['bbox']
            gts[a['image_id']].append(dict(id=a['id'], cls=a['category_id']-1, box=[x, y, x+w, y+hh]))
        aid_box = {g['id']: g['box'] for v in gts.values() for g in v}
        imeta = {im['id']: im for im in coco['images']}
        ops = {iid: operating(recs, held, iid) for iid in imeta}
        sets = {}
        tiny = [r for r in fn if r['size_bin'] == 'lt8px']
        order = [p for p in PRIMARY if any(r['primary_error'] == p for r in tiny)]
        sets['P1_tiny_FN'] = (select(tiny, lambda r: r['primary_error'], order, 4, 32, lambda r: r['annotation_id']), len(tiny), f'primary_error strata {order}, <=4 each')
        nod = [r for r in fn if r['label'] == 'nodule']
        sets['P2_nodule_FN'] = (sorted(nod, key=lambda r: h(r['annotation_id'])), len(nod), 'all nodule FN')
        hyp = [r for r in fn if r['label'] == 'hypertrophic_scar']
        order = [p for p in PRIMARY if any(r['primary_error'] == p for r in hyp)]
        sets['P3_hypertrophic_FN'] = (select(hyp, lambda r: r['primary_error'], order, 16, 16, lambda r: r['annotation_id']), len(hyp), f'primary_error strata {order}, round-robin, <=16')
        lost = [r for r in fn if r['TP_B0'] == 'True']
        order = [l for l in LABELS if any(r['label'] == l for r in lost)]
        sets['P4_B0_TP_C2_lost'] = (select(lost, lambda r: r['label'], order, 16, 16, lambda r: r['annotation_id']), len(lost), f'class strata {order}, round-robin, <=16')
        fpk = lambda r: ('no_gt_overlap_recur_both_seeds' if r['recurrence_count_other_seeds'] == '2' else 'no_gt_overlap_other') if r['kind'] == 'no_gt_overlap_unverified' else r['kind']
        sets['P5_FP'] = (select(fp, fpk, FPK, 4, 20, lambda r: f"{r['image_id']}|{r['top500_rank']}"), len(fp), f'kind strata {FPK}, <=4 each, <=20')
        need = sorted({int(r['image_id']) for v in sets.values() for r in v[0]})
        images = {iid: read_bgr(imeta[iid]) for iid in need}
        index = {}
        for name, (rows, total, rule) in sets.items():
            cases = []
            for n, r in enumerate(rows, 1):
                if name == 'P5_FP':
                    b = json.loads(r['bbox_xyxy'])
                    cases.append(dict(case_id=f'P5-{n:02}', kind='FP', image_id=int(r['image_id']), group_id=r['group_id'], class_id=LABELS.index(r['label']), label=r['label'],
                                      fp_kind=fpk(r), target_box=b, gt_id=None, pred_key=f"{r['image_id']}|{r['top500_rank']}",
                                      ref_box=aid_box.get(int(float(r['best_any_GT_id']))) if r['best_any_GT_id'] not in ('', 'None') and float(r['best_any_GT_IoU']) > 0 else None,
                                      ref_text=f"GT {r['best_any_GT_label'][:6]}" if float(r['best_any_GT_IoU']) > 0 else None,
                                      caption=[f"img {r['image_id']} {r['group_id'][-2:]} rank {r['top500_rank']} | {r['label']} s={float(r['score']):.3f} thr={float(r['threshold']):.3f}",
                                               f"{fpk(r)} | box {r['box_size_bin']} view {r['source_view']} src {r['source']}",
                                               f"best GT IoU {float(r['best_any_GT_IoU']):.2f} ({r['best_any_GT_label'] or '-'}) recur seeds={r['recurrence_count_other_seeds']} B0={r['recurs_in_B0_FP']}"]))
                else:
                    c = fn_case(r, name[:2], n)
                    c['target_box'] = aid_box[c['annotation_id']]
                    cases.append(c)
            for k in range(0, len(cases), PER_SHEET):
                part = cases[k:k+PER_SHEET]
                fn_ = f'{name}_{k//PER_SHEET+1}.jpg'
                sheet(part, f'{name} sheet {k//PER_SHEET+1}: cases {part[0]["case_id"]}..{part[-1]["case_id"]} (selected {len(cases)} / total {total}; rule: {rule})', PANEL/fn_, images, gts, ops)
            index[name] = dict(total_population=total, selected=len(cases), rule=rule, sheets=[f'{name}_{k//PER_SHEET+1}.jpg' for k in range(0, len(cases), PER_SHEET)],
                               cases=[{k: v for k, v in c.items() if k not in ('caption',)} | dict(caption=c['caption']) for c in cases])
        write_json(PANEL/'panel_index.json', dict(at=now(), rule='sha256(c2rea|key) order, round-robin over groups, fixed strata; no score/severity selection', panels=index))
    print({k: (v['selected'], v['total_population'], v['sheets']) for k, v in index.items()})


def read_bgr(im):
    img = cv2.imread(str(DATA/im['file_name']), cv2.IMREAD_COLOR)
    assert img is not None and img.shape[1] == im['width'] and img.shape[0] == im['height'], im
    return img


if __name__ == '__main__':
    main()
