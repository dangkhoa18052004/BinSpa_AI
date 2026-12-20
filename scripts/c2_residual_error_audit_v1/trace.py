"""Step 1-2: replay the locked C2 pipeline from pass-level raw caches (C2_2026, C2_43, C2_44) and B0 alone, verify exact reproduction,
trace every GT through raw -> routing -> NMS -> cap2000 -> top500 -> fold threshold -> matching, classify FN/FP with the locked taxonomy.
python -m scripts.c2_residual_error_audit_v1.trace"""
import pickle
from collections import Counter, defaultdict
import numpy as np
from scipy.optimize import linear_sum_assignment
from scripts.post_pilot_inference_audit_v1.engine import merge_trace
from scripts.skin_multicondition_v1.evaluation.evaluator import iou
from scripts.skin_multicondition_v1.error_analysis import size_bin
from scripts.skin_multicondition_v4.cache import Cache
from .common import *

SYSTEMS = ['B0', 2026, 43, 44]
NAME = {'B0': 'B0', 2026: 'C2_2026', 43: 'C2_43', 44: 'C2_44'}
STAGE_NAMES = ['nms', 'cap2000', 'top500', 'threshold', 'matching']  # stage at which a box is lost (0: suppressed by NMS ... 4: above threshold)
PRIMARY = ['g_matching_contention', 'b_postprocessing', 'a1_below_threshold_in_top500', 'a2_below_threshold_raw_only', 'b_routing',
           'c_wrong_class', 'd_localization', 'e1_weak_evidence', 'e2_nothing_observed', 'f_insufficient_data']


def arrays(z, n=None):
    n = len(z['scores']) if n is None else n
    return dict(boxes=z['boxes'][:n], scores=z['scores'][:n], classes=z['classes'][:n].astype(int), tiles=z['tiles'][:n].astype(int))


def pass_info(z, a):
    nt = int(a['tiles'].max())+1
    cnt = np.bincount(a['tiles'], minlength=nt)
    mins = np.array([a['scores'][a['tiles'] == t].min() if cnt[t] else np.nan for t in range(nt)])
    return dict(windows=z['windows'][:nt].astype(float), count=cnt, min_score=mins, capped=cnt >= HEAD_CAP)


def load_raw():
    coco = read_json(VAL)
    raw, info = {}, {}
    for key in ['B0', 2026, 43, 44]:
        for im in coco['images']:
            z = np.load(RAW[key]/f"{im['id']}.npz")
            a = arrays(z, int(z['n0_pred']) if 'n0_pred' in z else None)
            raw[(key, im['id'])] = a
            info[(key, im['id'])] = pass_info(z, a)
    for im in coco['images']:
        assert np.array_equal(info[('B0', im['id'])]['windows'], info[(2026, im['id'])]['windows'])
    return coco, raw, info


def parts_for(system, iid, raw):
    if system == 'B0':
        return [(raw[('B0', iid)], 'B0', list(range(8)))]
    return [(raw[(system, iid)], 'FT2', [k for k in range(8) if ROUTE[k] == 'FT2']), (raw[('B0', iid)], 'B0', B0_CLASSES)]


def replay(system, iid, raw):
    sel, cols = [], dict(boxes=[], scores=[], classes=[], tiles=[], src=[])
    for a, src, classes in parts_for(system, iid, raw):
        m = np.isin(a['classes'], classes)
        for b, s, c, t in zip(a['boxes'][m], a['scores'][m], a['classes'][m], a['tiles'][m]):
            sel.append(dict(bbox_xyxy=b.tolist(), class_id=int(c), label=LABELS[int(c)], detector_score=float(s), tile_id=int(t), source=src))
        cols['boxes'].append(a['boxes'][m]); cols['scores'].append(a['scores'][m]); cols['classes'].append(a['classes'][m]); cols['tiles'].append(a['tiles'][m])
        cols['src'].append(np.full(int(m.sum()), src))
    A = {k: np.concatenate(v) for k, v in cols.items()}
    kept, cap, top = merge_trace(sel)
    stage = np.zeros(len(sel), int)          # 0 suppressed by NMS, 1 kept by NMS, 2 in cap2000, 3 in top500
    stage[kept] = 1
    stage[cap] = 2
    stage[top] = 3
    A.update(stage=stage, top=np.array(top, int), sel=sel)
    return A


def ptuple(p):
    return (p['class_id'], p['detector_score'], tuple(p['bbox_xyxy']), p.get('tile_id'))


def match(A, thr, gt_boxes, gt_cls, ious):
    above = (A['stage'] == 3) & (A['scores'] >= np.asarray(thr)[A['classes']])
    pred_gt, gt_pred = {}, {}
    for k in range(8):
        gk = [j for j in range(len(gt_cls)) if gt_cls[j] == k]
        pk = sorted([i for i in A['top'] if A['classes'][i] == k and above[i]], key=lambda i: -A['scores'][i])
        used = set()
        for i in pk:
            cand = [v for v in gk if v not in used and ious[i, v] >= .5]
            if cand:
                v = max(cand, key=lambda v: ious[i, v])
                used.add(v)
                pred_gt[i] = v
                gt_pred[v] = i
    return above, pred_gt, gt_pred


def view(t):
    return 'full' if t == 0 else f'tile{t}'


def lost_stage(stage, above):
    return 4 if above else (3 if stage == 3 else stage)  # 0 nms,1 cap2000 (kept, not in cap),2 top500,3 threshold,4 matching


def covering(info, box):
    w = info['windows']
    ix = (np.minimum(w[:, 2], box[2])-np.maximum(w[:, 0], box[0]) > 0) & (np.minimum(w[:, 3], box[3])-np.maximum(w[:, 1], box[1]) > 0)
    return np.where(ix)[0]


def diagnose(system, iid, j, G, A, above, pred_gt, gt_pred, ious, thr, raw, info):
    """Locked FN taxonomy for GT index j of image iid under system."""
    c, gbox = G['cls'][j], G['boxes'][j]
    t = float(thr[c])
    col = ious[:, j]
    same = A['classes'] == c
    hit = same & (col >= .5)
    near = same & (col >= .1) & (col < .5)
    oc = (~same) & (col >= .5)
    ls = A['ls']
    r = dict(fold_threshold=t, hits_raw=int(hit.sum()), hits_nms=int((hit & (A['stage'] >= 1)).sum()), hits_cap2000=int((hit & (A['stage'] >= 2)).sum()),
             hits_top500=int((hit & (A['stage'] == 3)).sum()), hits_above_threshold=int((hit & above).sum()))
    r['best_same_class_IoU'] = float(col[same].max()) if same.any() else 0.
    r['best_same_class_IoU_box_score'] = float(A['scores'][same][col[same].argmax()]) if same.any() else None
    r['best_same_class_score'] = float(A['scores'][hit].max()) if hit.any() else None
    r['best_hit_score_over_threshold'] = r['best_same_class_score']/t if hit.any() else None
    full = A['tiles'] == 0
    r['best_hit_score_full_view'] = float(A['scores'][hit & full].max()) if (hit & full).any() else None
    r['best_hit_score_tile_views'] = float(A['scores'][hit & ~full].max()) if (hit & ~full).any() else None
    anyc = col >= .5
    r['max_other_class_score_IoU50_raw'] = float(A['scores'][anyc & ~same].max()) if (anyc & ~same).any() else None
    r['max_other_class_label_IoU50_raw'] = LABELS[A['classes'][anyc & ~same][A['scores'][anyc & ~same].argmax()]] if (anyc & ~same).any() else ''
    # other class (IoU >= .5): prefer operating-output boxes
    oco = oc & above
    pick = oco if oco.any() else oc
    if pick.any():
        i = np.where(pick)[0][A['scores'][pick].argmax()]
        r.update(best_other_class=LABELS[A['classes'][i]], best_other_class_score=float(A['scores'][i]), best_other_class_IoU=float(col[i]),
                 best_other_class_operating=bool(above[i]), other_class_box_is_TP_of_other_GT=bool(i in pred_gt))
    else:
        r.update(best_other_class='', best_other_class_score=None, best_other_class_IoU=None, best_other_class_operating=False, other_class_box_is_TP_of_other_GT=False)
    nop = near & above
    if nop.any():
        i = np.where(nop)[0][col[nop].argmax()]
        pb = A['boxes'][i]
        ga = max((gbox[2]-gbox[0])*(gbox[3]-gbox[1]), 1e-9)
        r.update(near_operating_IoU=float(col[i]), near_operating_score=float(A['scores'][i]),
                 near_operating_area_ratio=float((pb[2]-pb[0])*(pb[3]-pb[1])/ga),
                 near_operating_centre_offset=float(np.hypot((pb[0]+pb[2]-gbox[0]-gbox[2])/2, (pb[1]+pb[3]-gbox[1]-gbox[3])/2)/np.sqrt(ga)),
                 near_operating_is_TP_of_other_GT=bool(i in pred_gt))
    else:
        r.update(near_operating_IoU=None, near_operating_score=None, near_operating_area_ratio=None, near_operating_centre_offset=None, near_operating_is_TP_of_other_GT=False)
    # other model (routed away) same-class hit
    om = None
    if system != 'B0':
        okey = system if ROUTE[c] == 'B0' else 'B0'
        a = raw[(okey, iid)]
        m = a['classes'] == c
        if m.any():
            oi = iou(a['boxes'][m], [gbox])[:, 0]
            if (oi >= .5).any():
                om = float(a['scores'][m][oi >= .5].max())
    r['other_model_same_class_hit_score'] = om
    # evidence status: passes of the routed source covering the GT
    skey = 'B0' if (system == 'B0' or ROUTE[c] == 'B0') else system
    pi = info[(skey, iid)]
    cov = covering(pi, gbox)
    capped = [int(x) for x in cov if pi['capped'][x]]
    r['covering_passes'] = len(cov)
    r['evidence_status'] = 'observed_to_floor_0.001' if not capped else f"head_cap_truncated(min_visible={max(pi['min_score'][x] for x in capped):.4f})"
    # primary (locked order)
    if (hit & above).any():
        p, rs, box = 'g_matching_contention', 'matching', np.where(hit & above)[0]
    elif (hit & (A['scores'] >= t)).any():
        cand = np.where(hit & (A['scores'] >= t))[0]
        p, box = 'b_postprocessing', cand
        rs = STAGE_NAMES[max(ls[cand])]
    elif hit.any():
        cand = np.where(hit)[0]
        p = 'a1_below_threshold_in_top500' if (A['stage'][cand] == 3).any() else 'a2_below_threshold_raw_only'
        box = cand
        rs = STAGE_NAMES[max(ls[cand])]
    elif om is not None and om >= t:
        p, rs, box = 'b_routing', 'routing', np.zeros(0, int)
    elif oco.any():
        p, rs, box = 'c_wrong_class', 'no_routed_hit', np.where(oco)[0]
    elif nop.any():
        p, rs, box = 'd_localization', 'no_routed_hit', np.where(nop)[0]
    elif (same & (col >= .1)).any() or oc.any():
        p, rs, box = 'e1_weak_evidence', 'no_routed_hit', np.where(same & (col >= .1))[0]
    else:
        p, rs, box = 'e2_nothing_observed', 'no_routed_hit', np.zeros(0, int)
    if len(box):
        best = max(box, key=lambda i: (ls[i], A['scores'][i]))
        r['source_view'] = view(A['tiles'][best])
        r['ref_box_score'] = float(A['scores'][best])
        r['ref_box_xyxy'] = [round(float(v), 1) for v in A['boxes'][best]]
        r['ref_box_class'] = LABELS[A['classes'][best]]
        r['ref_box_IoU'] = float(col[best])
        if p == 'b_postprocessing' and ls[best] == 0:
            # suppressor: earliest NMS-kept same-class box with higher/equal score and IoU > .7 (batched_nms greedy)
            kb = np.where(same & (A['stage'] >= 1) & (A['scores'] >= A['scores'][best]))[0]
            if len(kb):
                o = iou(A['boxes'][kb], [A['boxes'][best]])[:, 0]
                kb = kb[o > .7]
                if len(kb):
                    s = kb[A['scores'][kb].argmax()]
                    r['nms_suppressor_IoU_with_GT'] = float(col[s])
                    r['nms_suppressor_is_TP_of_other_GT'] = bool(s in pred_gt)
    else:
        r.update(source_view='', ref_box_score=None, ref_box_xyxy=None, ref_box_class='', ref_box_IoU=None)
    r['removal_stage'] = rs
    r['primary_error'] = p
    # secondary flags
    f = []
    if p != 'b_postprocessing' and (hit & (A['scores'] >= t) & ~above).any():
        f.append('hit_above_thr_removed_postproc')
    for st, nm in [(0, 'nms'), (1, 'cap2000'), (2, 'top500')]:
        if (hit & (ls == st)).any():
            f.append(f'hit_removed_by_{nm}')
    if not p.startswith('a') and (hit & (A['scores'] < t)).any():
        f.append('hit_below_threshold')
    if p != 'c_wrong_class' and oco.any():
        f.append('other_class_operating_IoU>=.5')
    if r['other_class_box_is_TP_of_other_GT']:
        f.append('other_class_box_is_TP_of_other_GT')
    if p != 'd_localization' and nop.any():
        f.append('near_same_class_operating')
    if p != 'b_routing' and om is not None:
        f.append('other_model_same_class_hit' + ('_above_thr' if om >= t else '_below_thr'))
    gi = G['iou_gt'][j]
    if any(gi[v] >= .5 and G['cls'][v] == c for v in range(len(gi)) if v != j):
        f.append('duplicate_GT_same_class_IoU>=.5')
    if any(gi[v] >= .5 and G['cls'][v] != c for v in range(len(gi)) if v != j):
        f.append('overlapping_GT_other_class_IoU>=.5')
    if capped:
        f.append('covering_pass_head_capped')
    r['secondary_flags'] = '|'.join(f)
    return r


def unique_cover(fn_idx, cand_idx, ious):
    """Max one-to-one assignment GT<->box with IoU >= .5 (each box at most one GT); returns set of covered GT indices."""
    if not fn_idx or not len(cand_idx):
        return set()
    m = (ious[np.ix_(cand_idx, fn_idx)] >= .5).astype(float)
    if not m.any():
        return set()
    r, c = linear_sum_assignment(-m)
    return {fn_idx[b] for a, b in zip(r, c) if m[a, b] > 0}


def main():
    assert_protocol_locked()
    protected_check()
    with cpu_session('trace'):
        coco, raw, info = load_raw()
        folds = read_json(FOLDS)
        group_of = {int(k): v for k, v in folds['group_mapping'].items()}
        images = {im['id']: im for im in coco['images']}
        TH = {s: thresholds(s) for s in SYSTEMS}
        stored = {s: {r['image_id']: r for r in read_jsonl(PRED[s])} for s in SYSTEMS}
        gts = defaultdict(list)
        for a in coco['annotations']:
            gts[a['image_id']].append(a)
        out = dict(replay_exact={NAME[s]: 0 for s in SYSTEMS}, gt={}, fp={}, tp_box={}, fn_ids={}, preds={})
        gt_rows = {}
        for im in coco['images']:
            iid = im['id']
            anns = gts[iid]
            G = dict(ids=[a['id'] for a in anns], cls=[a['category_id']-1 for a in anns],
                     boxes=[[a['bbox'][0], a['bbox'][1], a['bbox'][0]+a['bbox'][2], a['bbox'][1]+a['bbox'][3]] for a in anns])
            G['iou_gt'] = iou(G['boxes'], G['boxes']) if anns else np.zeros((0, 0))
            for j, a in enumerate(anns):
                b = G['boxes'][j]
                gt_rows[a['id']] = dict(annotation_id=a['id'], image_id=iid, group_id=group_of[iid], fold=TH[2026]['fold_of'][iid], label=LABELS[G['cls'][j]],
                                        size_bin=size_bin(b, im), gt_w=round(b[2]-b[0], 1), gt_h=round(b[3]-b[1], 1),
                                        gt_side_1280=round(float(np.sqrt((b[2]-b[0])*(b[3]-b[1]))*1280/max(im['width'], im['height'])), 2), n_gt_in_image=len(anns))
            for s in SYSTEMS:
                A = replay(s, iid, raw)
                mine = [ptuple(A['sel'][i]) for i in A['top']]
                theirs = [ptuple(p) for p in stored[s][iid]['predictions']]
                out['replay_exact'][NAME[s]] += mine == theirs
                thr = TH[s]['held'][iid]
                ious = iou(A['boxes'], G['boxes']) if len(G['boxes']) and len(A['scores']) else np.zeros((len(A['scores']), len(G['boxes'])))
                above, pred_gt, gt_pred = match(A, thr, G['boxes'], G['cls'], ious)
                A['ls'] = np.where(above, 4, np.where(A['stage'] == 3, 3, A['stage']))
                # TP info
                for v, i in gt_pred.items():
                    out['tp_box'][(NAME[s], G['ids'][v])] = dict(score=float(A['scores'][i]), view=view(A['tiles'][i]), IoU=float(ious[i, v]), threshold=float(thr[A['classes'][i]]))
                # FN diagnosis (all systems; C2_2026 is primary)
                fn = [j for j in range(len(anns)) if j not in gt_pred]
                for j in fn:
                    out['gt'][(NAME[s], G['ids'][j])] = diagnose(s, iid, j, G, A, above, pred_gt, gt_pred, ious, thr, raw, info)
                # one-to-one recoverability (ideal, diagnostic)
                for k in range(8):
                    fk = [j for j in fn if G['cls'][j] == k]
                    if not fk:
                        continue
                    mk = A['classes'] == k
                    mk[list(pred_gt)] = False
                    unmatched = np.where(mk)[0]
                    top_un = unmatched[A['stage'][unmatched] == 3]
                    for nm, cand in [('unique_hit_top500', top_un), ('unique_hit_raw', unmatched)]:
                        cov = unique_cover(fk, cand, ious)
                        for j in fk:
                            out['gt'][(NAME[s], G['ids'][j])][nm] = j in cov
                # FP rows
                fps = []
                for i in A['top']:
                    if not above[i] or i in pred_gt:
                        continue
                    row = ious[i] if len(G['boxes']) else np.zeros(0)
                    sc = np.array([G['cls'][v] == A['classes'][i] for v in range(len(row))], bool)
                    if len(row) and (row[sc] >= .5).any():
                        kind = 'duplicate'
                    elif len(row) and (row[~sc] >= .5).any():
                        kind = 'wrong_class'
                    elif len(row) and (row[sc] >= .1).any():
                        kind = 'localization_same_class'
                    elif len(row) and (row[~sc] >= .1).any():
                        kind = 'localization_other_class'
                    else:
                        kind = 'no_gt_overlap_unverified'
                    d = dict(system=NAME[s], image_id=iid, group_id=group_of[iid], fold=TH[s]['fold_of'][iid], top500_rank=int(np.where(A['top'] == i)[0][0]),
                             label=LABELS[A['classes'][i]], score=float(A['scores'][i]), threshold=float(thr[A['classes'][i]]),
                             score_over_threshold=float(A['scores'][i]/thr[A['classes'][i]]), source=str(A['src'][i]), source_view=view(A['tiles'][i]),
                             bbox_xyxy=[round(float(v), 1) for v in A['boxes'][i]], box_size_bin=size_bin(A['boxes'][i], im), kind=kind,
                             best_same_class_GT_IoU=float(row[sc].max()) if sc.any() else 0., best_any_GT_IoU=float(row.max()) if len(row) else 0.,
                             best_any_GT_label=LABELS[G['cls'][int(row.argmax())]] if len(row) else '',
                             best_any_GT_id=G['ids'][int(row.argmax())] if len(row) else None)
                    if kind == 'wrong_class':
                        v = int(np.where(~sc)[0][row[~sc].argmax()])
                        d['wrong_class_GT_id'] = G['ids'][v]
                        d['wrong_class_GT_is_TP'] = v in gt_pred
                    fps.append(d)
                # cross-class overlap among operating boxes
                op = [i for i in A['top'] if above[i]]
                if op:
                    oo = iou(A['boxes'][op], A['boxes'][op])
                    oc = {}
                    for a_, i in enumerate(op):
                        oc[i] = bool(((oo[a_] >= .5) & (A['classes'][op] != A['classes'][i])).any())
                    fp_idx = [i for i in A['top'] if above[i] and i not in pred_gt]
                    for d, i in zip(fps, fp_idx):
                        d['overlaps_other_class_operating_box'] = oc[i]
                out['fp'][(NAME[s], iid)] = fps
        # ---- verification against the standard evaluator
        caches, ver = {}, {}
        for s in SYSTEMS:
            recs = [dict(r, predictions=[{k: v for k, v in p.items() if k != 'source'} for p in r['predictions']]) for r in read_jsonl(PRED[s])]
            caches[s] = Cache(coco, recs)
            m = caches[s].metrics(TH[s]['held'])
            ids = caches[s].matched_ids(TH[s]['held'])
            mine_tp = {aid for (n, aid) in out['tp_box'] if n == NAME[s]}
            nfp = sum(len(v) for (n, _), v in out['fp'].items() if n == NAME[s])
            ver[NAME[s]] = dict(TP=m['TP'], FP=m['FP'], replay_TP=len(mine_tp), replay_FP=nfp, matched_ids_equal=ids == mine_tp, FN=m['FN'], small_recall=m['small_recall'])
        with open(RF/'_trace.pkl', 'wb') as fh:
            pickle.dump(dict(out=out, gt_rows=gt_rows, ver=ver, TH={NAME[s]: TH[s] for s in SYSTEMS}), fh)
        # threshold band cost (addendum 1; diagnostic only)
        band = {}
        for s in [2026, 'B0']:
            base = caches[s].metrics(TH[s]['held'])
            band[NAME[s]] = {}
            for k in range(8):
                band[NAME[s]][LABELS[k]] = {}
                for f in [.75, .5, .25]:
                    th2 = {iid: [v*f if c == k else v for c, v in enumerate(t)] for iid, t in TH[s]['held'].items()}
                    m2 = caches[s].metrics(th2)
                    dtp = m2['per_class'][k]['TP']-base['per_class'][k]['TP']
                    dfp = m2['per_class'][k]['FP']-base['per_class'][k]['FP']
                    band[NAME[s]][LABELS[k]][str(f)] = dict(dTP=dtp, dFP=dfp, marginal_precision=dtp/(dtp+dfp) if dtp+dfp else None,
                                                             base_TP=base['per_class'][k]['TP'], base_FP=base['per_class'][k]['FP'], GT=base['per_class'][k]['GT'])
        write_json(RF/'_threshold_band_cost.json', dict(at=now(), note='DIAGNOSTIC ONLY (protocol addendum 1): one class at a time, merged-held fold thresholds x factor; never adopted, not a C2 metric, not compared to gates', results=band))
    print('REPLAY', out['replay_exact'], flush=True)
    print('VERIFY', ver, flush=True)


if __name__ == '__main__':
    main()
