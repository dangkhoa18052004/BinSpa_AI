"""M05-M08 (CPU): val reproduction, coverage (geometric / one-to-one), duplicates/competition/capacity, localization,
score separation, RF-only taxonomy, Hungarian (final checkpoint, descriptive), group bootstrap and sensitivity.
Follows configs/c3_rf_train_val_measure_v1/MEASUREMENT_PROTOCOL.json (hash checked). No threshold fitting."""
from . import cpu  # noqa: F401
from .common import *
from .geom import gt_rows, pool_windows, image_geometry
import csv
from collections import Counter, defaultdict
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scripts.post_pilot_inference_audit_v1.engine import merge_trace, unpack, record
from scripts.skin_multicondition_v4.cache import Cache
from scripts.skin_multicondition_v1.evaluation.evaluator import iou, coco_metrics, validate_predictions

TAX = ['MATCH_COMPETITION', 'BELOW_THRESHOLD', 'TOPK500_REMOVED', 'NMS_REMOVED', 'NATIVE_CUT', 'WRONG_CLASS', 'LOCALIZATION_NEAR_MISS', 'NO_QUERY']
REPS = 2000


def matcher():
    from scripts.nb2_rfdetr_context_v1.adapter import Adapter
    from rfdetr.models import build_criterion_from_config
    a = Adapter(read_json(ROOT/'configs/nb2_rfdetr_context_v1/effective_config.json')['recipe']); mc, tc = a.configs()
    crit, _ = build_criterion_from_config(mc, tc); m = crit.matcher
    return m, dict(cost_class=float(m.cost_class), cost_bbox=float(m.cost_bbox), cost_giou=float(m.cost_giou), focal_alpha=float(m.focal_alpha), cls=type(m).__name__)


def decode(z, tid, win, im):
    lg = z[f'logits_{tid}'].astype(np.float64); nb = z[f'normalized_boxes_{tid}'].astype(np.float64)
    H, W, ih, iw = z[f'input_shape_{tid}'].tolist(); pad = z[f'pad_{tid}'].tolist() if f'pad_{tid}' in z.files else [0, 0]
    cw, ch = win[2]-win[0], win[3]-win[1]; sx, sy = iw/cw, ih/ch
    cx, cy, bw, bh = nb.T
    b = np.stack([(cx-bw/2)*W, (cy-bh/2)*H, (cx+bw/2)*W, (cy+bh/2)*H], 1)-[pad[0], pad[1], pad[0], pad[1]]
    b[:, [0, 2]] /= sx; b[:, [1, 3]] /= sy
    b[:, [0, 2]] = b[:, [0, 2]].clip(0, cw); b[:, [1, 3]] = b[:, [1, 3]].clip(0, ch)
    b = np.clip(b+[win[0], win[1], win[0], win[1]], 0, [im['width'], im['height'], im['width'], im['height']])
    return dict(boxes=b, prob=1/(1+np.exp(-lg[:, :8])), logits=z[f'logits_{tid}'], nb=z[f'normalized_boxes_{tid}'], H=H, W=W, sx=sx, sy=sy, pad=pad, win=win,
                native_q=z[f'native_query_{tid}'], native_c=z[f'native_class_{tid}'], native_s=z[f'native_score_{tid}'])


def raw_preds(z, im, wins):
    assert z['windows'].tolist() == [list(w) for w in wins]
    pp = unpack(z)
    for i, p in enumerate(pp): p.update(source='NB2', raw_index=i)
    return pp


def decode_check(P, pp):
    dev = 0.
    by = defaultdict(list)
    for p in pp: by[p['tile_id']].append(p)
    for t, q in enumerate(P):
        cand = q['boxes'][q['native_q']]; keep = (cand[:, 2] > cand[:, 0]) & (cand[:, 3] > cand[:, 1]) & (q['native_s'] >= .001)
        sv = by.get(t, []); assert len(sv) == int(keep.sum())
        if sv: dev = max(dev, float(np.abs(np.array([p['bbox_xyxy'] for p in sv])-cand[keep]).max()))
    return dev


def analyze_set(name, coco, raw_dir, T, groups, pool, M, check, hm_val=None):
    ims = sorted(coco['images'], key=lambda i: i['id']); gts = gt_rows(coco)
    # pass 1: RF-only records
    recs = []; tr = {}
    for im in ims:
        with np.load(raw_dir/f'{im["id"]}.npz') as z:
            from scripts.post_pilot_inference_audit_v1.grid import p0_windows
            pp = raw_preds(z, im, [tuple(w) for w in p0_windows(im['width'], im['height'])])
        keep, cap, top = merge_trace(pp); recs.append(record(im['id'], im['width'], im['height'], pp, top)); tr[im['id']] = (keep, top)
    cache = Cache(coco, recs); thr = {im['id']: T for im in ims}; matched = cache.matched_ids(thr)
    gtab = []; ptab = []; dec_dev = 0.; fp_rows = []
    for n, im in enumerate(ims):
        check(); iid = im['id']; g = image_geometry(im, gts, pool); G = g['G']; GB = g['B']
        with np.load(raw_dir/f'{iid}.npz') as z:
            pp = raw_preds(z, im, g['windows']); P = [decode(z, t, w, im) for t, w in enumerate(g['windows'])]
        if n < 3: dec_dev = max(dec_dev, decode_check(P, pp))
        keep, top = tr[iid]; inK = np.zeros(len(pp), bool); inK[keep] = True; inT = np.zeros(len(pp), bool); inT[top] = True
        RB = np.array([p['bbox_xyxy'] for p in pp], float).reshape(-1, 4); RC = np.array([p['class_id'] for p in pp]); RS = np.array([p['detector_score'] for p in pp])
        IR = iou(RB, GB) if len(G) else np.zeros((len(pp), 0))
        QB = np.vstack([q['boxes'] for q in P]); QP = np.vstack([q['prob'] for q in P]); IQ = iou(QB, GB) if len(G) else np.zeros((len(QB), 0))
        npass = len(P)
        # per-pass: one-to-one, competition, Hungarian
        o2o = {}; hung = {}; multi_q = {}
        for p in range(npass):
            tj = np.where(g['target'][p])[0]
            Ip = IQ[p*300:(p+1)*300][:, tj] if len(tj) else np.zeros((300, 0))
            cov = (Ip >= .5).any(0)
            if len(tj):
                r, c = linear_sum_assignment(-(1000*(Ip >= .5)+Ip))
                mm = {int(tj[cc]) for rr, cc in zip(r, c) if Ip[rr, cc] >= .5}
            else: mm = set()
            mq = (Ip >= .5).sum(1) >= 2; multi_q[p] = (mq, tj, Ip)
            o2o[p] = mm
            hr = {}
            if len(tj):
                q = P[p]; boxes = []
                for j in tj:
                    b = np.clip(np.array(GB[j])-[q['win'][0], q['win'][1], q['win'][0], q['win'][1]], 0, [q['win'][2]-q['win'][0], q['win'][3]-q['win'][1]]*2)
                    b = b*[q['sx'], q['sy'], q['sx'], q['sy']]+[q['pad'][0], q['pad'][1], q['pad'][0], q['pad'][1]]
                    boxes.append([(b[0]+b[2])/2/q['W'], (b[1]+b[3])/2/q['H'], (b[2]-b[0])/q['W'], (b[3]-b[1])/q['H']])
                out = dict(pred_logits=torch.from_numpy(np.ascontiguousarray(q['logits']))[None].float(), pred_boxes=torch.from_numpy(np.ascontiguousarray(q['nb']))[None].float())
                tg = [dict(labels=torch.tensor([G[j]['cls'] for j in tj], dtype=torch.int64), boxes=torch.tensor(boxes, dtype=torch.float32))]
                qi, ti = M(out, tg, group_detr=1)[0]
                rank = np.argsort(np.argsort(-q['prob'].max(1)))
                for a, b in zip(qi.tolist(), ti.tolist()):
                    j = int(tj[b]); hr[j] = (float(Ip[a, b]), float(q['prob'][a, G[j]['cls']]), int(rank[a]))
            hung[p] = hr
            ptab.append(dict(set=name, image_id=iid, pass_id=p, window=json.dumps(list(g['windows'][p])), in_pool=g['in_pool'][p], targets=len(tj), over_300=max(0, len(tj)-300),
                             deep_cut=g['passes'][p]['deep_cut'], geometric_covered=int(cov.sum()), one_to_one=len(mm), o2o_deficit=int(cov.sum())-len(mm),
                             multi_GT_queries=int(mq.sum()), hungarian_assigned=len(hr), hungarian_IoU_ge_0_5=sum(v[0] >= .5 for v in hr.values()),
                             hungarian_IoU_lt_0_1=sum(v[0] < .1 for v in hr.values())))
        for j, gg in enumerate(G):
            row = dict(g['rows'][j]); k = gg['cls']; p = g['ref'][j]
            row.update(set=name, group=groups[iid])
            col = IQ[:, j]; refcol = col[p*300:(p+1)*300]
            row['best_query_IoU'] = float(col.max()); row['covered_geom'] = bool(col.max() >= .5); row['covered_geom_ref'] = bool(refcol.max() >= .5)
            row['covered_query_same_class'] = bool(((col >= .5) & (QP[:, k] >= .001)).any())
            same = (RC == k) & (IR[:, j] >= .5)
            row['covered_native_same_class'] = bool(same.any())
            row['dup_queries_ref'] = int((refcol >= .5).sum())
            mq, tj, Ip = multi_q[p]; jj = int(np.where(tj == j)[0][0]) if j in tj else None
            covq = (Ip[:, jj] >= .5) if jj is not None else np.zeros(300, bool)
            row['covering_queries_shared_ref'] = int((covq & mq).sum()); row['all_covering_shared_ref'] = bool(covq.any() and (covq <= mq).all())
            row['o2o_ref'] = j in o2o[p]; row['o2o_any'] = any(j in o2o[pp_] for pp_ in range(npass) if g['target'][pp_, j])
            h = hung[p].get(j); row['hung_ref_IoU'] = h[0] if h else None; row['hung_ref_prob'] = h[1] if h else None; row['hung_ref_rank'] = h[2] if h else None
            row['hung_ref_assigned'] = h is not None
            row['hung_any_max_IoU'] = max([hung[pp_][j][0] for pp_ in range(npass) if j in hung[pp_]], default=None)
            row['TP'] = gg['id'] in matched
            if row['TP']: prim = 'TP'
            else:
                abv = RS >= T[k]
                if (same & inT & abv).any(): prim = TAX[0]
                elif (same & inT).any(): prim = TAX[1]
                elif (same & inK).any(): prim = TAX[2]
                elif same.any(): prim = TAX[3]
                elif row['covered_query_same_class']: prim = TAX[4]
                elif ((RC != k) & (IR[:, j] >= .5)).any(): prim = TAX[5]
                elif col.max() >= .1: prim = TAX[6]
                else: prim = TAX[7]
            row['primary'] = prim
            s_top = RS[same & inT]; row['best_top_score_ratio'] = float(s_top.max()/T[k]) if len(s_top) else None
            gtab.append(row)
        # FP at T_RF
        rec = recs[n]
        for e in cache.events:
            if e['image_id'] != iid or e['TP'] or e['score'] < T[e['cls']]: continue
            pb = np.array([rec['predictions'][e['prediction_index']]['bbox_xyxy']]); gi = iou(pb, GB)[0] if len(G) else np.zeros(0)
            dup = any(G[j]['cls'] == e['cls'] and gi[j] >= .5 and G[j]['id'] in matched for j in range(len(G)))
            oth = any(G[j]['cls'] != e['cls'] and gi[j] >= .5 for j in range(len(G)))
            kind = 'DUPLICATE_ON_MATCHED_SAME_CLASS_GT' if dup else 'OVERLAP_OTHER_CLASS_GT' if oth else 'NEAR_GT_MISLOCALIZED' if (gi >= .1).any() else 'UNMATCHED_UNVERIFIED'
            fp_rows.append(dict(set=name, image_id=iid, group=groups[iid], class_id=e['cls'], score=e['score'], kind=kind))
    # score separation per class (TP vs unmatched on top500 records; unmatched is NOT a verified negative)
    sc = defaultdict(lambda: dict(TP=[], U=[]))
    for e in cache.events:
        sc[e['cls']]['TP' if e['TP'] else 'U'].append((e['score'], groups[e['image_id']]))
    ap = coco_metrics(coco, validate_predictions(coco, recs, 500), 500)
    mT = cache.metrics(thr); mH = cache.metrics({im['id']: [v*.5 for v in T] for im in ims})
    out = dict(gt=gtab, passes=ptab, fp=fp_rows, scores=sc, AP=ap, metrics_T=mT, metrics_halfT=mH, decode_max_box_dev=dec_dev, records=recs, cache=cache)
    if hm_val is not None: out['metrics_S0'] = cache.metrics(hm_val)
    return out


# ---------------- bootstrap helpers ----------------
def weights(groups, rng):
    G = len(groups)
    return np.stack([np.bincount(rng.integers(0, G, G), minlength=G) for _ in range(REPS)]).astype(float)


def rate(rows, gidx, flag, mask):
    G = len(gidx); num = np.zeros(G); den = np.zeros(G)
    for r in rows:
        if mask(r): den[gidx[r['group']]] += 1; num[gidx[r['group']]] += bool(flag(r))
    return num, den


def ci(v):
    v = v[np.isfinite(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [None, None]


def state(lo, hi, pos, neg):
    if lo is None: return 'NOT_DISTINGUISHED'
    return pos if lo > 0 else neg if hi < 0 else 'NOT_DISTINGUISHED'


def stat_rate(rows, gidx, W, flag, mask):
    num, den = rate(rows, gidx, flag, mask)
    with np.errstate(invalid='ignore', divide='ignore'):
        return (num.sum()/den.sum() if den.sum() else np.nan), (W@num)/(W@den), int(den.sum())


def density_effect(rows, gidx, W, flag, base_mask, tert):
    """Size-standardized (fixed set weights) high-minus-low tertile difference of flag rate."""
    bins = [b for b in SIZES if any(base_mask(r) and r['size'] == b for r in rows)]
    nb = {b: sum(1 for r in rows if base_mask(r) and r['size'] == b) for b in bins}
    pt = 0.; boot = np.zeros(W.shape[0]); wsum = 0.; parts = {}
    for b in bins:
        hi = rate(rows, gidx, flag, lambda r: base_mask(r) and r['size'] == b and tert(r) == 2)
        lo = rate(rows, gidx, flag, lambda r: base_mask(r) and r['size'] == b and tert(r) == 0)
        if hi[1].sum() < 1 or lo[1].sum() < 1: continue
        w = nb[b]; wsum += w
        d = hi[0].sum()/hi[1].sum()-lo[0].sum()/lo[1].sum(); pt += w*d; parts[b] = dict(high=float(hi[0].sum()/hi[1].sum()), low=float(lo[0].sum()/lo[1].sum()), n_high=int(hi[1].sum()), n_low=int(lo[1].sum()))
        with np.errstate(invalid='ignore', divide='ignore'):
            bh = (W@hi[0])/(W@hi[1]); bl = (W@lo[0])/(W@lo[1])
        boot += w*np.nan_to_num(bh-bl)
    return pt/wsum if wsum else None, boot/wsum if wsum else None, parts


def auc_boot(TP, U, gidx, W):
    """Weighted Mann-Whitney AUC per group-bootstrap replicate."""
    if not TP or not U: return None, [None, None]
    G = len(gidx); us = np.array([s for s, _ in U]); ug = np.array([gidx[g] for _, g in U]); order = np.argsort(us); us = us[order]; ug = ug[order]
    C = np.zeros((len(TP), G))
    for g in range(G):
        sg = us[ug == g]
        if len(sg):
            ts = np.array([s for s, _ in TP]); C[:, g] = np.searchsorted(sg, ts, 'left')+.5*(np.searchsorted(sg, ts, 'right')-np.searchsorted(sg, ts, 'left'))
    tg = np.array([gidx[g] for _, g in TP]); nU = np.bincount(ug, minlength=G).astype(float)
    pt = C.sum()/(len(TP)*len(U))
    num = (C@W.T)*W[:, tg].T  # TP x R
    den = (W@np.bincount(tg, minlength=G))*(W@nU)
    with np.errstate(invalid='ignore', divide='ignore'):
        b = num.sum(0)/den
    return float(pt), b


def main():
    lockp = CF/'MEASUREMENT_PROTOCOL.json'; assert read_json(RF/'MEASUREMENT_PROTOCOL.sha256.json')['sha256'] == sha(lockp)
    assert read_json(RF/'INFERENCE_QA.json')['status'] == 'PASS' and not (RF/'COVERAGE_SUMMARY.json').exists()
    proto = read_json(lockp); cut1, cut2 = proto['geometry']['density_tertile_cuts_train']; T = proto['inputs']['T_RF_values']
    tert = lambda r: 0 if r['pass_density'] <= cut1 else 1 if r['pass_density'] <= cut2 else 2
    with session('M05_M08', 'CPU') as check:
        M, mcfg = matcher(); pool = pool_windows()
        tr = read_json(DATA/'coco/train.json'); va = read_json(DATA/'coco/val.json')
        tg = {}
        for line in VPOOL.open(encoding='utf8'):
            r = json.loads(line)
            if r['kind'] == 'full' and r['split'] == 'train': tg[r['parent_image_id']] = r['group_id']
        vg = {i: f['group'] for f in read_json(FOLDS)['folds'] for i in f['held_ids']}
        nbm = read_json(NBR/'metrics.json'); hmv = {int(i): v for i, v in nbm['thresholds']['NB2_detector']['S0'].items()} if 'S0' in nbm['thresholds']['NB2_detector'] else {int(i): v for i, v in nbm['thresholds']['NB2_detector'].items()}
        R = {}
        R['val'] = analyze_set('val', va, VAL_RAW, T, vg, pool, M, check, hm_val=hmv); print('val done', flush=True)
        # val reproduction vs historical NB2 detector artifacts
        hist = read_jsonl(NBR/'predictions/NB2.jsonl'); core = lambda p: (p['bbox_xyxy'], p['class_id'], p['detector_score'], p['tile_id'])
        rec_exact = all(a['image_id'] == b['image_id'] and [core(p) for p in a['predictions']] == [core(p) for p in b['predictions']] for a, b in zip(R['val']['records'], hist)) and len(hist) == 40
        ref = nbm['metrics']['NB2_detector']['S0']; got = R['val']['metrics_S0']
        cnt_exact = all(got[k] == ref[k] for k in ['TP', 'FP', 'FN', 'GT']) and all(abs(got[k]-ref[k]) <= 1e-9 for k in ['recall', 'precision', 'small_recall'])
        ap_ok = abs(R['val']['AP']['AP50_95']-nbm['AP']['NB2_detector']['S0']['AP50_95']) <= 1e-9
        repro = dict(records_exact=rec_exact, S0_counts_exact=cnt_exact, AP50_95_exact=ap_ok, got=dict(TP=got['TP'], FP=got['FP'], AP50_95=R['val']['AP']['AP50_95']),
                     ref=dict(TP=ref['TP'], FP=ref['FP'], AP50_95=nbm['AP']['NB2_detector']['S0']['AP50_95']), decode_max_box_dev_val=R['val']['decode_max_box_dev'])
        repro['status'] = 'PASS' if rec_exact and cnt_exact and ap_ok else 'REFERENCE_MISMATCH'
        write_once(RF/'VAL_REPRODUCTION.json', repro); print(repro, flush=True)
        assert repro['status'] == 'PASS', 'REFERENCE_MISMATCH'
        R['train'] = analyze_set('train', tr, TRAIN_RAW, T, tg, pool, M, check); print('train done', flush=True)
        R['train_lb'] = analyze_set('train_lb', tr, LB_RAW, T, tg, pool, M, check); print('letterbox done', flush=True)
        for s in R: assert R[s]['decode_max_box_dev'] < 1e-3, (s, R[s]['decode_max_box_dev'])
        # tables
        for s in ['train', 'val', 'train_lb']:
            write_csv(RF/f'GT_BY_ANNOTATION_{s}.csv', R[s]['gt'], list(R[s]['gt'][0]))
        write_csv(RF/'PASS_DENSITY.csv', R['train']['passes']+R['val']['passes']+R['train_lb']['passes'], list(R['val']['passes'][0]))
        write_csv(RF/'FP_BY_PREDICTION.csv', R['train']['fp']+R['val']['fp'], list(R['val']['fp'][0]))
        # bootstrap
        rng = np.random.default_rng(2026)
        gi = {'train': {g: i for i, g in enumerate(sorted(set(tg.values())))}, 'val': {g: i for i, g in enumerate(sorted(set(vg.values())))}}
        gi['train_lb'] = gi['train']
        Wt = weights(gi['train'], rng); Wv = weights(gi['val'], rng); Wm = {'train': Wt, 'train_lb': Wt, 'val': Wv}
        RFm = lambda r: r['class_id'] in RF_CLASSES
        metrics = {
            'uncovered_geom': (lambda r: not r['covered_geom']), 'uncovered_geom_ref': (lambda r: not r['covered_geom_ref']),
            'uncovered_native_same_class': (lambda r: not r['covered_native_same_class']),
            'not_o2o_ref': (lambda r: not r['o2o_ref']), 'near_miss': (lambda r: .1 <= r['best_query_IoU'] < .5),
            'FN_at_T_RF': (lambda r: not r['TP']), 'all_covering_shared_ref': (lambda r: r['all_covering_shared_ref']),
            'hung_ref_IoU_lt_0_1': (lambda r: r['hung_ref_IoU'] is not None and r['hung_ref_IoU'] < .1),
            'hung_ref_IoU_ge_0_5': (lambda r: r['hung_ref_IoU'] is not None and r['hung_ref_IoU'] >= .5),
            'hung_ref_unassigned': (lambda r: not r['hung_ref_assigned'])}
        strata = {'RF_all': RFm, 'RF_tiny': lambda r: RFm(r) and r['size'] == 'lt8px'}
        for b in SIZES: strata[f'RF_{b}'] = (lambda b: lambda r: RFm(r) and r['size'] == b)(b)
        for t_, nm in enumerate(['low', 'mid', 'high']): strata[f'RF_density_{nm}'] = (lambda t_: lambda r: RFm(r) and tert(r) == t_)(t_)
        for k in RF_CLASSES: strata[f'class_{LABELS[k]}'] = (lambda k: lambda r: r['class_id'] == k)(k)
        strata['RF_ref_in_pool'] = lambda r: RFm(r) and r['ref_in_pool']
        strata['RF_ref_not_in_pool'] = lambda r: RFm(r) and not r['ref_in_pool']
        strata['RF_density_high_in_pool'] = lambda r: RFm(r) and tert(r) == 2 and r['ref_in_pool']
        strata['RF_VAL38'] = lambda r: RFm(r) and r['image_id'] not in VAL38_DROP
        U = dict(at=now(), protocol_sha256=sha(lockp), matcher=mcfg, density_cuts=[cut1, cut2], rates={}, diffs={}, letterbox_minus_rect={}, density_effect={})
        for mname, flag in metrics.items():
            for sname, mask in strata.items():
                for s in ['train', 'val', 'train_lb']:
                    if sname == 'RF_VAL38' and s != 'val': continue
                    pt, bt, n = stat_rate(R[s]['gt'], gi[s], Wm[s], flag, mask)
                    U['rates'].setdefault(mname, {}).setdefault(sname, {})[s] = dict(value=None if np.isnan(pt) else float(pt), CI=ci(bt), n=n)
                    R[s].setdefault('_b', {})[(mname, sname)] = (pt, bt)
                if sname == 'RF_VAL38': continue
                a, b = R['train']['_b'][(mname, sname)], R['val']['_b'][(mname, sname)]
                lo, hi = ci(a[1]-b[1]); U['diffs'].setdefault(mname, {})[sname] = dict(train_minus_val=float(a[0]-b[0]) if np.isfinite(a[0]-b[0]) else None, CI=[lo, hi],
                                                                                         state=state(lo, hi, 'TRAIN_HIGHER', 'TRAIN_LOWER'))
                c = R['train_lb']['_b'][(mname, sname)]; lo, hi = ci(c[1]-a[1])
                U['letterbox_minus_rect'].setdefault(mname, {})[sname] = dict(value=float(c[0]-a[0]) if np.isfinite(c[0]-a[0]) else None, CI=[lo, hi], paired='same group resamples')
        for mname in ['uncovered_geom', 'not_o2o_ref', 'all_covering_shared_ref', 'hung_ref_IoU_lt_0_1', 'FN_at_T_RF', 'near_miss']:
            for s in ['train', 'val', 'train_lb']:
                for variant, tf, mask in [('pass_density_all_RF', tert, RFm), ('pass_density_in_pool', tert, lambda r: RFm(r) and r['ref_in_pool'])]:
                    pt, bt, parts = density_effect(R[s]['gt'], gi[s], Wm[s], metrics[mname], mask, tf)
                    lo, hi = ci(bt) if bt is not None else (None, None)
                    U['density_effect'].setdefault(mname, {}).setdefault(variant, {})[s] = dict(high_minus_low_size_std=pt, CI=[lo, hi], state=state(lo, hi, 'ASSOCIATED_HIGHER', 'ASSOCIATED_LOWER'), per_size=parts)
        # local-density sensitivity (cuts = train tertiles of local density, geometry only)
        ld = [r['local_density'] for r in R['train']['gt']]; lc = [float(np.percentile(ld, 100/3)), float(np.percentile(ld, 200/3))]
        ltert = lambda r: 0 if r['local_density'] <= lc[0] else 1 if r['local_density'] <= lc[1] else 2
        U['local_density_cuts_train'] = lc
        for mname in ['uncovered_geom', 'not_o2o_ref', 'all_covering_shared_ref']:
            for s in ['train', 'val']:
                pt, bt, parts = density_effect(R[s]['gt'], gi[s], Wm[s], metrics[mname], RFm, ltert)
                lo, hi = ci(bt) if bt is not None else (None, None)
                U['density_effect'].setdefault(mname, {}).setdefault('local_density', {})[s] = dict(high_minus_low_size_std=pt, CI=[lo, hi], state=state(lo, hi, 'ASSOCIATED_HIGHER', 'ASSOCIATED_LOWER'), per_size=parts)
        # score separation
        sep = []
        for s in ['train', 'val', 'train_lb']:
            ap = R[s]['AP']
            for k in range(8):
                d = R[s]['scores'][k]; pt, b = auc_boot(d['TP'], d['U'], gi[s], Wm[s])
                mT = R[s]['metrics_T']['per_class'][k]; mH = R[s]['metrics_halfT']['per_class'][k]
                dt, df = mH['TP']-mT['TP'], mH['FP']-mT['FP']
                sep.append(dict(set=s, class_id=k, label=LABELS[k], AP50_95=ap['per_class'][LABELS[k]]['AP50_95'], AP50=ap['per_class'][LABELS[k]]['AP50'],
                                AUC_TP_vs_unmatched=pt, AUC_CI=ci(b) if b is not None else None, n_TP_top500=len(d['TP']), n_unmatched_top500=len(d['U']),
                                TP_at_T=mT['TP'], FP_at_T=mT['FP'], GT=mT['GT'], recall_at_T=mT['recall'], precision_at_T=mT['precision'],
                                marginal_precision_halfT_to_T=dt/(dt+df) if dt+df else None))
                R[s].setdefault('_auc', {})[k] = b
            sep.append(dict(set=s, class_id=-1, label='ALL', AP50_95=ap['AP50_95'], AP50=ap['AP50'], TP_at_T=R[s]['metrics_T']['TP'], FP_at_T=R[s]['metrics_T']['FP'],
                            GT=R[s]['metrics_T']['GT'], recall_at_T=R[s]['metrics_T']['recall'], precision_at_T=R[s]['metrics_T']['precision'], tiny_recall_at_T=R[s]['metrics_T']['small_recall']))
        for k in RF_CLASSES:
            a, b = R['train']['_auc'][k], R['val']['_auc'][k]
            if a is not None and b is not None:
                lo, hi = ci(a-b); U['diffs'].setdefault('AUC', {})[LABELS[k]] = dict(CI=[lo, hi], state=state(lo, hi, 'TRAIN_HIGHER', 'TRAIN_LOWER'))
        write_csv(RF/'SCORE_SEPARATION.csv', sep, sorted({k for r in sep for k in r}, key=lambda x: list(sep[0]).index(x) if x in sep[0] else 99))
        # taxonomy and summaries
        tax = {}
        for s in ['train', 'val', 'train_lb']:
            rr = [r for r in R[s]['gt'] if RFm(r)]
            for sname, f in [('RF_all', lambda r: True), ('tiny', lambda r: r['size'] == 'lt8px'), ('density_high', lambda r: tert(r) == 2), ('density_low', lambda r: tert(r) == 0)] + \
                    [(LABELS[k], (lambda k: lambda r: r['class_id'] == k)(k)) for k in RF_CLASSES]:
                x = [r for r in rr if f(r)]; c = Counter(r['primary'] for r in x); fn = sum(v for k, v in c.items() if k != 'TP')
                tax.setdefault(s, {})[sname] = dict(GT=len(x), FN=fn, primary={k: dict(n=c[k], share_of_FN=c[k]/fn if fn else None, images=len({r['image_id'] for r in x if r['primary'] == k})) for k in TAX},
                                                     hit_in_top500_share_above_T=(sum(1 for r in x if r['best_top_score_ratio'] is not None and r['best_top_score_ratio'] >= 1) /
                                                                                 max(1, sum(1 for r in x if r['best_top_score_ratio'] is not None))))
        fps = {}
        for s in ['train', 'val']:
            x = [r for r in R[s]['fp'] if r['class_id'] in RF_CLASSES]; fps[s] = dict(FP=len(x), kinds=dict(Counter(r['kind'] for r in x)))
        pas = {}
        for s in ['train', 'val']:
            pp = R[s]['passes']; t = np.array([p['targets'] for p in pp])
            pas[s] = dict(passes=len(pp), targets_p50=float(np.median(t)), targets_p90=float(np.percentile(t, 90)), targets_p99=float(np.percentile(t, 99)), targets_max=int(t.max()),
                          passes_over_300=int(sum(p['over_300'] > 0 for p in pp)), GT_over_capacity=int(sum(p['over_300'] for p in pp)),
                          o2o_deficit_total=int(sum(p['o2o_deficit'] for p in pp)), geometric_covered_targets=int(sum(p['geometric_covered'] for p in pp)),
                          passes_not_in_pool=int(sum(not p['in_pool'] for p in pp)), deep_cut_GT_instances=int(sum(p['deep_cut'] for p in pp)))
            for t_, nm in enumerate(['low', 'mid', 'high']):
                sel = [p for p in pp if (0 if p['targets'] <= cut1 else 1 if p['targets'] <= cut2 else 2) == t_ and p['targets'] > 0]
                pas[s][f'pass_tertile_{nm}'] = dict(passes=len(sel), o2o_deficit_per_covered=(sum(p['o2o_deficit'] for p in sel)/max(1, sum(p['geometric_covered'] for p in sel))),
                                                    multi_GT_queries_per_target=sum(p['multi_GT_queries'] for p in sel)/max(1, sum(p['targets'] for p in sel)),
                                                    hung_IoU_lt_0_1_per_assigned=sum(p['hungarian_IoU_lt_0_1'] for p in sel)/max(1, sum(p['hungarian_assigned'] for p in sel)))
        val_high_unc = [r for r in R['val']['gt'] if RFm(r) and tert(r) == 2 and not r['covered_geom']]
        heur = dict(N_B_suggested=proto['AB_rule']['heuristics_only']['N_B_suggested'], train_p99_targets_per_pass=proto['AB_rule']['heuristics_only']['train_p99_targets_per_pass'],
                    val_uncovered_dense_RF=len(val_high_unc), val_uncovered_dense_tiny=sum(r['size'] == 'lt8px' for r in val_high_unc),
                    gate_reference=dict(TP=45, tiny_TP=30), note='heuristic opportunity estimate only; neither opens nor rejects the A/B by itself')
        write_once(RF/'COVERAGE_SUMMARY.json', dict(at=now(), passes=pas, taxonomy=tax, FP=fps, heuristics=heur, matcher=mcfg,
                                                     operating=dict({s: dict(TP=R[s]['metrics_T']['TP'], FP=R[s]['metrics_T']['FP'], recall=R[s]['metrics_T']['recall'], precision=R[s]['metrics_T']['precision'],
                                                                             tiny_recall=R[s]['metrics_T']['small_recall'], FP_per_image=R[s]['metrics_T']['FP_per_image'], AP50_95=R[s]['AP']['AP50_95']) for s in R}),
                                                     note='T_RF fitted on val40: val operating point is in-sample; train is in-sample to training. Unmatched/uncovered are relative to current annotations.'))
        write_once(RF/'UNCERTAINTY.json', U)
        print('M05-M08 COMPLETE', flush=True)


if __name__ == '__main__':
    main()
