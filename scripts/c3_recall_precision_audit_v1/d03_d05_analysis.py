"""D03-D05: FN/FP decomposition by stage, confusion, counterfactuals, score bands, seed overlap, group bootstrap, VAL38.

Follows configs/c3_recall_precision_audit_v1/AUDIT_PROTOCOL.json (hash checked). No threshold refit or selection.
"""
from .core import *
import csv
from collections import Counter, defaultdict

FN_ORDER = ['MATCH_COMPETITION', 'BELOW_THRESHOLD', 'SELECTOR_REMOVED', 'NMS_REMOVED', 'ROUTING_REMOVED', 'WRONG_CLASS_CANDIDATE',
            'LOCALIZATION_NEAR_MISS', 'NO_MATCHING_CACHED_PROPOSAL']
NO_SAME_CLASS = {'WRONG_CLASS_CANDIDATE', 'LOCALIZATION_NEAR_MISS', 'NO_MATCHING_CACHED_PROPOSAL'}
FP_ORDER = ['DUPLICATE_ON_MATCHED_SAME_CLASS_GT', 'OVERLAP_OTHER_CLASS_GT', 'NEAR_GT_MISLOCALIZED', 'UNMATCHED_UNVERIFIED']
MULT = [.25, .5, .75, 1.]
GROUPS = dict(papule=lambda c, s: c == 2, tiny_RF=lambda c, s: c in RF_CLASSES and s == 'lt8px', hypertrophic=lambda c, s: c == 7,
              atrophic=lambda c, s: c == 6, RF_all=lambda c, s: c in RF_CLASSES, nodule=lambda c, s: c == 4, all=lambda c, s: True)


def side1280(b, im):
    return float(np.sqrt(max(b[2]-b[0], 0)*max(b[3]-b[1], 0))*1280/max(im['width'], im['height']))


def band(r):
    return 'ge1.00t' if r >= 1 else '0.75-1t' if r >= .75 else '0.50-0.75t' if r >= .5 else '0.25-0.50t' if r >= .25 else 'lt0.25t'


def nontarget():
    out = defaultdict(list)
    for r in csv.DictReader((ROOT/'reports/c2_label_lineage_audit_v1/annotation_lineage.csv').open(encoding='utf8')):
        if r['split'] == 'val' and r['target'] == 'False' and r['source_label'] in ('nevus', 'other'):
            out[int(r['source_id'])].append(dict(id=r['annotation_id'], label=r['source_label'], box=json.loads(r['poly_bbox_raw'])))
    return out


def inside_frac(p, boxes):
    p = np.asarray(p); b = np.asarray(boxes).reshape(-1, 4)
    lo = np.maximum(p[:2], b[:, :2]); hi = np.minimum(p[2:], b[:, 2:]); inter = np.maximum(hi-lo, 0).prod(1)
    a = max((p[2]-p[0])*(p[3]-p[1]), 1e-12)
    return inter/a


def op_stats(cache, th, ids):
    """Per class TP/FP and matched ids for operating predictions at threshold map th (same Cache matching)."""
    tp = Counter(); fp = Counter(); matched = set(); fpev = []
    ids = set(ids)
    for e in cache.events:
        if e['image_id'] not in ids: continue
        if e['score'] >= th[e['image_id']][e['cls']]:
            if e['TP']: tp[e['cls']] += 1; matched.add(e['gt_id'])
            else: fp[e['cls']] += 1; fpev.append(e)
    return tp, fp, matched, fpev


def above_records(traces, idx_key, th, ims):
    recs = []
    for im in ims:
        t = traces[im['id']]; pp = t['pp']; idx = range(len(pp)) if idx_key == 'routed' else t[idx_key]
        sel = sorted([i for i in idx if pp[i]['detector_score'] >= th[im['id']][pp[i]['class_id']]], key=lambda i: -pp[i]['detector_score'])
        recs.append(record(im['id'], im['width'], im['height'], pp, sel))
    return recs


def boot(groups_num, groups_den, rng, reps=2000):
    """Group bootstrap of a ratio sum(num)/sum(den) over 8 groups."""
    g = sorted(groups_den); n = np.array([groups_num.get(k, 0) for k in g], float); d = np.array([groups_den[k] for k in g], float)
    vals = []
    for _ in range(reps):
        pick = rng.integers(0, len(g), len(g)); dd = d[pick].sum()
        vals.append(n[pick].sum()/dd if dd else np.nan)
    v = np.array(vals); v = v[np.isfinite(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [None, None]


def boot_delta(per_group, rng, reps=2000):
    g = sorted(per_group); x = np.array([per_group[k] for k in g], float)
    v = [x[rng.integers(0, len(g), len(g))].sum() for _ in range(reps)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def analyze_seed(s, coco, ims, gts, NT, group, check):
    traces, records = build_seed(s, coco, ims)
    hm = held_thresholds(s); cache = Cache(coco, records)
    matched = cache.matched_ids(hm)
    imd = {im['id']: im for im in ims}
    fn_rows = []; fp_rows = []; conf = Counter(); conf_fn = Counter(); prop = []
    for im in ims:
        check(); iid = im['id']; tr = traces[iid]; pp = tr['pp']; rem = tr['removed']; th = hm[iid]
        G = gts.get(iid, []); gb = np.array([g['box'] for g in G], float).reshape(-1, 4)
        B = boxes(pp); C = np.array([p['class_id'] for p in pp]); S = np.array([p['detector_score'] for p in pp])
        inS1 = np.zeros(len(pp), bool); inS1[tr['S1']] = True; inN = np.zeros(len(pp), bool); inN[tr['NMS']] = True
        thr = np.array([th[c] for c in C]); op = inS1 & (S >= thr)
        I = iou(B, gb) if len(G) else np.zeros((len(pp), 0))
        RB = boxes(rem); RC = np.array([p['class_id'] for p in rem]); RS = np.array([p['detector_score'] for p in rem])
        RI = iou(RB, gb) if len(G) and len(rem) else np.zeros((len(rem), len(G)))
        q = query_level(s, im)
        QB = np.vstack([t['boxes'] for t in q]); QP = np.vstack([t['prob'] for t in q])
        QI = iou(QB, gb) if len(G) else np.zeros((len(QB), 0))
        wins = [t['window'] for t in q][1:]
        for j, g in enumerate(G):
            k = g['cls']; t = th[k]; col = I[:, j]; rcol = RI[:, j] if len(rem) else np.zeros(0)
            same = (C == k) & (col >= .5); rsame = (RC == k) & (rcol >= .5) if len(rem) else np.zeros(0, bool)
            other = (C != k) & (col >= .5); rother = (RC != k) & (rcol >= .5) if len(rem) else np.zeros(0, bool)
            maxiou = max(float(col.max()) if len(col) else 0., float(rcol.max()) if len(rcol) else 0.)
            qcol = QI[:, j]; qhit = qcol >= .5
            qsame = float(QP[qhit, k].max()) if qhit.any() else 0.
            qany = float(QP[qhit].max()) if qhit.any() else 0.
            qany_cls = int(QP[qhit].max(0).argmax()) if qhit.any() else -1
            row_common = dict(seed=s, annotation_id=g['id'], image_id=iid, group=group[iid], class_id=k, label=LABELS[k], size=g['size'],
                              side1280=round(g['side1280'], 3), threshold=t, VAL38=iid not in VAL38_DROP)
            prop.append(dict(**row_common, TP=g['id'] in matched, raw_same=bool(same.any() or rsame.any()), raw_routed_same=bool(same.any()),
                             raw_any=bool((col >= .5).any() or (rcol >= .5).any()), query_same_gt_floor=qsame >= .001, query_any=bool(qhit.any())))
            if g['id'] in matched: continue
            if (same & op).any(): prim = 'MATCH_COMPETITION'
            elif (same & inS1).any(): prim = 'BELOW_THRESHOLD'
            elif (same & inN).any(): prim = 'SELECTOR_REMOVED'
            elif same.any(): prim = 'NMS_REMOVED'
            elif rsame.any(): prim = 'ROUTING_REMOVED'
            elif other.any() or rother.any(): prim = 'WRONG_CLASS_CANDIDATE'
            elif maxiou >= .1: prim = 'LOCALIZATION_NEAR_MISS'
            else: prim = 'NO_MATCHING_CACHED_PROPOSAL'
            def best(mask, src=S, cc=col):
                return (float(src[mask].max()), float(cc[mask][src[mask].argmax()])) if mask.any() else (None, None)
            s1s, s1i = best(same & inS1); ns, ni = best(same & inN); rs, ri = best(same); xs, xi = best(rsame, RS, rcol) if len(rem) else (None, None)
            oc = other & True
            if oc.any():
                jj = np.where(oc)[0][S[oc].argmax()]; wc, wsc, wop = int(C[jj]), float(S[jj]), bool(op[jj])
            elif len(rem) and rother.any():
                jj = np.where(rother)[0][RS[rother].argmax()]; wc, wsc, wop = int(RC[jj]), float(RS[jj]), False
            else: wc, wsc, wop = -1, None, False
            inside = [w for w in wins if w[0] <= g['box'][0] and w[1] <= g['box'][1] and w[2] >= g['box'][2] and w[3] >= g['box'][3]]
            side_src = np.sqrt((g['box'][2]-g['box'][0])*(g['box'][3]-g['box'][1]))
            tile_side = max((side_src*1280/max(w[2]-w[0], w[3]-w[1]) for w in inside), default=None)
            fn_rows.append(dict(**row_common, primary=prim, score_ratio_S1=round(s1s/t, 5) if s1s is not None else None,
                                band_S1=band(s1s/t) if s1s is not None else '', best_S1_score=s1s, best_S1_IoU=s1i, best_NMS_score=ns, best_NMS_IoU=ni,
                                best_routed_score=rs, best_routed_IoU=ri, best_removed_score=xs, best_removed_IoU=xi,
                                stage_hit_score_sufficient=bool(prim in ('SELECTOR_REMOVED', 'NMS_REMOVED') and rs is not None and rs >= t or prim == 'ROUTING_REMOVED' and xs is not None and xs >= t),
                                flag_S1=bool((same & inS1).any()), flag_NMS=bool((same & inN).any()), flag_routed=bool(same.any()), flag_removed=bool(rsame.any()),
                                flag_wrong_class=bool(other.any() or rother.any()), wrong_class=LABELS[wc] if wc >= 0 else '', wrong_class_score=wsc,
                                wrong_class_operating_FP=wop, max_observed_IoU_any=round(maxiou, 4),
                                query_same_prob=round(qsame, 6), query_same_ratio=round(qsame/t, 5), query_any_hit=bool(qhit.any()),
                                query_any_prob=round(qany, 6), query_any_class=LABELS[qany_cls] if qany_cls >= 0 else '', query_max_IoU=round(float(qcol.max()) if len(qcol) else 0., 4),
                                inside_tile1920=bool(inside), side_tile_input=round(tile_side, 3) if tile_side else None))
        # FP
        rec = records[[r['image_id'] for r in records].index(iid)]
        evs = [e for e in cache.events if e['image_id'] == iid and not e['TP'] and e['score'] >= th[e['cls']]]
        nt = NT.get(iid, []); ntb = np.array([n['box'] for n in nt], float).reshape(-1, 4)
        for e in evs:
            p = rec['predictions'][e['prediction_index']]; pb = np.array([p['bbox_xyxy']])
            gi = iou(pb, gb)[0] if len(G) else np.zeros(0)
            dup = [j for j, g in enumerate(G) if g['cls'] == e['cls'] and gi[j] >= .5 and g['id'] in matched]
            oth = [j for j, g in enumerate(G) if g['cls'] != e['cls'] and gi[j] >= .5]
            near = [j for j in range(len(G)) if .1 <= gi[j] < .5]
            kind = FP_ORDER[0] if dup else FP_ORDER[1] if oth else FP_ORDER[2] if near else FP_ORDER[3]
            ntx = iou(pb, ntb)[0] if len(nt) else np.zeros(0); nti = inside_frac(p['bbox_xyxy'], ntb) if len(nt) else np.zeros(0)
            ntk = int(np.argmax(np.maximum(ntx, nti))) if len(nt) else -1
            ntflag = bool(len(nt) and (ntx[ntk] >= .1 or nti[ntk] >= .8))
            jj = (oth or near or [None])[0] if not dup else dup[0]
            fp_rows.append(dict(seed=s, image_id=iid, group=group[iid], prediction_index=e['prediction_index'], source=p['source'], raw_index=p['raw_index'],
                                tile_id=p['tile_id'], class_id=e['cls'], label=LABELS[e['cls']], score=e['score'], threshold=th[e['cls']], score_ratio=round(e['score']/th[e['cls']], 5),
                                pred_side1280=round(side1280(p['bbox_xyxy'], im), 3), pred_tiny=side1280(p['bbox_xyxy'], im) < 8, kind=kind,
                                max_GT_IoU=round(float(gi.max()), 4) if len(gi) else 0., nearest_GT_label=LABELS[G[jj]['cls']] if jj is not None else '',
                                nearest_GT_FN=bool(jj is not None and G[jj]['id'] not in matched), nonTarget_overlap=ntflag,
                                nonTarget_label=nt[ntk]['label'] if ntflag else '', VAL38=iid not in VAL38_DROP, bbox_xyxy=json.dumps([round(v, 2) for v in p['bbox_xyxy']])))
        # class-agnostic one-to-one confusion on operating predictions
        order = sorted([i for i in tr['S1'] if op[i]], key=lambda i: -S[i]); used = set()
        for i in order:
            cand = [j for j in range(len(G)) if j not in used and I[i, j] >= .5]
            if not cand: conf[(C[i], -1)] += 1; continue
            j = max(cand, key=lambda v: I[i, v]); used.add(j); conf[(C[i], G[j]['cls'])] += 1
            if G[j]['id'] not in matched and C[i] != G[j]['cls']: conf_fn[(C[i], G[j]['cls'])] += 1
        for j, g in enumerate(G):
            if j not in used: conf[(-1, g['cls'])] += 1
    # counterfactuals at the same thresholds
    ids = [im['id'] for im in ims]; base_tp, base_fp, base_m, _ = op_stats(cache, hm, ids)
    cf = {}
    for name, key in [('NMS_keep_without_S1', 'NMS'), ('routed_raw_without_NMS', 'routed')]:
        c2 = Cache(coco, above_records(traces, key, hm, ims)); tp, fpc, m, _ = op_stats(c2, hm, ids)
        gains = sorted(m-base_m); losses = sorted(base_m-m)
        pg = defaultdict(float)
        for a in gains: pg[group[cache.ann[a]['image_id']]] += 1
        for a in losses: pg[group[cache.ann[a]['image_id']]] -= 1
        fpg = defaultdict(float)
        for e in c2.events:
            if not e['TP'] and e['score'] >= hm[e['image_id']][e['cls']]: fpg[group[e['image_id']]] += 1
        for e in cache.events:
            if not e['TP'] and e['score'] >= hm[e['image_id']][e['cls']]: fpg[group[e['image_id']]] -= 1
        T = sum(tp.values()); F = sum(fpc.values()); T0 = sum(base_tp.values()); F0 = sum(base_fp.values())
        cf[name] = dict(TP=T, FP=F, delta_TP=T-T0, delta_FP=F-F0, gained_GT=len(gains), lost_GT=len(losses), precision=T/(T+F), base_precision=T0/(T0+F0),
                        per_class_delta_TP={LABELS[k]: tp[k]-base_tp[k] for k in range(8)}, per_class_delta_FP={LABELS[k]: fpc[k]-base_fp[k] for k in range(8)},
                        gained_ids=gains[:2000], lost_ids=losses, per_group_delta_TP=dict(pg), per_group_delta_FP=dict(fpg))
    # score bands
    bands = {}
    for m_ in MULT:
        th = {i: [v*m_ for v in hm[i]] for i in hm}
        tp, fpc, mm, fpev = op_stats(cache, th, ids)
        tinyrf_tp = sum(1 for a in mm if cache.ann[a]['cls'] in RF_CLASSES and cache.ann[a]['size'] == 'lt8px')
        rec_by = {r['image_id']: r for r in records}
        tinyrf_fp = sum(1 for e in fpev if e['cls'] in RF_CLASSES and side1280(rec_by[e['image_id']]['predictions'][e['prediction_index']]['bbox_xyxy'], imd[e['image_id']]) < 8)
        tinyrf_tp_tinybox = 0
        for e in cache.events:
            if e['TP'] and e['score'] >= th[e['image_id']][e['cls']] and e['cls'] in RF_CLASSES and side1280(rec_by[e['image_id']]['predictions'][e['prediction_index']]['bbox_xyxy'], imd[e['image_id']]) < 8:
                tinyrf_tp_tinybox += 1
        bands[m_] = dict(per_class={LABELS[k]: dict(TP=tp[k], FP=fpc[k]) for k in range(8)}, TP=sum(tp.values()), FP=sum(fpc.values()),
                         tiny_RF_GT_TP=tinyrf_tp, tiny_RF_predbox_TP=tinyrf_tp_tinybox, tiny_RF_predbox_FP=tinyrf_fp,
                         RF_TP=sum(tp[k] for k in RF_CLASSES), RF_FP=sum(fpc[k] for k in RF_CLASSES))
    return dict(fn=fn_rows, fp=fp_rows, conf=conf, conf_fn=conf_fn, prop=prop, cf=cf, bands=bands, matched=matched, cache=cache, hm=hm)


def summarize_fn(rows, prop, scope_ids, group):
    out = {}
    for gname, f in GROUPS.items():
        rr = [r for r in rows if f(r['class_id'], r['size']) and r['image_id'] in scope_ids]
        gt = [p for p in prop if f(p['class_id'], p['size']) and p['image_id'] in scope_ids]
        c = Counter(r['primary'] for r in rr); n = len(rr)
        imgs = {k: len({r['image_id'] for r in rr if r['primary'] == k}) for k in FN_ORDER}
        no_same = sum(c[k] for k in NO_SAME_CLASS)
        bt = Counter(r['band_S1'] for r in rr if r['primary'] == 'BELOW_THRESHOLD')
        wc = Counter((r['label'], r['wrong_class']) for r in rr if r['primary'] == 'WRONG_CLASS_CANDIDATE')
        out[gname] = dict(GT=len(gt), FN=n, images_with_FN=len({r['image_id'] for r in rr}),
                          primary={k: dict(n=c[k], share=c[k]/n if n else None, images=imgs[k]) for k in FN_ORDER},
                          no_same_class_hit=dict(n=no_same, share=no_same/n if n else None, images=len({r['image_id'] for r in rr if r['primary'] in NO_SAME_CLASS})),
                          below_threshold_bands=dict(bt), wrong_class_pairs={f'{a}->{b}': v for (a, b), v in wc.most_common(8)},
                          query_same_hit_among_no_same=sum(1 for r in rr if r['primary'] in NO_SAME_CLASS and r['query_same_prob'] >= .001),
                          query_any_among_NO_PROPOSAL=sum(1 for r in rr if r['primary'] == 'NO_MATCHING_CACHED_PROPOSAL' and r['query_any_hit']),
                          proposal_recall=dict(same_observed=sum(p['raw_same'] for p in gt)/len(gt) if gt else None,
                                               same_routed=sum(p['raw_routed_same'] for p in gt)/len(gt) if gt else None,
                                               any_observed=sum(p['raw_any'] for p in gt)/len(gt) if gt else None,
                                               same_query_ge_floor=sum(p['query_same_gt_floor'] for p in gt)/len(gt) if gt else None,
                                               any_query=sum(p['query_any'] for p in gt)/len(gt) if gt else None),
                          stage_hit_score_sufficient=sum(r['stage_hit_score_sufficient'] for r in rr))
    return out


def main():
    lock = CF/'AUDIT_PROTOCOL.json'; assert read_json(RF/'AUDIT_PROTOCOL.sha256.json')['sha256'] == sha(lock)
    assert read_json(RF/'REFERENCE_REPRODUCTION.json')['status'] == 'PASS'
    assert not (RF/'FN_BY_ANNOTATION.csv').exists()
    with session('D03_D05_analysis') as check:
        coco, ims = load_coco(); gts = gt_table(coco, ims); _, group, fold = folds(); NT = nontarget()
        ids40 = {im['id'] for im in ims}; ids38 = ids40-set(VAL38_DROP)
        R = {}; fn_all = []; fp_all = []; prop_all = []; conf_rows = []
        for s in SEEDS:
            R[s] = analyze_seed(s, coco, ims, gts, NT, group, check); fn_all += R[s]['fn']; fp_all += R[s]['fp']; prop_all += R[s]['prop']
            base = read_json(RF/'REFERENCE_REPRODUCTION.json')['seeds'][str(s)]
            assert len(R[s]['fn']) == base['FN'] and len(R[s]['fp']) == base['FP'], 'FN/FP totals must equal baseline'
            for (pc, gc), v in sorted(R[s]['conf'].items()):
                conf_rows.append(dict(seed=s, pred_class=LABELS[pc] if pc >= 0 else 'none', GT_class=LABELS[gc] if gc >= 0 else 'none', count=v,
                                      of_which_GT_is_FN_in_main=R[s]['conf_fn'].get((pc, gc), 0)))
            print('seed', s, 'FN', len(R[s]['fn']), 'FP', len(R[s]['fp']), flush=True)
        write_csv(RF/'FN_BY_ANNOTATION.csv', fn_all, list(fn_all[0]))
        write_csv(RF/'FP_BY_PREDICTION.csv', fp_all, list(fp_all[0]))
        write_csv(RF/'CONFUSION_DIAGNOSTIC.csv', conf_rows, list(conf_rows[0]))
        rng = np.random.default_rng(2026)
        fn_sum = dict(at=now(), protocol_sha256=sha(lock), per_seed={}, VAL38={}, bootstrap={})
        for s in SEEDS:
            fn_sum['per_seed'][str(s)] = summarize_fn(R[s]['fn'], R[s]['prop'], ids40, group)
            fn_sum['VAL38'][str(s)] = summarize_fn(R[s]['fn'], R[s]['prop'], ids38, group)
            bt = {}
            for gname in ['papule', 'tiny_RF', 'RF_all', 'hypertrophic', 'atrophic']:
                f = GROUPS[gname]; rr = [r for r in R[s]['fn'] if f(r['class_id'], r['size'])]
                den = Counter(group[r['image_id']] for r in rr); den.update({g: 0 for g in set(group.values())})
                den = {g: v for g, v in den.items()}
                bt[gname] = dict(BELOW_THRESHOLD_share_CI=boot(Counter(group[r['image_id']] for r in rr if r['primary'] == 'BELOW_THRESHOLD'), den, rng),
                                 no_same_class_share_CI=boot(Counter(group[r['image_id']] for r in rr if r['primary'] in NO_SAME_CLASS), den, rng),
                                 wrong_class_share_CI=boot(Counter(group[r['image_id']] for r in rr if r['primary'] == 'WRONG_CLASS_CANDIDATE'), den, rng))
            fn_sum['bootstrap'][str(s)] = bt
        # papule TP lost vs C2 historical: primary group in C3
        gtcsv = list(csv.DictReader((CONT/'GT_seed_stability.csv').open(encoding='utf8')))
        c2tp = {int(r['annotation_id']) for r in gtcsv if r['TP_C2_historical'] == 'True'}
        fn_sum['papule_lost_vs_C2_historical'] = {str(s): dict(Counter(r['primary'] for r in R[s]['fn'] if r['class_id'] == 2 and r['annotation_id'] in c2tp),
                                                               gained=sum(1 for a in R[s]['matched'] if R[s]['cache'].ann[a]['cls'] == 2 and a not in c2tp)) for s in SEEDS}
        fn_sum['note'] = 'shares over FN of the target group; 3 seeds are not 3 cohorts; query-level is a diagnostic bound beyond the native top500 cut'
        write_once(RF/'FN_SUMMARY.json', fn_sum)
        # FP summary
        fps = dict(at=now(), per_seed={})
        for s in SEEDS:
            rr = R[s]['fp']; d = {}
            for gname in ['all', 'papule', 'RF_all', 'hypertrophic', 'atrophic', 'nodule']:
                f = GROUPS[gname]; x = [r for r in rr if f(r['class_id'], 'any')]
                d[gname] = dict(FP=len(x), kinds={k: sum(r['kind'] == k for r in x) for k in FP_ORDER}, nonTarget_overlap=sum(r['nonTarget_overlap'] for r in x),
                                other_class_GT_labels=dict(Counter(r['nearest_GT_label'] for r in x if r['kind'] == 'OVERLAP_OTHER_CLASS_GT').most_common(8)),
                                other_class_GT_is_FN=sum(r['nearest_GT_FN'] for r in x if r['kind'] == 'OVERLAP_OTHER_CLASS_GT'),
                                pred_tiny=sum(r['pred_tiny'] for r in x), bands=dict(Counter(band(r['score_ratio']) for r in x)),
                                images=len({r['image_id'] for r in x}), by_source=dict(Counter(r['source'] for r in x)))
            fps['per_seed'][str(s)] = d
        # FP recurring across seeds (same class, IoU>=.5 to an FP of another seed)
        rec = Counter()
        for r in R[2026]['fp']:
            b = json.loads(r['bbox_xyxy']); n = 0
            for s in [43, 44]:
                cand = [json.loads(x['bbox_xyxy']) for x in R[s]['fp'] if x['image_id'] == r['image_id'] and x['class_id'] == r['class_id']]
                if cand and iou([b], cand).max() >= .5: n += 1
            rec[n] += 1
        fps['seed2026_FP_recurring_in_other_seeds'] = {f'{k}_of_2': v for k, v in sorted(rec.items())}
        write_once(RF/'FP_SUMMARY.json', fps)
        # counterfactuals and bands
        cfo = {}
        for s in SEEDS:
            cfo[str(s)] = {}
            for name, c in R[s]['cf'].items():
                cfo[str(s)][name] = {k: v for k, v in c.items() if k not in ('gained_ids', 'lost_ids', 'per_group_delta_TP', 'per_group_delta_FP')}
                cfo[str(s)][name]['delta_TP_group_CI'] = boot_delta(c['per_group_delta_TP'], rng) if c['per_group_delta_TP'] else [0, 0]
                cfo[str(s)][name]['delta_FP_group_CI'] = boot_delta(c['per_group_delta_FP'], rng) if c['per_group_delta_FP'] else [0, 0]
                cfo[str(s)][name]['lost_ids'] = c['lost_ids']
        write_once(RF/'COUNTERFACTUALS.json', dict(at=now(), rule='same held thresholds, Cache re-matching; gains/losses by GT id', results=cfo))
        band_rows = []
        for s in SEEDS:
            B = R[s]['bands']
            for k in [*LABELS, 'ALL', 'RF_all', 'tiny_RF(pred box<8)']:
                for a, b in zip(MULT[1:][::-1]+[None], MULT[::-1]):
                    pass
                for m_ in MULT:
                    if k in LABELS: tp, fpc = B[m_]['per_class'][k]['TP'], B[m_]['per_class'][k]['FP']
                    elif k == 'ALL': tp, fpc = B[m_]['TP'], B[m_]['FP']
                    elif k == 'RF_all': tp, fpc = B[m_]['RF_TP'], B[m_]['RF_FP']
                    else: tp, fpc = B[m_]['tiny_RF_predbox_TP'], B[m_]['tiny_RF_predbox_FP']
                    band_rows.append(dict(seed=s, group=k, multiplier=m_, TP=tp, FP=fpc, tiny_RF_GT_TP=B[m_]['tiny_RF_GT_TP'] if k in ('RF_all', 'tiny_RF(pred box<8)') else ''))
        for r in band_rows:
            hi = next(x for x in band_rows if x['seed'] == r['seed'] and x['group'] == r['group'] and x['multiplier'] == 1.)
            dt, df = r['TP']-hi['TP'], r['FP']-hi['FP']
            r.update(marginal_TP_vs_t=dt, marginal_FP_vs_t=df, marginal_precision_vs_t=round(dt/(dt+df), 5) if dt+df else None,
                     precision=round(r['TP']/(r['TP']+r['FP']), 5) if r['TP']+r['FP'] else None)
        write_csv(RF/'SCORE_BANDS.csv', band_rows, list(band_rows[0]))
        # seed overlap
        ov = []; fnmap = {s: {r['annotation_id']: r['primary'] for r in R[s]['fn']} for s in SEEDS}
        for p in [x for x in prop_all if x['seed'] == 2026]:
            a = p['annotation_id']; prims = [fnmap[s].get(a, 'TP') for s in SEEDS]
            nfn = sum(x != 'TP' for x in prims)
            ov.append(dict(annotation_id=a, image_id=p['image_id'], group=p['group'], class_id=p['class_id'], label=p['label'], size=p['size'], VAL38=p['VAL38'],
                           FN_seeds=nfn, **{f'primary_seed{s}': fnmap[s].get(a, 'TP') for s in SEEDS},
                           same_primary_all_FN_seeds=len({x for x in prims if x != 'TP'}) == 1 if nfn else ''))
        write_csv(RF/'SEED_ERROR_OVERLAP.csv', ov, list(ov[0]))
        print('D03-D05 tables COMPLETE', flush=True)


if __name__ == '__main__':
    main()
