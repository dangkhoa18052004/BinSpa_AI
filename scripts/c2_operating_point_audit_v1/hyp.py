"""Part 5: hypertrophic_scar at the detector level - AP breakdown (descriptive) and fold-wise matched-FP-budget comparison (locked).
  python -m scripts.c2_operating_point_audit_v1.hyp"""
import contextlib
import copy
import io
import numpy as np
from scripts.skin_multicondition_v1.evaluation.evaluator import coco_metrics, validate_predictions, mean_valid, iou
from .common import *

MODELS = ['B0']+CELLS
K = HYP


def coco_eval_hyp(coco, recs):
    """Same configuration as evaluator.coco_metrics; additionally returns AP75 for class 7 from the same precision tensor."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    res = validate_predictions(coco, recs, 500)
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = copy.deepcopy(coco)
        gt.createIndex()
        dt = gt.loadRes(copy.deepcopy(res))
        ev = COCOeval(gt, dt, 'bbox')
        ev.params.catIds = list(range(1, 9))
        ev.params.imgIds = sorted(i['id'] for i in coco['images'])
        ev.params.maxDets = [1, 10, 500]
        ev.evaluate()
        ev.accumulate()
    P = ev.eval['precision']
    out = dict(AP50_95=mean_valid(P[:, :, K, 0, 2]), AP50=mean_valid(P[0, :, K, 0, 2]), AP75=mean_valid(P[5, :, K, 0, 2]),
               AP_per_iou=[mean_valid(P[t, :, K, 0, 2]) for t in range(10)])
    ref = coco_metrics(coco, res, 500)['per_class'][LABELS[K]]
    assert abs(ref['AP50_95']-out['AP50_95']) < 1e-12 and abs(ref['AP50']-out['AP50']) < 1e-12
    out['AP_high_55_95'] = float(np.mean(out['AP_per_iou'][1:]))
    return out


def class_events(C, ids=None):
    ev = [e for e in C.events if e['cls'] == K and (ids is None or e['image_id'] in ids)]
    return ev


def curve(ev, gt, nimg):
    """Points at every distinct score boundary (inclusive threshold), descending."""
    ev = sorted(ev, key=lambda e: -e['score'])
    pts, tp, fp, i = [], 0, 0, 0
    while i < len(ev):
        s = ev[i]['score']
        while i < len(ev) and ev[i]['score'] == s:
            tp += ev[i]['TP']
            fp += 1-ev[i]['TP']
            i += 1
        pts.append(dict(threshold=s, TP=tp, FP=fp, recall=tp/gt, precision=tp/(tp+fp), FP_per_image=fp/nimg))
    return pts


def ap_allpoint(pts, gt):
    if not pts:
        return 0.
    r = np.array([0.]+[p['recall'] for p in pts])
    p = np.array([1.]+[p['precision'] for p in pts])
    for i in range(len(p)-2, -1, -1):
        p[i] = max(p[i], p[i+1])
    return float(np.sum((r[1:]-r[:-1])*p[1:]))


def counts_at(C, ids, t):
    """class-7 TP/FP over ids at inclusive threshold t (t = inf -> no prediction)."""
    tp = fp = 0
    if t == float('inf'):
        return 0, 0
    for iid in ids:
        scores, prefix = C.arrays[(iid, K)]
        j = np.searchsorted(scores, -t, side='right')
        tp += int(prefix[j][0])
        fp += int(prefix[j][1])
    return tp, fp


def select(C, fit, budget):
    scores = sorted({e['score'] for e in C.events if e['cls'] == K and e['image_id'] in set(fit)})
    cands = [float('inf')]+scores
    best, bkey, table = None, None, []
    for t in cands:
        tp, fp = counts_at(C, fit, t)
        feas = fp/len(fit) <= budget+EPS
        table.append((t, tp, fp, feas))
        if not feas:
            continue
        key = (tp, -fp, t)
        if bkey is None or key > bkey:
            best, bkey = (t, tp, fp), key
    return best, len(cands), sum(1 for x in table if x[3])


def main():
    with session('hyp'):
        assert_locked()
        rep = read_json(RF/'reference_reproduction.json')
        missing = [m for m in MODELS if not rep['checks']['recompose_from_raw']['per_model'].get(m) == '40/40'
                   or not rep['checks']['record_sha256']['files'][m]['ok'] or not rep['checks']['metrics_by_seed_csv']['per_model'][f'{m}|S0']['ok']]
        if missing or not rep['checks']['fold_thresholds']['per_model']['B0']['ok']:
            write_json(RF/'hyp_status.json', dict(status='INSUFFICIENT_EVIDENCE', missing=missing))
            print('HYP INSUFFICIENT', missing)
            return
        coco = read_json(VAL)
        ims = sorted(i['id'] for i in coco['images'])
        ids3 = set(i for i in ims if i not in S3_DROP)
        gt0 = sum(1 for a in coco['annotations'] if a['category_id'] == K+1)
        gt3 = sum(1 for a in coco['annotations'] if a['category_id'] == K+1 and a['image_id'] in ids3)
        gtbox = {a['id']: [a['bbox'][0], a['bbox'][1], a['bbox'][0]+a['bbox'][2], a['bbox'][1]+a['bbox'][3]] for a in coco['annotations']}
        Cs = {m: cache_of(m, coco) for m in MODELS}
        recs = {m: {r['image_id']: r for r in records(m)} for m in MODELS}

        # ---------------- A. descriptive (full val40, S0)
        apr, curves = [], {}
        for m in MODELS:
            a = coco_eval_hyp(coco, list(recs[m].values()))
            ev = class_events(Cs[m])
            pts = curve(ev, gt0, 40)
            curves[m] = pts
            ious = [float(iou([recs[m][e['image_id']]['predictions'][e['prediction_index']]['bbox_xyxy']], [gtbox[e['gt_id']]])[0, 0]) for e in ev if e['TP']]
            apr.append(dict(model=m, arm=m[0] if m != 'B0' else 'B0', seed=m[1:] if m != 'B0' else '', scope='S0 val40 detector top500',
                            AP50=a['AP50'], AP75=a['AP75'], AP50_95=a['AP50_95'], AP_high_55_95=a['AP_high_55_95'],
                            AP_op_project_IoU50=ap_allpoint(pts, gt0), predictions_top500=len(ev), TP_ceiling_top500=pts[-1]['TP'] if pts else 0,
                            FP_at_ceiling=pts[-1]['FP'] if pts else 0, mean_IoU_matched_TP=float(np.mean(ious)) if ious else None,
                            frac_TP_IoU_ge_075=float(np.mean([x >= .75 for x in ious])) if ious else None,
                            **{f'AP_iou{50+5*t}': a['AP_per_iou'][t] for t in range(10)}))
        base = next(r for r in apr if r['model'] == 'B0')
        keys = ['AP50', 'AP75', 'AP50_95', 'AP_high_55_95', 'AP_op_project_IoU50', 'TP_ceiling_top500', 'mean_IoU_matched_TP', 'frac_TP_IoU_ge_075']
        for r in apr:
            for k in keys:
                r[f'd_{k}_vs_B0'] = None if r[k] is None or base[k] is None else r[k]-base[k]
            if r['arm'] == 'B':
                a_ = next(x for x in apr if x['model'] == f"A{r['seed']}")
                for k in keys:
                    r[f'd_{k}_B_minus_A'] = None if r[k] is None or a_[k] is None else r[k]-a_[k]
        for arm in ARMS:
            g = [r for r in apr if r['arm'] == arm]
            row = dict(model=f'{arm}_mean', arm=arm, seed='mean', scope='S0 val40 detector top500')
            for k in list(g[0]):
                if k not in row and all(isinstance(x.get(k), (int, float)) and x.get(k) is not None for x in g):
                    row[k] = float(np.mean([x[k] for x in g]))
            apr.append(row)
        write_csv(RF/'hypertrophic_ap_breakdown.csv', apr)
        write_json(RF/'hyp_curves_val40.json', dict(note='descriptive only; project matching IoU 0.5; points at each distinct score boundary; no threshold is read from these curves',
                                                    GT=gt0, images=40, curves=curves))

        # ---------------- B. fold-wise matched FP budget (locked)
        F = folds()
        b0res = fold_results('B0')
        per_fold, per_img = [], {m: {} for m in MODELS+['B0_hist']}
        thr = {}
        for f in F:
            fit, held = f['fit_ids'], f['held_ids']
            th = b0res[f['name']]['thresholds'][K]
            tpb, fpb = counts_at(Cs['B0'], fit, th)
            budget = fpb/len(fit)
            thr[f['name']] = dict(B0_hist_threshold=th, B0_hist_fit_TP=tpb, B0_hist_fit_FP=fpb, budget_FP_per_image=budget, fit_images=len(fit), held_ids=held, models={})
            for iid in held:
                per_img['B0_hist'][iid] = counts_at(Cs['B0'], [iid], th)
            htp, hfp = counts_at(Cs['B0'], held, th)
            per_fold.append(dict(fold=f['name'], model='B0_hist', threshold=th, budget=budget, fit_TP=tpb, fit_FP=fpb, fit_FP_per_image=fpb/len(fit), held_TP=htp, held_FP=hfp, candidates=None, feasible=None))
            for m in MODELS:
                (t, tp, fp), ncand, nfeas = select(Cs[m], fit, budget)
                htp, hfp = counts_at(Cs[m], held, t)
                for iid in held:
                    per_img[m][iid] = counts_at(Cs[m], [iid], t)
                thr[f['name']]['models'][m] = dict(threshold='NO_PREDICTION' if t == float('inf') else t, fit_TP=tp, fit_FP=fp, fit_FP_per_image=fp/len(fit),
                                                   held_TP=htp, held_FP=hfp, candidates=ncand, feasible=nfeas)
                per_fold.append(dict(fold=f['name'], model=m if m != 'B0' else 'B0_refit', threshold='NO_PREDICTION' if t == float('inf') else t, budget=budget,
                                     fit_TP=tp, fit_FP=fp, fit_FP_per_image=fp/len(fit), held_TP=htp, held_FP=hfp, candidates=ncand, feasible=nfeas))
        assert all(len(v) == 40 for v in per_img.values())

        def pooled(m, ids, gt):
            tp = sum(per_img[m][i][0] for i in ids)
            fp = sum(per_img[m][i][1] for i in ids)
            return dict(TP=tp, FP=fp, FN=gt-tp, GT=gt, images=len(ids), recall=tp/gt, precision=tp/(tp+fp) if tp+fp else None, FP_per_image=fp/len(ids))
        M = {}
        rows = []
        for m in ['B0_hist']+MODELS:
            for s, ids, gt in (('S0', ims, gt0), ('S3', sorted(ids3), gt3)):
                M[(m, s)] = pooled(m, ids, gt)
                lab = 'B0_refit' if m == 'B0' else m
                rows.append(dict(model=lab, arm='B0' if m in ('B0', 'B0_hist') else m[0], seed='' if m in ('B0', 'B0_hist') else int(m[1:]), subset=s,
                                 procedure='historical B0_P0 merged-held threshold' if m == 'B0_hist' else 'matched FP budget refit on fit (this round)', **M[(m, s)]))
        for m in CELLS:
            for s in ('S0', 'S3'):
                r = next(x for x in rows if x['model'] == m and x['subset'] == s)
                b = M[('B0', s)]
                r.update(dTP_vs_B0_refit=r['TP']-b['TP'], dFP_per_image_vs_B0_refit=r['FP_per_image']-b['FP_per_image'],
                         dPrecision_vs_B0_refit=None if r['precision'] is None or b['precision'] is None else r['precision']-b['precision'])
                if m[0] == 'B':
                    a = M[(f'A{m[1:]}', s)]
                    r.update(dTP_B_minus_A=r['TP']-a['TP'], dFP_per_image_B_minus_A=r['FP_per_image']-a['FP_per_image'],
                             dPrecision_B_minus_A=None if r['precision'] is None or a['precision'] is None else r['precision']-a['precision'])
        for arm in ARMS:
            for s in ('S0', 'S3'):
                g = [x for x in rows if x['arm'] == arm and x['subset'] == s and x['seed'] != '']
                mr = dict(model=f'{arm}_mean', arm=arm, seed='mean', subset=s, procedure='mean over seeds')
                for k in g[0]:
                    if k not in mr and all(isinstance(x.get(k), (int, float)) and not isinstance(x.get(k), bool) and x.get(k) is not None for x in g):
                        mr[k] = float(np.mean([x[k] for x in g]))
                rows.append(mr)
        write_csv(RF/'matched_fp_held_metrics.csv', rows)
        write_csv(RF/'matched_fp_by_fold.csv', per_fold)
        p = RF/'thresholds_by_fold.json'
        d = read_json(p) if p.exists() else {}
        d['hyp_matched_fp'] = dict(note='class 7 only; budget = FP/image of B0 at its historical fold threshold on the 35 fit images; candidates = distinct fit scores + NO_PREDICTION; max fit TP s.t. FP/image <= budget; ties fewer FP then higher threshold',
                                   per_fold=thr)
        write_json(p, d)

        # ---------------- criterion
        def crit(arm):
            b = M[('B0', 'S0')]
            b3 = M[('B0', 'S3')]
            dtp = {s: M[(f'{arm}{s}', 'S0')]['TP']-b['TP'] for s in SEEDS}
            dfp = {s: M[(f'{arm}{s}', 'S0')]['FP_per_image']-b['FP_per_image'] for s in SEEDS}
            dpr = {s: None if M[(f'{arm}{s}', 'S0')]['precision'] is None or b['precision'] is None else M[(f'{arm}{s}', 'S0')]['precision']-b['precision'] for s in SEEDS}
            dtp3 = {s: M[(f'{arm}{s}', 'S3')]['TP']-b3['TP'] for s in SEEDS}
            mean = lambda v: None if any(x is None for x in v.values()) else float(np.mean(list(v.values())))
            c = dict(C1_mean_dTP_ge_3=ge(mean(dtp), 3), C2_ge2_seeds_dTP_pos=sum(pos(x) for x in dtp.values()) >= 2, C3_mean_dFP_per_image_le_0=le(mean(dfp), 0),
                     C4_mean_dPrecision_ge_0=ge(mean(dpr), 0), C5_mean_dTP_S3_pos=pos(mean(dtp3)))
            return dict(dTP=dtp, mean_dTP=mean(dtp), positive_seeds=sum(pos(x) for x in dtp.values()), dFP_per_image=dfp, mean_dFP_per_image=mean(dfp),
                        dPrecision=dpr, mean_dPrecision=mean(dpr), dTP_S3=dtp3, mean_dTP_S3=mean(dtp3), conditions=c, signal=all(c.values()))
        cB, cA = crit('B'), crit('A')
        ba = {s: M[(f'B{s}', 'S0')]['TP']-M[(f'A{s}', 'S0')]['TP'] for s in SEEDS}
        attrib = dict(dTP_B_minus_A=ba, mean=float(np.mean(list(ba.values()))), positive=sum(pos(x) for x in ba.values()))
        attrib['POOL_ATTRIBUTABLE'] = cB['signal'] and not cA['signal'] and ge(attrib['mean'], 3) and attrib['positive'] >= 2
        verdict = 'HYPERTROPHIC_SIGNAL_ONLY' if cB['signal'] else 'NO_USEFUL_OPERATING_POINT_GAIN'
        write_json(RF/'hyp_status.json', dict(at=now(), status='COMPLETE', B0_refit=M[('B0', 'S0')], B0_hist=M[('B0_hist', 'S0')], B0_refit_S3=M[('B0', 'S3')],
                                              criterion_B=cB, criterion_A=cA, attribution=attrib, verdict=verdict))
        print('HYP', verdict, 'B', cB['dTP'], cB['conditions'], 'A', cA['dTP'], cA['conditions'], flush=True)


if __name__ == '__main__':
    main()
