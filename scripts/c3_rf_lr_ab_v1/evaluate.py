"""CPU-only evaluation (CUDA_VISIBLE_DEVICES=-1). Modes:

--reference : A only. Rebuild detector + C3 records from A raw cache and refit the same threshold searches; everything
              must equal historical artifacts exactly (A reuse condition). Writes REFERENCE_REPRODUCTION.json.
--final     : A and B with identical code paths; gates and decision per configs/c3_rf_lr_ab_v1/PROTOCOL.json.
Searches reuse the unchanged historical functions (nb2 evaluate_01.search, c3_inference_policy_v1 search.T1).
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import argparse
from collections import defaultdict
import numpy as np
from .common import *
from scripts.c3_inference_policy_v1.backend import Cache, load_raw, merge_trace, record, subset, coco_metrics, validate_predictions, THRESHOLDS, anchored_results
from scripts.c3_inference_policy_v1.selector import source_budget
import scripts.c3_inference_policy_v1.search as c3search
import scripts.nb2_rfdetr_context_v1.evaluate_01 as hsearch
from scripts.post_pilot_inference_audit_v1.engine import unpack
from scripts.post_pilot_inference_audit_v1.grid import p0_windows
from scripts.skin_multicondition_v1.evaluation.evaluator import iou
from scripts.skin_multicondition_v1.error_analysis import size_bin
c3search.RF = RF; hsearch.OUT = RF   # provenance binding only (protocol_lock.json of this round); sources unchanged
EPS = 1e-12
KEYS = ['TP', 'FP', 'FN', 'GT', 'recall', 'small_recall', 'precision', 'FP_per_image', 'macro_F1']
BUDGETS = [10, 20, 30, 40, 50, 60]
PROTECT = {2: 'papule', 4: 'nodule', 6: 'atrophic_scar', 7: 'hypertrophic_scar'}


def nb2_raw(folder, im):
    with np.load(folder/f'{im["id"]}.npz', allow_pickle=False) as z:
        assert z['windows'].tolist() == [list(w) for w in p0_windows(im['width'], im['height'])]
        pp = unpack(z)
    for i, p in enumerate(pp):
        assert 0 <= p['class_id'] < 8 and p['detector_score'] >= .001
        b = p['bbox_xyxy']; assert np.isfinite(b).all() and 0 <= b[0] < b[2] <= im['width'] and 0 <= b[1] < b[3] <= im['height']
        p.update(source='NB2', raw_index=i)
    return pp


def build_records(folder, coco, with_system=True):
    det, sys_, full, traces = [], [], [], {}
    for im in sorted(coco['images'], key=lambda i: i['id']):
        iid = im['id']; main = nb2_raw(folder, im)
        keep, cap, top = merge_trace(main); det.append(record(iid, im['width'], im['height'], main, top))
        if not with_system: continue
        bo = load_raw('B0', iid, im)
        pp = [p for p in main if p['class_id'] != 4]+[p for p in bo if p['class_id'] == 4]
        keep, cap, top = merge_trace(pp); chosen, meta = source_budget(pp, keep, 1)
        rec = record(iid, im['width'], im['height'], pp, chosen)
        assert all((p['source'] == 'B0') == (p['class_id'] == 4) for p in rec['predictions'])
        sys_.append(rec); full.append(record(iid, im['width'], im['height'], pp, keep)); traces[iid] = dict(predictions=pp, NMS=keep, S1=chosen, meta=meta)
    return det, sys_, full, traces


def core(r):
    return [(p['bbox_xyxy'], p['class_id'], p['detector_score']) for p in r['predictions']]


class Ctx:
    def __init__(self):
        self.coco = read_json(DATA/'coco/val.json'); self.ims = sorted(self.coco['images'], key=lambda i: i['id']); self.ids = [i['id'] for i in self.ims]
        self.scopes = dict(VAL40=self.ids, VAL38=[i for i in self.ids if i not in VAL38_DROP])
        self.folds = read_json(FOLDS)['folds']; self.anchors = anchored_results(self.folds)
        self.group = {i: f['group'] for f in self.folds for i in f['held_ids']}
        self.b0 = Cache(self.coco, read_jsonl(ROOT/'reports/full_train_lr_pilot_v1/validation/B0/predictions.jsonl'))
        self.c2h = Cache(self.coco, read_jsonl(OLD_C3/'predictions/C2_S0.jsonl'))
        self.splits = [('full', self.ids, [])]+[(f['name'], f['fit_ids'], f['held_ids']) for f in self.folds]


def fit_detector(ctx, recs, cache, tag):
    res = {}
    for name, fit, held in ctx.splits:
        assert not set(fit) & set(held)
        res[name] = hsearch.search(ctx.coco, recs, cache, ctx.b0, fit, held, RF/f'threshold_search/{tag}_detector_{name}', None)
    return res


def fit_system(ctx, recs, cache, tag):
    res = {}
    for name, fit, held in ctx.splits:
        out0 = RF/f'threshold_search/{tag}_C3T0_{name}'
        hsearch.search(ctx.coco, recs, cache, ctx.b0, fit, held, out0, {4: ctx.anchors[name]['thresholds'][4]})
        reference = ctx.c2h.metrics(ctx.anchors[name]['thresholds'], fit)
        r = c3search.T1(ctx.coco, cache, ctx.b0, fit, held, RF/f'threshold_search/{tag}_C3T1_{name}', out0/'grids.json', reference)
        assert r['thresholds'][4] == ctx.anchors[name]['thresholds'][4]
        res[name] = r
    return res


def held_map(ctx, res):
    return {i: res[f['name']]['thresholds'] for f in ctx.folds for i in f['held_ids']}


def score(ctx, recs, cache, hm):
    out = {}
    for sc, ii in ctx.scopes.items():
        co, rr = subset(ctx.coco, recs, ii)
        out[sc] = dict(metrics=cache.metrics(hm, ii), AP=coco_metrics(co, validate_predictions(co, rr, 500), 500))
    return out


def arm_eval(ctx, folder, tag):
    det, sysr, full, traces = build_records(folder, ctx.coco)
    dc, sc_, fc = Cache(ctx.coco, det), Cache(ctx.coco, sysr), Cache(ctx.coco, full)
    dres = fit_detector(ctx, det, dc, tag); sres = fit_system(ctx, sysr, sc_, tag)
    dhm, shm = held_map(ctx, dres), held_map(ctx, sres)
    return dict(det=det, sys=sysr, full=full, traces=traces, dcache=dc, scache=sc_, fcache=fc, dres=dres, sres=sres, dhm=dhm, shm=shm,
                dscore=score(ctx, det, dc, dhm), sscore=score(ctx, sysr, sc_, shm))


def reference(ctx):
    A = arm_eval(ctx, A_VAL_RAW, 'A_ref')
    hist_det = read_jsonl(A_REP/'predictions/NB2.jsonl'); hist_sys = read_jsonl(OLD_C3/'predictions/C3_S1.jsonl')
    oldth = read_json(OLD_C3/'thresholds_by_fold.json'); oldm = read_json(OLD_C3/'metrics.json'); nbm = read_json(A_REP/'metrics.json')
    chk = {}
    chk['detector_records_exact'] = all(a['image_id'] == b['image_id'] and core(a) == core(b) for a, b in zip(A['det'], hist_det)) and len(A['det']) == len(hist_det)
    chk['C3_records_exact'] = all(a['image_id'] == b['image_id'] and a['predictions'] == b['predictions'] for a, b in zip(A['sys'], hist_sys)) and len(A['sys']) == len(hist_sys)
    hdet = {n: read_json(A_REP/f'threshold_search/NB2_detector_{n}/result.json')['thresholds'] for n, _, _ in ctx.splits}
    chk['detector_thresholds_exact'] = all(A['dres'][n]['thresholds'] == hdet[n] for n in hdet)
    hsys = {f['name']: oldth['results']['C3']['S1T1'][f['name']]['thresholds'] for f in ctx.folds}; hsys['full'] = oldth['full40_legacy_only']['C3']['S1T1']
    chk['C3_thresholds_exact'] = all(A['sres'][n]['thresholds'] == hsys[n] for n in hsys)
    m = A['sscore']['VAL40']['metrics']; hm = oldm['metrics']['C3']['S1T1']['VAL40']
    chk['C3_VAL40_counts_exact'] = all(m[k] == hm[k] for k in ['TP', 'FP', 'FN', 'GT']) and abs(m['recall']-hm['recall']) < 1e-12
    m38 = A['sscore']['VAL38']['metrics']; hm38 = oldm['metrics']['C3']['S1T1']['VAL38']
    chk['C3_VAL38_counts_exact'] = all(m38[k] == hm38[k] for k in ['TP', 'FP', 'FN', 'GT'])
    chk['C3_AP_match_1e9'] = abs(A['sscore']['VAL40']['AP']['AP50_95']-oldm['AP']['C3']['S1']['VAL40']['AP50_95']) < 1e-9
    dm = A['dscore']['VAL40']['metrics']; dh = nbm['metrics']['NB2_detector']['S0']
    chk['detector_VAL40_counts_exact'] = (dm['TP'], dm['FP'], dm['FN']) == (dh['TP'], dh['FP'], dh['FN'])
    chk['detector_AP_match_1e9'] = abs(A['dscore']['VAL40']['AP']['AP50_95']-nbm['AP']['NB2_detector']['S0']['AP50_95']) < 1e-9
    status = 'PASS' if all(chk.values()) else 'REFERENCE_MISMATCH'
    return A, dict(at=now(), status=status, checks=chk, C3_VAL40=dict(TP=m['TP'], FP=m['FP'], recall=m['recall'], small_recall=m['small_recall'], precision=m['precision'],
                   FP_per_image=m['FP_per_image'], AP50_95=A['sscore']['VAL40']['AP']['AP50_95']),
                   detector_VAL40=dict(TP=dm['TP'], FP=dm['FP'], recall=dm['recall'], AP50_95=A['dscore']['VAL40']['AP']['AP50_95']))


# ---------------- PR / FP budget ----------------
def events_light(coco, records):
    """Same class-wise greedy score-ordered matching as skin_multicondition_v4.cache.Cache (prefix-consistent)."""
    imgs = {i['id']: i for i in coco['images']}; gts = defaultdict(list)
    for a in coco['annotations']:
        x, y, w, h = a['bbox']; gts[a['image_id']].append(dict(id=a['id'], cls=a['category_id']-1, box=[x, y, x+w, y+h], size=size_bin([x, y, x+w, y+h], imgs[a['image_id']])))
    ev = []
    for r in records:
        iid = r['image_id']
        for k in range(8):
            gt = [g for g in gts[iid] if g['cls'] == k]
            pred = sorted([p for p in r['predictions'] if p['class_id'] == k], key=lambda p: -p['detector_score'])
            ov = iou([p['bbox_xyxy'] for p in pred], [g['box'] for g in gt]); used = set()
            for j, p in enumerate(pred):
                cand = [v for v in range(len(gt)) if v not in used and ov[j, v] >= .5]
                hit = max(cand, key=lambda v: ov[j, v]) if cand else None
                if hit is not None: used.add(hit)
                ev.append((p['detector_score'], int(hit is not None), int(hit is not None and gt[hit]['size'] == 'lt8px'), k))
    gtn = sum(len(v) for v in gts.values()); small = sum(g['size'] == 'lt8px' for v in gts.values() for g in v)
    return np.array(ev, dtype=np.float64).reshape(-1, 4), gtn, small, len(records)


def pr_curve(ev, gtn, small, nimg):
    s = ev[:, 0]; grid = np.unique(np.concatenate([np.linspace(.001, 1, 1000), np.quantile(s, np.linspace(0, 1, 1000))]))
    order = np.argsort(-s); ss = s[order]; tp = np.cumsum(ev[order, 1]); fp = np.cumsum(1-ev[order, 1]); st = np.cumsum(ev[order, 2])
    rows = []
    for t in grid:
        j = np.searchsorted(-ss, -t, side='right')
        T, F, S = (tp[j-1], fp[j-1], st[j-1]) if j else (0, 0, 0)
        rows.append(dict(threshold=float(t), TP=int(T), FP=int(F), recall=T/gtn, small_recall=S/small, precision=T/(T+F) if T+F else 0., FP_per_image=F/nimg))
    return rows


def at_budget(rows, b):
    ok = [r for r in rows if r['FP_per_image'] <= b+EPS]
    best = max(ok, key=lambda r: (r['recall'], -r['FP_per_image'])) if ok else None
    return dict(budget=b, recall=best['recall'] if best else 0., small_recall=best['small_recall'] if best else 0., precision=best['precision'] if best else None,
                FP_per_image=best['FP_per_image'] if best else 0., threshold=best['threshold'] if best else None)


# ---------------- bootstrap ----------------
def per_image(ctx, cache, hm):
    gt_img = {i: np.zeros(8) for i in ctx.ids}; sm_img = {i: 0 for i in ctx.ids}
    for g in cache.ann.values():
        gt_img[g['image_id']][g['cls']] += 1; sm_img[g['image_id']] += g['size'] == 'lt8px'
    return {i: dict(c=cache.counts(hm, [i]), gt=gt_img[i], sm=sm_img[i]) for i in ctx.ids}


def boot(ctx, pa, pb, reps=2000, seed=2026):
    groups = sorted({ctx.group[i] for i in ctx.ids}); G = len(groups); gi = {g: j for j, g in enumerate(groups)}
    def agg(p):
        tp = np.zeros((G, 8)); fp = np.zeros((G, 8)); gt = np.zeros((G, 8)); stp = np.zeros(G); sgt = np.zeros(G); n = np.zeros(G)
        for i, d in p.items():
            j = gi[ctx.group[i]]; tp[j] += d['c'][:, 0]; fp[j] += d['c'][:, 1]; gt[j] += d['gt']; stp[j] += d['c'][:, 2].sum(); sgt[j] += d['sm']; n[j] += 1
        return tp, fp, gt, stp, sgt, n
    A, B = agg(pa), agg(pb)
    rng = np.random.default_rng(seed); W = np.stack([np.bincount(rng.integers(0, G, G), minlength=G) for _ in range(reps)]).astype(float)
    def stats(X, w):
        tp, fp, gt, stp, sgt, n = X
        T, F, Gt = w@tp, w@fp, w@gt
        with np.errstate(invalid='ignore', divide='ignore'):
            out = dict(recall=T.sum(1)/Gt.sum(1), small_recall=(w@stp)/(w@sgt), precision=T.sum(1)/(T.sum(1)+F.sum(1)), FP_per_image=F.sum(1)/(w@n))
            rc = T/Gt; f1 = 2*T/(Gt+T+F)
            out['macro_F1'] = np.nanmean(np.where(Gt > 0, f1, np.nan), axis=1)
            for k, name in PROTECT.items():
                out[f'recall_{name}'] = rc[:, k]; out[f'precision_{name}'] = T[:, k]/(T[:, k]+F[:, k])
        return out
    one = np.ones((1, G)); pa_, pb_ = stats(A, one), stats(B, one); ba, bb = stats(A, W), stats(B, W); res = {}
    for k in pa_:
        d = bb[k]-ba[k]; d = d[np.isfinite(d)]
        res[k] = dict(A=float(pa_[k][0]), B=float(pb_[k][0]), delta=float(pb_[k][0]-pa_[k][0]), CI95=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))] if len(d) else [None, None],
                      valid_reps=int(len(d)))
    return dict(groups=groups, reps=reps, seed=seed, paired=True, metrics=res)


# ---------------- gates ----------------
def gates(a, b, apa, apb, a38, b38, feasible_B):
    pa, pb = a['per_class'], b['per_class']; g = {}
    g['G1_recall'] = b['recall']-a['recall'] >= .01-EPS
    g['G2_tiny'] = b['small_recall']-a['small_recall'] >= .02-EPS
    g['G3_precision'] = b['precision']-a['precision'] >= .01-EPS
    g['G4_FP_per_image'] = b['FP_per_image'] <= .95*a['FP_per_image']+EPS
    g['G5_AP50_95'] = apb >= apa-EPS
    g['G6_nodule'] = pb[4]['TP'] >= pa[4]['TP'] and pb[4]['FP'] <= pa[4]['FP']
    g['G7_hypertrophic'] = pb[7]['TP'] >= pa[7]['TP'] and pb[7]['precision'] >= pa[7]['precision']-.02-EPS
    g['G8_atrophic'] = pb[6]['recall'] >= pa[6]['recall']-.01-EPS and pb[6]['precision'] >= pa[6]['precision']-.02-EPS
    for k in [2, 3, 0, 1, 5]:
        g[f'G9_{LABELS[k]}'] = pb[k]['recall'] >= pa[k]['recall']-.02-EPS and pb[k]['precision'] >= pa[k]['precision']-.02-EPS
    g['S_VAL38'] = b38['recall'] > a38['recall']+EPS and b38['small_recall'] > a38['small_recall']+EPS and b38['precision'] > a38['precision']+EPS and b38['FP_per_image'] <= a38['FP_per_image']+EPS
    g['F_feasible'] = feasible_B
    return {k: bool(v) for k, v in g.items()}


def decide(g):
    if all(g.values()): return 'IMPROVEMENT_ONE_SEED'
    if any(g[k] for k in ['G1_recall', 'G2_tiny', 'G3_precision', 'G4_FP_per_image']): return 'TRADEOFF'
    return 'NO_IMPROVEMENT'


def mrow(level, arm, scope, method, m, ap):
    return dict(level=level, arm=arm, scope=scope, thresholds=method, **{k: m[k] for k in KEYS}, AP50=ap['AP50'] if ap else None, AP50_95=ap['AP50_95'] if ap else None)


def final(ctx):
    ref = read_json(RF/'REFERENCE_REPRODUCTION.json'); dec = read_json(RF/'A_DECISION.json')
    assert ref['status'] == 'PASS' and dec['A'] == 'REUSE', 'implemented path: A reused (rerun path would add A-new vs R comparisons)'
    with session('evaluate_final', 'CPU') as check:
        A = arm_eval(ctx, A_VAL_RAW, 'A'); check()
        assert A['sscore']['VAL40']['metrics']['TP'] == ref['C3_VAL40']['TP'] and A['sscore']['VAL40']['metrics']['FP'] == ref['C3_VAL40']['FP']
        B = arm_eval(ctx, UF/'arm_B/raw/NB2', 'B'); check()
        arms = dict(A=A, B=B); rows = []; per = []
        for arm, X in arms.items():
            for level, key, res in [('detector', 'dscore', 'dres'), ('C3', 'sscore', 'sres')]:
                for sc in ctx.scopes:
                    m, ap = X[key][sc]['metrics'], X[key][sc]['AP']; rows.append(mrow(level, arm, sc, 'same_method_refit_fit35_held5', m, ap))
                    for k, p in enumerate(m['per_class']):
                        per.append(dict(level=level, arm=arm, scope=sc, class_id=k, **p, AP50=ap['per_class'][p['label']]['AP50'], AP50_95=ap['per_class'][p['label']]['AP50_95']))
        # fixed-threshold diagnostic: A's held thresholds applied to B (separate analysis)
        for level, cache, hm in [('detector', B['dcache'], A['dhm']), ('C3', B['scache'], A['shm'])]:
            for sc, ii in ctx.scopes.items(): rows.append(mrow(level, 'B', sc, 'A_held_thresholds_fixed_diagnostic', cache.metrics(hm, ii), None))
        write_csv(RF/'METRICS_COMPARISON.csv', rows, list(rows[0])); write_csv(RF/'PER_CLASS_COMPARISON.csv', per, list(per[0]))
        # feasibility
        feas = []
        for arm, X in arms.items():
            for f in ctx.folds:
                r = X['sres'][f['name']]; feas.append(dict(arm=arm, level='C3', fold=f['name'], status=r['status'], feasible=r['feasibility']['combined_feasible'],
                    normalized_violation=r['feasibility']['normalized_violation'], thresholds=json.dumps(r['thresholds'])))
                r = X['dres'][f['name']]; feas.append(dict(arm=arm, level='detector', fold=f['name'], status='HISTORICAL_SEARCH', feasible=r['normalized_violation'] <= 0,
                    normalized_violation=r['normalized_violation'], thresholds=json.dumps(r['thresholds'])))
        write_csv(RF/'FOLD_FEASIBILITY.csv', feas, list(feas[0]))
        feasible_B = all(r['feasible'] for r in feas if r['arm'] == 'B' and r['level'] == 'C3')
        # PR / FP budgets (VAL40 merged, pre-threshold records)
        pr = []; bud = []
        for level, rk, sk in [('detector', 'det', 'dscore'), ('C3', 'sys', 'sscore')]:
            opA = A[sk]['VAL40']['metrics']['FP_per_image']
            for arm, X in arms.items():
                curve = pr_curve(*events_light(ctx.coco, X[rk]))
                pr.extend(dict(level=level, arm=arm, **r) for r in curve)
                for b in BUDGETS+[opA]:
                    bud.append(dict(level=level, arm=arm, budget_label='A_operating' if b == opA else str(b), **at_budget(curve, b)))
        write_csv(RF/'PR_CURVES.csv', pr, list(pr[0])); write_csv(RF/'FP_BUDGET_RECALL.csv', bud, list(bud[0]))
        check()
        # bootstrap
        bs = {level: boot(ctx, per_image(ctx, A[c], A[h]), per_image(ctx, B[c], B[h])) for level, c, h in [('detector', 'dcache', 'dhm'), ('C3', 'scache', 'shm')]}
        write_json(RF/'BOOTSTRAP_CI.json', bs)
        # GT transitions
        mt = {(arm, lv): X[c].matched_ids(X[h]) for arm, X in arms.items() for lv, c, h in [('C3', 'scache', 'shm'), ('det', 'dcache', 'dhm')]}
        gt = []
        for aid, g in sorted(A['scache'].ann.items()):
            a, b = aid in mt[('A', 'C3')], aid in mt[('B', 'C3')]; da, db = aid in mt[('A', 'det')], aid in mt[('B', 'det')]
            gt.append(dict(annotation_id=aid, image_id=g['image_id'], group=ctx.group[g['image_id']], class_id=g['cls'], label=LABELS[g['cls']], size=g['size'],
                           VAL38=g['image_id'] not in VAL38_DROP, C3_TP_A=a, C3_TP_B=b, C3_transition='gain' if b and not a else 'loss' if a and not b else 'retained_TP' if a else 'retained_FN',
                           det_TP_A=da, det_TP_B=db, det_transition='gain' if db and not da else 'loss' if da and not db else 'retained_TP' if da else 'retained_FN'))
        assert len(gt) == 4491
        write_csv(RF/'GT_TRANSITIONS.csv', gt, list(gt[0]))
        tsum = []
        for lv in ['C3', 'det']:
            for k in [-1, *range(8)]:
                for sz in ['all', 'lt8px']:
                    z = [r for r in gt if (k < 0 or r['class_id'] == k) and (sz == 'all' or r['size'] == sz)]
                    tsum.append(dict(level=lv, class_id=k, label='all' if k < 0 else LABELS[k], size=sz, GT=len(z), **{t: sum(r[f'{lv}_transition'] == t for r in z) for t in ['gain', 'loss', 'retained_TP', 'retained_FN']}))
        write_csv(RF/'GT_TRANSITIONS_SUMMARY.csv', tsum, list(tsum[0]))
        # nodule audit
        nod = []
        for arm, X in arms.items():
            mf = X['fcache'].matched_ids(X['shm']); ms = mt[(arm, 'C3')]
            for im in ctx.ims:
                iid = im['id']; tr = X['traces'][iid]; pp = tr['predictions']; th = X['shm'][iid][4]
                before = [i for i in tr['NMS'] if pp[i]['class_id'] == 4]; after = [i for i in tr['S1'] if pp[i]['class_id'] == 4]
                bset = {a for a in mf if X['fcache'].ann[a]['image_id'] == iid and X['fcache'].ann[a]['cls'] == 4}
                aset = {a for a in ms if X['scache'].ann[a]['image_id'] == iid and X['scache'].ann[a]['cls'] == 4}
                mm = X['scache'].metrics(X['shm'], [iid])['per_class'][4]
                nod.append(dict(arm=arm, image_id=iid, threshold=th, NMS_nodule=len(before), S1_nodule=len(after), above_th_NMS=sum(pp[i]['detector_score'] >= th for i in before),
                                above_th_S1=sum(pp[i]['detector_score'] >= th for i in after), TP_fullNMS=len(bset), TP_S1=len(aset), FP_S1=mm['FP'],
                                lost_by_S1=json.dumps(sorted(bset-aset)), S1_selected_main=tr['meta']['selected_main'], S1_selected_B0=tr['meta']['selected_B0'],
                                S1_redistributed=tr['meta']['unused_budget_redistributed']))
        write_csv(RF/'NODULE_AUDIT.csv', nod, list(nod[0]))
        # seed context
        import csv
        sr = [r for r in csv.DictReader(open(SEEDS_REP/'metrics_by_seed.csv', encoding='utf8')) if r['scope'] == 'VAL40']
        sv = {int(r['seed']): r for r in sr}; ctxrows = []
        for k in ['recall', 'small_recall', 'precision', 'FP_per_image', 'macro_F1', 'AP50_95']:
            bval = B['sscore']['VAL40']['AP']['AP50_95'] if k == 'AP50_95' else B['sscore']['VAL40']['metrics'][k]
            aval = A['sscore']['VAL40']['AP']['AP50_95'] if k == 'AP50_95' else A['sscore']['VAL40']['metrics'][k]
            d43, d44 = float(sv[43][k])-float(sv[2026][k]), float(sv[44][k])-float(sv[2026][k])
            ctxrows.append(dict(metric=k, A_seed2026=aval, B=bval, B_minus_A=bval-aval, seed43_minus_2026=d43, seed44_minus_2026=d44,
                                inter_seed_range=max(d43, d44, 0)-min(d43, d44, 0), B_minus_A_outside_seed_range=not (min(d43, d44, 0)-EPS <= bval-aval <= max(d43, d44, 0)+EPS)))
        write_csv(RF/'SEED_CONTEXT.csv', ctxrows, list(ctxrows[0]))
        # gates + decision
        a, b = A['sscore']['VAL40']['metrics'], B['sscore']['VAL40']['metrics']
        g = gates(a, b, A['sscore']['VAL40']['AP']['AP50_95'], B['sscore']['VAL40']['AP']['AP50_95'], A['sscore']['VAL38']['metrics'], B['sscore']['VAL38']['metrics'], feasible_B)
        status = decide(g)
        passing = [k for k in ['G1_recall', 'G2_tiny', 'G3_precision', 'G4_FP_per_image'] if g[k]]
        cmap = {'G1_recall': 'recall', 'G2_tiny': 'small_recall', 'G3_precision': 'precision', 'G4_FP_per_image': 'FP_per_image'}
        guards_ok = all(g[k] for k in g if k.startswith(('G6', 'G7', 'G8', 'G9')))
        def strong(k):
            ci = bs['C3']['metrics'][cmap[k]]['CI95']; row = next(r for r in ctxrows if r['metric'] == cmap[k])
            fav = (ci[1] < 0) if k == 'G4_FP_per_image' else (ci[0] > 0)
            return bool(fav and row['B_minus_A_outside_seed_range'])
        q5 = 'YES' if status == 'IMPROVEMENT_ONE_SEED' else ('CONDITIONAL_YES' if status == 'TRADEOFF' and passing and all(strong(k) for k in passing) and guards_ok else 'NO')
        write_json(RF/'DECISION.json', dict(at=now(), status=status, gates=g, Q5_more_seeds=q5, passing_aggregate=passing, protected_guards_all_pass=guards_ok,
            deltas_C3_VAL40={k: b[k]-a[k] for k in KEYS}, AP50_95_delta_C3=B['sscore']['VAL40']['AP']['AP50_95']-A['sscore']['VAL40']['AP']['AP50_95'],
            deltas_detector_VAL40={k: B['dscore']['VAL40']['metrics'][k]-A['dscore']['VAL40']['metrics'][k] for k in KEYS},
            AP50_95_delta_detector=B['dscore']['VAL40']['AP']['AP50_95']-A['dscore']['VAL40']['AP']['AP50_95'],
            A_is_R=True, protocol_sha256=sha(CF/'PROTOCOL.json'), gates_changed_after_results=False, test45_used=False))
        jsonl(RF/'predictions/B_detector.jsonl', B['det']); jsonl(RF/'predictions/B_C3_S1.jsonl', B['sys'])
        write_json(RF/'thresholds_B.json', dict(detector_held=B['dhm'], C3_held=B['shm'], detector_full=B['dres']['full']['thresholds'], C3_full_descriptive=B['sres']['full']['thresholds']))
        print('DECISION', status, 'Q5', q5, flush=True)


def train_mechanism():
    """Descriptive: A vs B on the 190 train images (in-sample) with identical record/PR code; no thresholds fitted."""
    with session('evaluate_train_mechanism', 'CPU') as check:
        coco = read_json(DATA/'coco/train.json'); rows = []; bud = []
        va = read_json(DATA/'coco/val.json')
        for arm, tf, vf in [('A', A_TRAIN_RAW, A_VAL_RAW), ('B', UF/'arm_B/raw/NB2_train', UF/'arm_B/raw/NB2')]:
            for split, cc, folder in [('train', coco, tf), ('val', va, vf)]:
                det, _, _, _ = build_records(folder, cc, with_system=False)
                ap = coco_metrics(cc, validate_predictions(cc, det, 500), 500)
                curve = pr_curve(*events_light(cc, det))
                rows.append(dict(arm=arm, split=split, images=len(det), AP50=ap['AP50'], AP50_95=ap['AP50_95'], **{f'AP50_95_{p}': ap['per_class'][p]['AP50_95'] for p in LABELS}))
                for b in BUDGETS: bud.append(dict(arm=arm, split=split, **at_budget(curve, b)))
                check()
        write_csv(RF/'TRAIN_MECHANISM_AP.csv', rows, list(rows[0])); write_csv(RF/'TRAIN_MECHANISM_FP_BUDGET.csv', bud, list(bud[0]))
        print('TRAIN_MECHANISM_DONE', flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--mode', choices=['reference', 'final', 'train'], required=True); args = ap.parse_args()
    protocol_check()
    if args.mode == 'train':
        return train_mechanism()
    ctx = Ctx()
    if args.mode == 'reference':
        assert not (RF/'REFERENCE_REPRODUCTION.json').exists()
        with session('evaluate_reference_A', 'CPU'):
            _, rep = reference(ctx)
        write_once(RF/'REFERENCE_REPRODUCTION.json', rep); print('REFERENCE', rep['status'], rep['checks'], flush=True)
    else:
        assert (RF/'CODE_PREREGISTERED.json').exists() and read_json(RF/'CODE_PREREGISTERED.json')['evaluate_sha256'] == sha(CODE/'evaluate.py')
        assert not (RF/'DECISION.json').exists()
        final(ctx)


if __name__ == '__main__':
    main()
