"""Part 4: separate prediction/cap effects from threshold refit for C2-A_s / C2-B_s vs C2 (2x2), and trace FT2 boxes.
  python -m scripts.c2_operating_point_audit_v1.decompose"""
from collections import Counter, defaultdict
import numpy as np
import torch
from torchvision.ops import batched_nms
from scripts.post_pilot_inference_audit_v1.engine import merge_trace, unpack, NMS_IOU, INTERNAL_CAP, OUTPUT_CAP
from scripts.c2_ft2_b0_routing_v1.route import routed, ft2_raw, b0_raw, tag
from scripts.c2_ft2_b0_routing_v1.common import ROUTE2
from .common import *

OVERALL = ['TP', 'FP', 'FN', 'recall', 'tiny_recall', 'precision', 'FP_per_image']
PERCLS = ['TP', 'FP', 'FN', 'recall', 'precision']


def metric_names():
    return OVERALL+[f'{m}_{l}' for l in LABELS for m in PERCLS]


def sub(a, b):
    return None if a is None or b is None else a-b


def driver(c):
    t0, p0, t1, p1, tot = c['threshold_at_P0'], c['prediction_at_T0'], c['threshold_at_P1'], c['prediction_at_T1'], c['total']
    if all(abs(x) <= EPS for x in (t0, p0, t1, p1, tot)):
        return 'NONE'
    if abs(t0) >= 2*abs(p0)-EPS and abs(t1) >= 2*abs(p1)-EPS and (abs(t0) > EPS or abs(t1) > EPS):
        return 'THRESHOLD'
    if abs(p0) >= 2*abs(t0)-EPS and abs(p1) >= 2*abs(t1)-EPS and (abs(p0) > EPS or abs(p1) > EPS):
        return 'PREDICTION_CAP'
    return 'MIXED'


def main():
    with session('decompose'):
        assert_locked()
        rep = read_json(RF/'reference_reproduction.json')
        assert rep['status'] == 'PASS', 'reproduction failed: part 4 not computed'
        coco = read_json(VAL)
        ids0 = sorted(i['id'] for i in coco['images'])
        ids3 = [i for i in ids0 if i not in S3_DROP]
        scopes = dict(S0=ids0, S3=ids3)
        T0, fold_of = merged_held('C2')
        C2c = cache_of('C2', coco)
        rows, cellrows = [], []
        comp = {}
        thr_fold = {}
        T1s = {X: merged_held(X)[0] for X in SYSTEMS}
        for X in SYSTEMS:
            T1 = T1s[X]
            Xc = cache_of(X, coco)
            thr_fold[X] = {f['name']: dict(T0=T0[f['held_ids'][0]], T1=T1[f['held_ids'][0]],
                                           T1_minus_T0=[a-b for a, b in zip(T1[f['held_ids'][0]], T0[f['held_ids'][0]])]) for f in folds()}
            for s, ids in scopes.items():
                cell = dict(P0T0=flat(C2c.metrics(T0, ids)), P1T0=flat(Xc.metrics(T0, ids)), P0T1=flat(C2c.metrics(T1, ids)), P1T1=flat(Xc.metrics(T1, ids)))
                for cn, m in cell.items():
                    cellrows.append(dict(system=X, arm=X[3], seed=int(X[4:]), subset=s, cell=cn, **{k: m[k] for k in metric_names()}))
                for k in metric_names():
                    v = {cn: cell[cn][k] for cn in cell}
                    c = dict(total=sub(v['P1T1'], v['P0T0']), prediction_at_T0=sub(v['P1T0'], v['P0T0']), threshold_at_P0=sub(v['P0T1'], v['P0T0']),
                             prediction_at_T1=sub(v['P1T1'], v['P0T1']), threshold_at_P1=sub(v['P1T1'], v['P1T0']))
                    c['interaction'] = None if None in (v['P1T1'], v['P1T0'], v['P0T1'], v['P0T0']) else v['P1T1']-v['P1T0']-v['P0T1']+v['P0T0']
                    comp[(X, s, k)] = c
                    rows.append(dict(system=X, arm=X[3], seed=int(X[4:]), subset=s, metric=k, **v, **c))
        # seed means + driver labels
        for arm in ARMS:
            for s in scopes:
                for k in metric_names():
                    cs = [comp[(f'C2-{arm}{sd}', s, k)] for sd in SEEDS]
                    if any(v is None for c in cs for v in c.values()):
                        continue
                    mc = {kk: float(np.mean([c[kk] for c in cs])) for kk in cs[0]}
                    lab = driver(mc) if k in ('TP', 'FP', 'FN') or k.split('_')[0] in ('TP', 'FP', 'FN') else ''
                    src = [next(r for r in rows if r['system'] == f'C2-{arm}{sd}' and r['subset'] == s and r['metric'] == k) for sd in SEEDS]
                    rows.append(dict(system=f'C2-{arm}_mean', arm=arm, seed='mean', subset=s, metric=k,
                                     **{cn: float(np.mean([r[cn] for r in src])) for cn in ('P0T0', 'P1T0', 'P0T1', 'P1T1')}, **mc, driver=lab))
        write_csv(RF/'threshold_prediction_decomposition.csv', rows)
        write_csv(RF/'threshold_prediction_cells.csv', cellrows)

        # ---------------- FT2 box transitions
        ims = {i['id']: i for i in coco['images']}
        ev_tp = {}
        for name in ['C2']+SYSTEMS:
            C = cache_of(name, coco)
            ev_tp[name] = {(e['image_id'], e['prediction_index']): e['TP'] for e in C.events}
        recs = {name: {r['image_id']: r for r in records(name)} for name in ['C2']+SYSTEMS}
        detail, nms_check, tp_consistency, coord_check = [], Counter(), Counter(), Counter()
        agg = defaultdict(lambda: Counter())
        top_counts = defaultdict(Counter)
        for iid in ids0:
            ft = ft2_raw(iid)
            ftsel = [j for j, p in enumerate(ft) if ROUTE2[p['class_id']] == 'FT2']
            nF = len(ftsel)
            # NMS of the FT2-class proposals alone
            fo = [ft[j] for j in ftsel]
            alone = set(batched_nms(torch.tensor([p['bbox_xyxy'] for p in fo], dtype=torch.float32), torch.tensor([p['detector_score'] for p in fo], dtype=torch.float32),
                                    torch.tensor([p['class_id'] for p in fo]), NMS_IOU).tolist())
            sel0, kept0, cap0, top0 = routed(ft, b0_raw(iid))
            st0 = dict(kept=set(kept0), cap=set(cap0), top={i: j for j, i in enumerate(top0)})
            nms_check['C2_ft2_kept_equals_alone'] += {i for i in kept0 if i < nF} == alone
            for X in SYSTEMS:
                cand = unpack(np.load(AB/'raw'/X[3:]/f'{iid}.npz'))
                sel1, kept1, cap1, top1 = routed(ft, tag(cand, 'B0'))
                st1 = dict(kept=set(kept1), cap=set(cap1), top={i: j for j, i in enumerate(top1)})
                nms_check[f'{X}_ft2_kept_equals_alone'] += {i for i in kept1 if i < nF} == alone
                nms_check[f'{X}_ft2_kept_equals_C2'] += {i for i in kept1 if i < nF} == {i for i in kept0 if i < nF}
                for k in range(8):
                    top_counts[(X, k)]['P0_top500'] += sum(1 for i in top0 if sel0[i]['class_id'] == k)
                    top_counts[(X, k)]['P1_top500'] += sum(1 for i in top1 if sel1[i]['class_id'] == k)
                    top_counts[(X, k)]['P0_cap2000'] += sum(1 for i in cap0 if sel0[i]['class_id'] == k)
                    top_counts[(X, k)]['P1_cap2000'] += sum(1 for i in cap1 if sel1[i]['class_id'] == k)
                th0, th1 = T0[iid], T1s[X][iid]
                for i in alone:
                    p = sel0[i]
                    k = p['class_id']
                    if k not in FT2_CLASSES:
                        continue
                    in0, in1 = i in st0['top'], i in st1['top']
                    if not (in0 or in1):
                        continue
                    sc = p['detector_score']
                    tp0 = ev_tp['C2'][(iid, st0['top'][i])] if in0 else None
                    tp1 = ev_tp[X][(iid, st1['top'][i])] if in1 else None
                    if in0:
                        coord_check['P0'] += recs['C2'][iid]['predictions'][st0['top'][i]]['bbox_xyxy'] == p['bbox_xyxy'] and recs['C2'][iid]['predictions'][st0['top'][i]]['detector_score'] == sc
                    if in1:
                        q = recs[X][iid]['predictions'][st1['top'][i]]
                        coord_check['P1'] += q['bbox_xyxy'] == sel1[i]['bbox_xyxy'] == p['bbox_xyxy'] and q['detector_score'] == sc
                    if in0 and in1:
                        tp_consistency['same'] += tp0 == tp1
                        tp_consistency['diff'] += tp0 != tp1
                    tp = tp0 if tp0 is not None else tp1
                    k00 = in0 and sc >= th0[k]
                    k11 = in1 and sc >= th1[k]
                    if k00 == k11:
                        continue
                    if k00:   # lost
                        capx, thrx = not in1, sc < th1[k]
                        stage = ('cap2000' if i not in st1['cap'] else 'top500') if capx else ''
                        direction = 'lost'
                    else:     # added
                        capx, thrx = not in0, sc < th0[k]
                        stage = ('cap2000' if i not in st0['cap'] else 'top500') if capx else ''
                        direction = 'added'
                    cause = 'CAP_AND_THRESHOLD' if capx and thrx else 'CAP_ONLY' if capx else 'THRESHOLD_ONLY'
                    detail.append(dict(system=X, arm=X[3], seed=int(X[4:]), image_id=iid, fold=fold_of[iid], in_S3=iid not in S3_DROP, ft2_raw_index=ftsel[i],
                                       cls=LABELS[k], score=sc, T0=th0[k], T1=th1[k], in_P0_top500=in0, in_P1_top500=in1, direction=direction, cause=cause,
                                       excluded_at=stage, TP=int(tp)))
                    for s in (['S0', 'S3'] if iid not in S3_DROP else ['S0']):
                        a = agg[(X, s, LABELS[k], direction, cause)]
                        a['boxes'] += 1
                        a['TP'] += int(tp)
                        a['FP'] += 1-int(tp)
                        if stage:
                            a[f'at_{stage}'] += 1
        write_csv(RF/'ft2_box_transitions_detail.csv', detail)
        trows = []
        for X in SYSTEMS:
            for s in scopes:
                for k in FT2_CLASSES:
                    lab = LABELS[k]
                    r = dict(system=X, arm=X[3], seed=int(X[4:]), subset=s, cls=lab)
                    for d in ('lost', 'added'):
                        for cz in ('CAP_ONLY', 'THRESHOLD_ONLY', 'CAP_AND_THRESHOLD'):
                            a = agg[(X, s, lab, d, cz)]
                            r[f'{d}_{cz}_boxes'] = a['boxes']
                            r[f'{d}_{cz}_TP'] = a['TP']
                            r[f'{d}_{cz}_FP'] = a['FP']
                            r[f'{d}_{cz}_at_cap2000'] = a['at_cap2000']
                            r[f'{d}_{cz}_at_top500'] = a['at_top500']
                    for cz in ('CAP_ONLY', 'THRESHOLD_ONLY', 'CAP_AND_THRESHOLD'):
                        r[f'dTP_{cz}'] = r[f'added_{cz}_TP']-r[f'lost_{cz}_TP']
                        r[f'dFP_{cz}'] = r[f'added_{cz}_FP']-r[f'lost_{cz}_FP']
                    r['dTP_boxes_total'] = sum(r[f'dTP_{cz}'] for cz in ('CAP_ONLY', 'THRESHOLD_ONLY', 'CAP_AND_THRESHOLD'))
                    r['dFP_boxes_total'] = sum(r[f'dFP_{cz}'] for cz in ('CAP_ONLY', 'THRESHOLD_ONLY', 'CAP_AND_THRESHOLD'))
                    r['dTP_2x2_total'] = comp[(X, s, f'TP_{lab}')]['total']
                    r['dFP_2x2_total'] = comp[(X, s, f'FP_{lab}')]['total']
                    r['box_total_matches_2x2'] = r['dTP_boxes_total'] == r['dTP_2x2_total'] and r['dFP_boxes_total'] == r['dFP_2x2_total']
                    if s == 'S0':
                        r.update({f'{kk}_top500_cap': top_counts[(X, k)][kk] for kk in ('P0_top500', 'P1_top500', 'P0_cap2000', 'P1_cap2000')})
                    trows.append(r)
        write_csv(RF/'ft2_box_transitions.csv', trows)
        tc = [dict(system=X, cls=LABELS[k], **top_counts[(X, k)]) for X in SYSTEMS for k in range(8)]
        write_csv(RF/'top500_class_occupancy.csv', tc)
        checks = dict(at=now(), nms_code='scripts/post_pilot_inference_audit_v1/engine.merge_trace: torchvision.ops.batched_nms(boxes, scores, class_ids, 0.70) -> kept (score order) -> kept[:2000] -> stable score sort -> [:500]',
                      nms_class_aware_data={k: f'{v}/40' for k, v in nms_check.items()}, nms_class_aware_ok=all(v == 40 for v in nms_check.values()),
                      tp_status_same_in_P0_and_P1=dict(tp_consistency), coordinate_match=dict(coord_check),
                      box_totals_match_2x2=all(r['box_total_matches_2x2'] for r in trows))
        write_json(RF/'ft2_box_transition_checks.json', checks)
        # thresholds section
        p = RF/'thresholds_by_fold.json'
        d = read_json(p) if p.exists() else {}
        d['system_T0_T1'] = dict(note='T0 = C2 locked merged-held thresholds; T1 = candidate system locked thresholds; class order ' + ','.join(LABELS), per_system=thr_fold)
        write_json(p, d)
        print('DECOMPOSE', checks['nms_class_aware_ok'], checks['tp_status_same_in_P0_and_P1'], checks['box_totals_match_2x2'], flush=True)


if __name__ == '__main__':
    main()
