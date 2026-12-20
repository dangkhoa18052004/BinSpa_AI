"""Step 2: geometry distributions by split x class, descriptive flags, train/val comparison (protocol), train-fit T1 and val status T2 (addendum 1).
python -m scripts.c2_label_lineage_audit_v1.geometry
Outputs: geometry_summary_by_split_class.csv, geometry_comparison.json, train_fit_by_flag.csv, _flags.pkl"""
import csv
import pickle
from collections import Counter, defaultdict

import numpy as np

from .common import *
from scripts.skin_multicondition_v1.evaluation.evaluator import iou

FLAGS = ['F_elongated', 'F_lowfill', 'F_lowsolidity', 'F_large_rel', 'F_large_abs', 'F_invalid']
FOCUS = ['nodule', 'hypertrophic_scar']
B0_THR = [0.13427734375, 0.1370849609375, 0.20556640625, 0.25390625, 0.22265625, 0.259765625, 0.1949462890625, 0.052032470703125]
TRAIN_PRED = ROOT/'reports/model_diagnostics_after_v4/train_eval/B0/predictions.jsonl'
TRAIN_PRED_SHA = 'f388b4f0792663b881a2211c2f1035419cd8bbec535626fb2a84f8f79a1c484b'
EXPECTED_TP = dict(closed_comedo=1748, open_comedo=906, papule=2019, pustule=407, nodule=92, melasma=1738, atrophic_scar=2917, hypertrophic_scar=251)
RNG_SEED, NBOOT = 2026, 2000


def clean(o):
    return json.loads(json.dumps(o, default=lambda x: x.item() if hasattr(x, 'item') else str(x)))


def flag(r, med):
    f = dict(F_elongated=r['aspect'] >= 2.5 or (r['mar_elongation'] is not None and r['mar_elongation'] >= 3.0),
             F_lowfill=r['fill'] is not None and r['fill'] < .35,
             F_lowsolidity=r['solidity'] is not None and r['solidity'] < .70,
             F_large_rel=r['area'] >= 10*med[r['source_label']],
             F_large_abs=r['side_1280_full'] >= 64,
             F_invalid=(not r['polygon_valid']) or r['degenerate'])
    f['any_shape_flag'] = f['F_elongated'] or f['F_lowfill'] or f['F_lowsolidity'] or f['F_large_rel']
    return f


def q(v):
    v = np.asarray([x for x in v if x is not None], float)
    if not len(v):
        return {}
    return dict(zip(['p5', 'p25', 'p50', 'p75', 'p95', 'max'], [round(float(x), 4) for x in np.percentile(v, [5, 25, 50, 75, 95, 100])]))


def cluster_rate(rows, key):
    by = defaultdict(lambda: [0, 0])
    for r in rows:
        by[r['source_id']][0] += bool(r[key])
        by[r['source_id']][1] += 1
    return by


def boot_diff(rows_a, rows_b, key, value=lambda r, k: r[k]):
    """rate(a) - rate(b), image-cluster bootstrap within each group independently."""
    rng = np.random.default_rng(RNG_SEED)

    def agg(rows):
        by = defaultdict(lambda: [0., 0])
        for r in rows:
            by[r['source_id']][0] += float(bool(value(r, key)))
            by[r['source_id']][1] += 1
        return np.array([v for v in by.values()], float).reshape(-1, 2)
    A, B = agg(rows_a), agg(rows_b)
    if not len(A) or not len(B):
        return None
    pt = A[:, 0].sum()/A[:, 1].sum()-B[:, 0].sum()/B[:, 1].sum()
    d = []
    for _ in range(NBOOT):
        a = A[rng.integers(0, len(A), len(A))]
        b = B[rng.integers(0, len(B), len(B))]
        d.append(a[:, 0].sum()/a[:, 1].sum()-b[:, 0].sum()/b[:, 1].sum())
    return dict(diff=round(float(pt), 4), ci95=[round(float(x), 4) for x in np.percentile(d, [2.5, 97.5])])


def concentration(rows, key):
    c = Counter(r['source_id'] for r in rows if r[key])
    tot = sum(c.values())
    top = c.most_common(3)
    return dict(n_flagged=tot, n_images=len(c), top_images=[[k, v] for k, v in top],
                top1_share=round(top[0][1]/tot, 3) if tot else None, top3_share=round(sum(v for _, v in top)/tot, 3) if tot else None)


def train_fit(rows):
    tr = [r for r in rows if r['split'] == 'train' and r['target']]
    assert sha(TRAIN_PRED) == TRAIN_PRED_SHA
    preds = {d['image_id']: d['predictions'] for d in read_jsonl(TRAIN_PRED)}
    gts = defaultdict(list)
    for r in tr:
        gts[r['source_id']].append(r)
    status = {}
    tp = Counter()
    for iid, gs in gts.items():
        P = preds[iid]
        for k in range(8):
            g = [r for r in gs if r['mapped_class_id'] == k]
            if not g:
                continue
            gb = [r['_clip'] for r in g]
            allp = [p for p in P if p['class_id'] == k]
            if allp:
                raw = iou([p['bbox_xyxy'] for p in allp], gb).max(0) >= .5
            else:
                raw = np.zeros(len(g), bool)
            pr = sorted([p for p in allp if p['detector_score'] >= B0_THR[k]], key=lambda p: p['detector_score'], reverse=True)
            ov = iou([p['bbox_xyxy'] for p in pr], gb) if pr else np.zeros((0, len(g)))
            used = set()
            for i in range(len(pr)):
                cand = [j for j in range(len(g)) if j not in used and ov[i, j] >= .5]
                if cand:
                    used.add(max(cand, key=lambda j: ov[i, j]))
            for j, r in enumerate(g):
                status[r['annotation_id']] = dict(train_TP=j in used, train_raw_hit=bool(raw[j]))
                tp[r['source_label']] += j in used
    reproduced = dict(tp) == EXPECTED_TP
    return status, reproduced, dict(tp)


def main():
    assert_protocol_locked()
    with cpu_session('geometry'):
        run()


def run():
    L = pickle.load(open(RF/'_lineage.pkl', 'rb'))
    rows, geom = L['rows'], L['geom']
    for r in rows:
        r['_clip'] = geom[r['annotation_id']]['clip']
    med = {lab: float(np.median([r['area'] for r in rows if r['split'] == 'train' and r['source_label'] == lab]))
           for lab in LABELS+NON_TARGET}
    for r in rows:
        r.update(flag(r, med))
    labels = LABELS+NON_TARGET
    # ---------------- summary CSV
    out = []
    metrics = ['area', 'side_1280_full', 'side_1280_tile', 'aspect', 'mar_elongation', 'fill', 'solidity', 'n_vertices']
    for split in ('train', 'val'):
        for lab in labels:
            g = [r for r in rows if r['split'] == split and r['source_label'] == lab]
            if not g:
                continue
            row = dict(split=split, source_label=lab, target=lab in LABELS, n_annotations=len(g), n_images=len({r['source_id'] for r in g}),
                       train_median_area_reference=round(med[lab], 2))
            for m in metrics:
                for k, v in q([r[m] for r in g]).items():
                    row[f'{m}_{k}'] = v
            sb = Counter(r.get('size_bin_full1280') for r in g)
            row.update({f'size_{k}': sb.get(k, 0) for k in ('lt8px', '8_16px', '16_32px', 'ge32px')})
            row.update(clipped=sum(r['clipped'] for r in g), polygon_invalid=sum(not r['polygon_valid'] for r in g),
                       self_intersect=sum(bool(r['self_intersect']) for r in g), degenerate=sum(bool(r['degenerate']) for r in g))
            for f in FLAGS+['any_shape_flag']:
                c = concentration(g, f)
                row[f'{f}_n'] = c['n_flagged']
                row[f'{f}_rate'] = round(c['n_flagged']/len(g), 4)
                row[f'{f}_images'] = c['n_images']
            c = concentration(g, 'any_shape_flag')
            row.update(any_shape_flag_top1_share=c['top1_share'], any_shape_flag_top3_share=c['top3_share'], any_shape_flag_top_images=json.dumps(c['top_images']))
            row['tile1920_inference_contained_share'] = round(np.mean([r['n_tile1920_windows_containing'] > 0 for r in g]), 4)
            if split == 'train' and lab in LABELS:
                row['B0_stageB_in_intact_tile_share'] = round(np.mean([r.get('B_tiles_intact', 0) > 0 for r in g]), 4)
                row['B0_stageB_full_only_share'] = round(np.mean([(r.get('B_tiles_intact', 0)+r.get('B_tiles_partial', 0)) == 0 for r in g]), 4)
                row['B0_stageB_tile_rejections_caused'] = sum(r.get('B_tile_rejections_caused', 0) for r in g)
                row['FT2_in_intact_tile_share'] = round(np.mean([r.get('FT2_tiles_intact', 0) > 0 for r in g]), 4)
            out.append(row)
    fields = list(dict.fromkeys(k for r in out for k in r))
    write_csv(RF/'geometry_summary_by_split_class.csv', out, fields)
    # ---------------- train vs val comparison per class x flag
    comp = {}
    for lab in LABELS:
        tr = [r for r in rows if r['split'] == 'train' and r['source_label'] == lab]
        va = [r for r in rows if r['split'] == 'val' and r['source_label'] == lab]
        cl = {}
        for f in FLAGS+['any_shape_flag']:
            ct, cv = concentration(tr, f), concentration(va, f)
            nimg = ct['n_images']
            cl[f] = dict(val=dict(n=len(va), flagged=cv['n_flagged'], rate=round(cv['n_flagged']/max(len(va), 1), 4), images=cv['n_images'], top_images=cv['top_images'], top1_share=cv['top1_share']),
                         train=dict(n=len(tr), flagged=ct['n_flagged'], rate=round(ct['n_flagged']/max(len(tr), 1), 4), images=nimg, top_images=ct['top_images'], top1_share=ct['top1_share'], top3_share=ct['top3_share']),
                         val_minus_train=boot_diff(va, tr, f),
                         status_C='PRESENT_IN_TRAIN' if nimg >= 3 else ('RARE_IN_TRAIN' if nimg >= 1 else 'ABSENT_IN_TRAIN'))
        comp[lab] = cl
    # extreme-value overlap for focus classes: how many val focus annotations exceed the train p95/max on each metric
    extremes = {}
    for lab in FOCUS:
        tr = [r for r in rows if r['split'] == 'train' and r['source_label'] == lab]
        va = [r for r in rows if r['split'] == 'val' and r['source_label'] == lab]
        e = {}
        for m in ['aspect', 'mar_elongation', 'area', 'side_1280_full', 'fill', 'solidity']:
            tv = np.array([r[m] for r in tr if r[m] is not None], float)
            vv = [r for r in va if r[m] is not None]
            if m in ('fill', 'solidity'):
                e[m] = dict(train_p5=float(np.percentile(tv, 5)), train_min=float(tv.min()), val_below_train_p5=sum(r[m] < np.percentile(tv, 5) for r in vv), val_below_train_min=[r['annotation_id'] for r in vv if r[m] < tv.min()])
            else:
                e[m] = dict(train_p95=float(np.percentile(tv, 95)), train_max=float(tv.max()), val_above_train_p95=sum(r[m] > np.percentile(tv, 95) for r in vv), val_above_train_max=[r['annotation_id'] for r in vv if r[m] > tv.max()])
        extremes[lab] = e
    # ---------------- T1 train fit (addendum 1)
    status, reproduced, tp = train_fit(rows)
    for r in rows:
        r.update(status.get(r['annotation_id'], {}))
    t1 = []
    for lab in LABELS:
        tr = [r for r in rows if r['split'] == 'train' and r['source_label'] == lab]
        for f in FLAGS+['any_shape_flag']:
            fl = [r for r in tr if r[f]]
            nf = [r for r in tr if not r[f]]
            for metric in ('train_TP', 'train_raw_hit'):
                small = len(fl) < 5 or len({r['source_id'] for r in fl}) < 3
                t1.append(dict(source_label=lab, flag=f, metric=metric, n_flagged=len(fl), images_flagged=len({r['source_id'] for r in fl}), rate_flagged=round(np.mean([r[metric] for r in fl]), 4) if fl else None,
                               n_unflagged=len(nf), rate_unflagged=round(np.mean([r[metric] for r in nf]), 4) if nf else None,
                               diff_ci=None if small or not nf else json.dumps(boot_diff(fl, nf, metric)), cell='INSUFFICIENT' if small else 'OK'))
    write_csv(RF/'train_fit_by_flag.csv', t1, list(t1[0]))
    # ---------------- T2 val status of focus classes by flag
    fn = {int(f['annotation_id']): f for f in csv.DictReader((PRIOR/'FN_by_annotation.csv').open(encoding='utf-8'))}
    t2 = {}
    for r in rows:
        if r['split'] == 'val' and r['target']:
            f = fn.get(r['annotation_id'])
            r['C2_2026_TP'] = f is None
            r['missed_all_3_seeds'] = bool(f is not None and f['missed_all_3_seeds'] == 'True')
            r['C2_primary_error'] = f['primary_error'] if f else 'TP'
    for lab in FOCUS:
        va = [r for r in rows if r['split'] == 'val' and r['source_label'] == lab]
        t2[lab] = {f: dict(flagged=len([r for r in va if r[f]]), flagged_TP=sum(r['C2_2026_TP'] for r in va if r[f]), flagged_images=len({r['source_id'] for r in va if r[f]}),
                           unflagged=len([r for r in va if not r[f]]), unflagged_TP=sum(r['C2_2026_TP'] for r in va if not r[f])) for f in FLAGS+['any_shape_flag']}
        t2[lab]['by_image'] = {str(k): dict(n=v, TP=sum(r['C2_2026_TP'] for r in va if r['source_id'] == k), flagged=sum(r['any_shape_flag'] for r in va if r['source_id'] == k))
                               for k, v in Counter(r['source_id'] for r in va).most_common()}
        trn = [r for r in rows if r['split'] == 'train' and r['source_label'] == lab]
        t2[lab]['train_by_image_top10'] = {str(k): dict(n=v, flagged=sum(r['any_shape_flag'] for r in trn if r['source_id'] == k), train_TP=sum(r.get('train_TP', False) for r in trn if r['source_id'] == k))
                                           for k, v in Counter(r['source_id'] for r in trn).most_common(10)}
    # near-duplicate candidates from v1 audit
    nd = {}
    for a, b in [(155, 256), (86, 68)]:
        nd[f'{a}_{b}'] = {str(s): {lab: dict(n=sum(1 for r in rows if r['source_id'] == s and r['source_label'] == lab),
                                             flagged=sum(1 for r in rows if r['source_id'] == s and r['source_label'] == lab and r['any_shape_flag']))
                                   for lab in FOCUS+['atrophic_scar']} | dict(split=next(r['split'] for r in rows if r['source_id'] == s), group=next(r['group_id'] for r in rows if r['source_id'] == s))
                          for s in (a, b)}
    write_json(RF/'geometry_comparison.json', clean(dict(at=now(), train_class_median_area=med, flags=FLAGS+['any_shape_flag'], comparison=comp, focus_val_vs_train_extremes=extremes,
                                                   T1_train_fit=dict(reproduced=reproduced, TP_by_class=tp, expected=EXPECTED_TP, table='train_fit_by_flag.csv'),
                                                   T2_val_status_by_flag=t2, near_duplicate_candidates=nd,
                                                   note='Flags and extremes are descriptive geometry, never label errors. Image is the cluster; tiles/views are not counted.')))
    for r in rows:
        r.pop('_clip', None)
    pickle.dump(dict(rows=rows, geom=geom, med=med), open(RF/'_flags.pkl', 'wb'))
    print('T1 reproduced', reproduced, tp)
    for lab in FOCUS:
        for f in FLAGS+['any_shape_flag']:
            c = comp[lab][f]
            print(lab, f, 'val', c['val']['flagged'], '/', c['val']['n'], c['val']['images'], c['val']['top_images'], '| train', c['train']['flagged'], '/', c['train']['n'], c['train']['images'], c['train']['top_images'], c['status_C'], c['val_minus_train'])
    print(json.dumps(clean(extremes)))
    print(json.dumps(clean(t2)))
    print(json.dumps(clean(nd)))


if __name__ == '__main__':
    main()
