"""E1: image-level sensitivity of B0 vs C2 to the two suspected near-duplicate val images (155, 86).
Locked rules: configs/c2_post_lineage_development_v1/protocol.json E1. Thresholds are never refit.
python -m scripts.c2_post_lineage_development_v1.sensitivity"""
import csv
import math
from collections import defaultdict
import numpy as np
from scripts.skin_multicondition_v1.evaluation.evaluator import iou, validate_predictions, coco_metrics
from scripts.skin_multicondition_v1.error_analysis import size_bin
from .common import *

SCOPES = ['merged_held40', 'full40_refit_fixed']
HIST_SCOPE = {'merged_held40': 'merged_held40', 'full40_refit_fixed': 'full40_refit'}
CLASS_FOCUS = [4, 7]


def thresholds(model):
    d, pre = THR[model]
    folds = read_json(FOLDS)['folds']
    full = read_json(d/f'{pre}_full/result.json')['thresholds']
    held, fold_of = {}, {}
    for f in folds:
        r = read_json(d/f"{pre}_{f['name']}/result.json")
        assert not set(r['fit_ids']) & set(f['held_ids']), 'fit/held overlap'
        for iid in f['held_ids']:
            held[iid], fold_of[iid] = r['thresholds'], f['name']
    return dict(full=full, held=held, fold_of=fold_of)


def confirm_pairs():
    man = {r['image_id']: r for r in read_jsonl(MANIFEST)}
    audit = read_json(DATA_AUDIT)['near_duplicate_candidates']
    out = []
    for v, t in SUSPECT.items():
        cand = [c for c in audit if {c['source_a'], c['source_b']} == {str(v), str(t)}]
        out.append(dict(val_image=v, train_image=t, val_split=man[v]['split'], train_split=man[t]['split'],
                        val_group=man[v]['group_id'], train_group=man[t]['group_id'], phash_val=man[v]['phash64'], phash_train=man[t]['phash64'],
                        phash_distance=bin(int(man[v]['phash64'], 16) ^ int(man[t]['phash64'], 16)).count('1'),
                        audit_entry=cand[0] if cand else None,
                        status='pHash near-duplicate CANDIDATE; identity NOT confirmed (no expert/source record)'))
        assert man[v]['split'] == 'val' and man[t]['split'] == 'train' and cand, 'pair/split mismatch'
    return out


def per_image(coco, records, thr_of):
    """Per image: per-class TP/FP/FN, tiny GT/TP, GT status by annotation id. Matching = evaluator.matched_events per class."""
    ims = {i['id']: i for i in coco['images']}
    gts = defaultdict(list)
    for a in coco['annotations']:
        x, y, w, h = a['bbox']
        gts[a['image_id']].append(dict(id=a['id'], box=[x, y, x+w, y+h], cls=a['category_id']-1))
    rec = {r['image_id']: r for r in records}
    out = {}
    for iid, im in ims.items():
        thr = thr_of(iid)
        row = dict(TP=[0]*8, FP=[0]*8, FN=[0]*8, GT=[0]*8, tiny_GT=0, tiny_TP=0, tiny_GT_cls=[0]*8, tiny_TP_cls=[0]*8, status={})
        for k in range(8):
            g = [x for x in gts[iid] if x['cls'] == k]
            p = sorted([q for q in rec[iid]['predictions'] if q['class_id'] == k and q['detector_score'] >= thr[k]],
                       key=lambda q: q['detector_score'], reverse=True)
            ov = iou([q['bbox_xyxy'] for q in p], [x['box'] for x in g])
            used = set()
            for i in range(len(p)):
                cand = [j for j in range(len(g)) if j not in used and ov[i, j] >= .5]
                if cand:
                    used.add(max(cand, key=lambda j: ov[i, j]))
            tp = len(used)
            row['TP'][k], row['FP'][k], row['GT'][k], row['FN'][k] = tp, len(p)-tp, len(g), len(g)-tp
            for j, x in enumerate(g):
                tiny = size_bin(x['box'], im) == 'lt8px'
                row['tiny_GT'] += tiny
                row['tiny_GT_cls'][k] += tiny
                row['tiny_TP'] += tiny and j in used
                row['tiny_TP_cls'][k] += tiny and j in used
                row['status'][x['id']] = dict(cls=k, tiny=bool(tiny), TP=j in used)
        out[iid] = row
    return out


def aggregate(rows, ids):
    s = dict(images=len(ids), TP=0, FP=0, FN=0, GT=0, tiny_GT=0, tiny_TP=0)
    cls = {k: dict(TP=0, FP=0, FN=0, GT=0, images_with_GT=0) for k in range(8)}
    for i in ids:
        r = rows[i]
        for k in range(8):
            for m in ('TP', 'FP', 'FN', 'GT'):
                cls[k][m] += r[m][k]
            cls[k]['images_with_GT'] += r['GT'][k] > 0
        s['tiny_GT'] += r['tiny_GT']
        s['tiny_TP'] += r['tiny_TP']
    for m in ('TP', 'FP', 'FN', 'GT'):
        s[m] = sum(cls[k][m] for k in range(8))
    s.update(recall=s['TP']/s['GT'], tiny_recall=s['tiny_TP']/s['tiny_GT'], precision=s['TP']/(s['TP']+s['FP']), FP_per_image=s['FP']/len(ids))
    for k in range(8):
        c = cls[k]
        c['recall'] = c['TP']/c['GT'] if c['GT'] else None
        c['precision'] = c['TP']/(c['TP']+c['FP']) if c['TP']+c['FP'] else None
    return s, cls


def subset_coco(coco, ids):
    ids = set(ids)
    return dict(images=[i for i in coco['images'] if i['id'] in ids], annotations=[a for a in coco['annotations'] if a['image_id'] in ids],
                categories=coco['categories'])


def wilson(k, n, z=1.959963984540054):
    if not n:
        return (None, None)
    p = k/n
    d = 1+z*z/n
    c = (p+z*z/(2*n))/d
    h = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return (c-h, c+h)


def hist_values():
    cmp = {(r['system'], r['scope']): r for r in csv.DictReader(open(SEED_CMP, encoding='utf-8'))}
    cls = {(r['system'], r['scope'], r['label']): r for r in csv.DictReader(open(SEED_CLS, encoding='utf-8'))}
    return cmp, cls


def main():
    assert_locked()
    with cpu_session('E1_sensitivity'):
        coco = read_json(VAL)
        all_ids = sorted(i['id'] for i in coco['images'])
        assert len(all_ids) == 40 and 155 in all_ids and 86 in all_ids
        pairs = confirm_pairs()
        lock = read_json(RF/'protocol_lock.json')
        cmp, hcls = hist_values()
        rows, ap, avail = {}, {}, {}
        for m in MODELS:
            p = PRED[m]
            if not p.exists() or sha(p) != lock['input_sha256'][rel(p)]:
                avail[m] = 'NOT_AVAILABLE'
                continue
            records = read_jsonl(p)
            assert sorted(r['image_id'] for r in records) == all_ids, f'{m}: image set'
            results = validate_predictions(coco, records, 500)
            avail[m] = 'AVAILABLE'
            t = thresholds(m)
            rows[(m, 'merged_held40')] = per_image(coco, records, lambda i: t['held'][i])
            rows[(m, 'full40_refit_fixed')] = per_image(coco, records, lambda i: t['full'])
            for s, drop in SUBSETS.items():
                ids = [i for i in all_ids if i not in drop]
                sub = subset_coco(coco, ids)
                res = [r for r in results if r['image_id'] in set(ids)]
                ap[(m, s)] = coco_metrics(sub, res, 500)
        # S0 reproduction gate (must pass before any subset is reported)
        repro = []
        for m in rows and {k[0] for k in rows}:
            for sc in SCOPES:
                s0, c0 = aggregate(rows[(m, sc)], all_ids)
                h = cmp[(m, HIST_SCOPE[sc])]
                checks = dict(TP=s0['TP'] == int(h['TP']), FP=s0['FP'] == int(h['FP']), FN=s0['FN'] == int(h['FN']),
                              tiny=abs(s0['tiny_recall']-float(h['small_recall'])) < 1e-9,
                              AP=abs(ap[(m, 'S0')]['AP50_95']-float(h['AP50_95_500'])) < 1e-9)
                for k in range(8):
                    hc = hcls[(m, HIST_SCOPE[sc], LABELS[k])]
                    checks[f'TP_{LABELS[k]}'] = c0[k]['TP'] == int(hc['TP']) and c0[k]['FP'] == int(hc['FP'])
                repro.append(dict(model=m, scope=sc, ok=all(checks.values()), checks=checks, TP=s0['TP'], FP=s0['FP'],
                                  tiny=s0['tiny_recall'], AP50_95=ap[(m, 'S0')]['AP50_95']))
        ok = all(r['ok'] for r in repro)
        write_json(RF/'S0_reproduction.json', dict(at=now(), status='PASS' if ok else 'FAIL', rows=repro))
        assert ok, 'S0 does not reproduce historical values: stop and investigate (thresholds NOT adjusted)'

        metric_rows, class_rows = [], []
        for sc in SCOPES:
            for s, drop in SUBSETS.items():
                ids = [i for i in all_ids if i not in drop]
                base, base_c = aggregate(rows[('B0', sc)], ids)
                for m in [m for m in MODELS if avail[m] == 'AVAILABLE']:
                    a, c = aggregate(rows[(m, sc)], ids)
                    A = ap[(m, s)]
                    r = dict(scope=sc, subset=s, removed='+'.join(map(str, drop)) or 'none', model=m, images=a['images'], GT=a['GT'],
                             tiny_GT=a['tiny_GT'], TP=a['TP'], FP=a['FP'], FN=a['FN'], recall=a['recall'], tiny_recall=a['tiny_recall'],
                             precision=a['precision'], FP_per_image=a['FP_per_image'], AP50_95=A['AP50_95'], AP50=A['AP50'],
                             AP_source='top500 pre-threshold predictions.jsonl, pycocotools maxDets 500 (threshold-independent; same in both scopes)')
                    if m != 'B0':
                        B = ap[('B0', s)]
                        r.update(d_recall=a['recall']-base['recall'], d_tiny_recall=a['tiny_recall']-base['tiny_recall'],
                                 d_precision=a['precision']-base['precision'], d_FP_per_image=a['FP_per_image']-base['FP_per_image'],
                                 d_AP50_95=A['AP50_95']-B['AP50_95'],
                                 locked5_all=(a['recall'] > base['recall'] and a['tiny_recall'] > base['tiny_recall'] and a['precision'] > base['precision']
                                              and a['FP_per_image'] < base['FP_per_image'] and A['AP50_95'] >= B['AP50_95']))
                    metric_rows.append(r)
                    for k in range(8):
                        ck = c[k]
                        lo, hi = wilson(ck['TP'], ck['GT'])
                        cr = dict(scope=sc, subset=s, model=m, class_id=k, label=LABELS[k], GT=ck['GT'], images_with_GT=ck['images_with_GT'],
                                  TP=ck['TP'], FP=ck['FP'], FN=ck['FN'], recall=ck['recall'], precision=ck['precision'],
                                  recall_wilson95_lo=lo, recall_wilson95_hi=hi, pp_per_GT=100/ck['GT'] if ck['GT'] else None,
                                  AP50_95=A['per_class'][LABELS[k]]['AP50_95'], AP50=A['per_class'][LABELS[k]]['AP50'],
                                  LOW_COUNT=ck['GT'] < 50 or ck['images_with_GT'] < 10)
                        if m != 'B0':
                            bk = base_c[k]
                            cr.update(d_recall_vs_B0=(ck['recall']-bk['recall']) if ck['GT'] else None,
                                      d_TP_vs_B0=ck['TP']-bk['TP'], d_FP_vs_B0=ck['FP']-bk['FP'],
                                      d_precision_vs_B0=(ck['precision']-bk['precision']) if ck['precision'] is not None and bk['precision'] is not None else None)
                        class_rows.append(cr)
        write_csv(RF/'sensitivity_metrics.csv', metric_rows)
        write_csv(RF/'sensitivity_by_class.csv', class_rows)

        # per-image contribution of 155 and 86
        contrib = []
        for sc in SCOPES:
            for iid in SUSPECT:
                for m in [m for m in MODELS if avail[m] == 'AVAILABLE']:
                    r = rows[(m, sc)][iid]
                    tot, _ = aggregate(rows[(m, sc)], all_ids)
                    for k in list(range(8))+['all']:
                        if k == 'all':
                            tp, fp, fn, gt = sum(r['TP']), sum(r['FP']), sum(r['FN']), sum(r['GT'])
                            tg, tt = r['tiny_GT'], r['tiny_TP']
                        else:
                            tp, fp, fn, gt, tg, tt = r['TP'][k], r['FP'][k], r['FN'][k], r['GT'][k], r['tiny_GT_cls'][k], r['tiny_TP_cls'][k]
                        contrib.append(dict(scope=sc, image_id=iid, near_duplicate_train_image=SUSPECT[iid], model=m,
                                            label=LABELS[k] if k != 'all' else 'all', GT=gt, TP=tp, FP=fp, FN=fn, tiny_GT=tg, tiny_TP=tt,
                                            share_of_S0_TP=tp/tot['TP'] if k == 'all' else None,
                                            share_of_S0_FP=fp/tot['FP'] if k == 'all' else None))
        write_csv(RF/'suspicious_image_contributions.csv', contrib)

        # GT-level status of nodule/hypertrophic in the two images (annotation id), primary scope
        gt_status = []
        for iid in SUSPECT:
            for aid, st in sorted(rows[('B0', 'merged_held40')][iid]['status'].items()):
                if st['cls'] in CLASS_FOCUS:
                    gt_status.append(dict(image_id=iid, annotation_id=aid, label=LABELS[st['cls']], tiny=st['tiny'],
                                          **{f'{m}_TP_merged_held': rows[(m, 'merged_held40')][iid]['status'][aid]['TP'] for m in MODELS if avail[m] == 'AVAILABLE'},
                                          **{f'{m}_TP_full40': rows[(m, 'full40_refit_fixed')][iid]['status'][aid]['TP'] for m in MODELS if avail[m] == 'AVAILABLE'}))
        write_csv(RF/'suspicious_images_B0class_GT_status.csv', gt_status)
        write_json(RF/'_e1_pairs.json', dict(pairs=pairs, availability=avail,
                                             fold_of={i: thresholds('B0')['fold_of'][i] for i in SUSPECT}))
        print('E1 done', avail)


if __name__ == '__main__':
    main()
