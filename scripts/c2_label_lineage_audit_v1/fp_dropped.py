"""Step 3: FP vs author shapes that never became targets (nevus/other), and lineage of the prior round's flagged cases.
python -m scripts.c2_label_lineage_audit_v1.fp_dropped
Outputs: fp_vs_dropped.csv, fp_vs_dropped_summary.json, targeted_cases.csv"""
import csv
import pickle
from collections import Counter, defaultdict

import numpy as np

from .common import *

EXTRA_PRIOR = ['P1-19', 'P1-26']


def main():
    assert_protocol_locked()
    with cpu_session('fp_dropped'):
        run()


def run():
    F = pickle.load(open(RF/'_flags.pkl', 'rb'))
    rows, geom = F['rows'], F['geom']
    by_aid = {r['annotation_id']: r for r in rows}
    nt = defaultdict(list)
    tgt = defaultdict(list)
    for r in rows:
        if r['split'] != 'val':
            continue
        (nt if not r['target'] else tgt)[r['source_id']].append(r)
    fps = list(csv.DictReader((PRIOR/'FP_by_prediction.csv').open(encoding='utf-8')))
    out = []
    for f in fps:
        iid = int(f['image_id'])
        box = json.loads(f['bbox_xyxy'])
        cand = nt.get(iid, [])
        if cand:
            ious, inside = iou_xyxy([box], [geom[c['annotation_id']]['clip'] for c in cand])
            k = int(np.argmax(ious[0]))
            ki = int(np.argmax(inside[0]))
            mi, mf = float(ious[0, k]), float(inside[0, ki])
            best = cand[k] if mi > 0 else cand[ki]
        else:
            mi, mf, best = 0., 0., None
        cat = ('overlap_nonTarget_IoU>=0.5' if mi >= .5 else 'overlap_nonTarget_IoU0.1-0.5' if mi >= .1 else
               'inside_nonTarget' if mf >= .8 else 'none')
        out.append(dict(system=f['system'], image_id=iid, top500_rank=f['top500_rank'], label=f['label'], score=f['score'], kind=f['kind'],
                        recurrence_count_other_seeds=f['recurrence_count_other_seeds'], recurs_in_B0_FP=f['recurs_in_B0_FP'], bbox_xyxy=f['bbox_xyxy'],
                        max_IoU_nonTarget=round(mi, 4), max_inside_fraction_nonTarget=round(mf, 4), category=cat,
                        nonTarget_annotation_id=best['annotation_id'] if best and cat != 'none' else '', nonTarget_label=best['source_label'] if best and cat != 'none' else ''))
    write_csv(RF/'fp_vs_dropped.csv', out, list(out[0]))
    summ = {}
    for sysn in ('C2_2026', 'B0'):
        o = [r for r in out if r['system'] == sysn]
        summ[sysn] = dict(FP=len(o), by_category=dict(Counter(r['category'] for r in o)),
                          nonTarget_hit_by_FP_label={k: dict(Counter(r['nonTarget_label'] for r in o if r['label'] == k and r['category'] != 'none')) for k in LABELS},
                          by_FP_kind={k: dict(Counter(r['category'] for r in o if r['kind'] == k)) for k in sorted({r['kind'] for r in o})},
                          no_gt_overlap_hitting_nonTarget=sum(1 for r in o if r['kind'].startswith('no_gt_overlap') and r['category'] != 'none'),
                          no_gt_overlap_total=sum(1 for r in o if r['kind'].startswith('no_gt_overlap')),
                          recurring4_no_gt_hitting_nonTarget=sum(1 for r in o if r['kind'].startswith('no_gt_overlap') and r['category'] != 'none' and r['recurrence_count_other_seeds'] == '2' and r['recurs_in_B0_FP'] == 'True'))
    nt_val = [r for r in rows if r['split'] == 'val' and not r['target']]
    summ['val_nonTarget_shapes'] = dict(Counter(r['source_label'] for r in nt_val))
    summ['val_nonTarget_images'] = len({r['source_id'] for r in nt_val})
    summ['note'] = ('nevus/other are author classes outside the 8-class ontology; they were never targets (build.py policy, not a conversion loss). '
                    'Overlap with an FP says the detector fired where the author marked a non-target lesion; it does not say the FP is correct, nor that the region is background. No annotation is restored.')
    write_json(RF/'fp_vs_dropped_summary.json', summ)
    # ---------------- targeted lineage of prior-round flagged cases
    vr = read_json(PRIOR/'visual_review.json')
    cases = [c for c in vr['cases'] if c['needs_expert_confirmation'] or c['case_id'] in EXTRA_PRIOR]
    fpk = {(f['system'], f"{f['image_id']}|{f['top500_rank']}"): f for f in out}
    tc = []
    for c in cases:
        ar = c['automatic_result']
        rec = dict(case_id=c['case_id'], panel=c['panel'], needs_expert=c['needs_expert_confirmation'])
        if 'annotation_id' in ar:
            r = by_aid[ar['annotation_id']]
            neigh = [x for x in rows if x['source_id'] == r['source_id'] and x['annotation_id'] != r['annotation_id']]
            ious, _ = iou_xyxy([geom[r['annotation_id']]['clip']], [geom[x['annotation_id']]['clip'] for x in neigh]) if neigh else (np.zeros((1, 0)), None)
            ov = sorted([(float(ious[0, i]), x) for i, x in enumerate(neigh) if ious[0, i] > 0], key=lambda t: -t[0])[:3]
            rec.update(annotation_id=r['annotation_id'], image_id=r['source_id'], source_label=r['source_label'], label_prior_round=ar['label'],
                       label_chain_ok=r['source_label'] == ar['label'] and r['manifest_label_eq'] and r['coco'] == 'OK' and r['yolo_class_eq'],
                       poly_bbox=r['poly_bbox_raw'], canonical=r['canonical_expected'], max_stage_dev=max(r['dev_manifest_bbox'], r['dev_coco'], r['dev_yolo']),
                       clipped=r['clipped'], n_vertices=r['n_vertices'], fill=r['fill'], aspect=round(r['aspect'], 3), side_1280_full=round(r['side_1280_full'], 2),
                       flags='|'.join(k for k in ['F_elongated', 'F_lowfill', 'F_lowsolidity', 'F_large_rel', 'F_large_abs', 'F_invalid'] if r[k]),
                       overlapping_author_shapes='; '.join(f"{x['annotation_id']}:{x['source_label']}:IoU{v:.2f}" for v, x in ov))
        else:
            sysn = 'C2_2026'
            f = fpk.get((sysn, ar['pred_key']))
            rec.update(pred_key=ar['pred_key'], image_id=ar['image_id'], fp_label=ar['label'], fp_kind=ar['fp_kind'],
                       nonTarget_category=f['category'] if f else 'NOT_FOUND', nonTarget_annotation=f"{f['nonTarget_annotation_id']}:{f['nonTarget_label']}" if f and f['nonTarget_annotation_id'] else '',
                       max_IoU_nonTarget=f['max_IoU_nonTarget'] if f else '', max_inside_nonTarget=f['max_inside_fraction_nonTarget'] if f else '')
        tc.append(rec)
    write_csv(RF/'targeted_cases.csv', tc, list(dict.fromkeys(k for r in tc for k in r)))
    print(json.dumps(summ, indent=1)[:3500])
    for r in tc:
        print(r)


if __name__ == '__main__':
    main()
