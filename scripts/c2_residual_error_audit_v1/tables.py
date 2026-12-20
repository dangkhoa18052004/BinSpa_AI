"""Step 3: tables and summaries from the trace (FN_by_annotation.csv, B0_FN_recovered_by_C2_2026.csv, FP_by_prediction.csv,
FP_summary_by_class_group.csv, error_summary.json). python -m scripts.c2_residual_error_audit_v1.tables"""
import pickle
from collections import Counter, defaultdict
import numpy as np
from scripts.skin_multicondition_v1.evaluation.evaluator import iou
from .common import *
from .trace import PRIMARY

SYS = ['B0', 'C2_2026', 'C2_43', 'C2_44']
PROT = ['nodule', 'hypertrophic_scar', 'atrophic_scar']
FPK = ['duplicate', 'wrong_class', 'localization_same_class', 'localization_other_class', 'no_gt_overlap_unverified']


def recurrence(a_rows, b_rows):
    """One-to-one greedy (a score desc, then max IoU) same class IoU >= .5 between FP lists of one image; returns list of bool for a_rows."""
    out = [False]*len(a_rows)
    used = set()
    for i in sorted(range(len(a_rows)), key=lambda i: -a_rows[i]['score']):
        cand = [j for j, b in enumerate(b_rows) if j not in used and b['label'] == a_rows[i]['label']]
        if not cand:
            continue
        o = iou([a_rows[i]['bbox_xyxy']], [b_rows[j]['bbox_xyxy'] for j in cand])[0]
        k = int(o.argmax())
        if o[k] >= .5:
            used.add(cand[k])
            out[i] = True
    return out


def cnt(rows, key):
    return dict(Counter(r[key] for r in rows).most_common())


def table(rows, a, b, order_b=None):
    t = defaultdict(Counter)
    for r in rows:
        t[r[a]][r[b]] += 1
    return {k: {x: v[x] for x in (order_b or sorted(v)) if v[x]} for k, v in sorted(t.items())}


def band(x):
    if x is None:
        return None
    return '>=0.75' if x >= .75 else '0.5-0.75' if x >= .5 else '0.25-0.5' if x >= .25 else '<0.25'


def main():
    assert_protocol_locked()
    with cpu_session('tables'):
        d = pickle.load(open(RF/'_trace.pkl', 'rb'))
        out, gt_rows, ver = d['out'], d['gt_rows'], d['ver']
        tp = {s: {aid for (n, aid) in out['tp_box'] if n == s} for s in SYS}
        # ---- FN table (C2_2026)
        fn_rows = []
        for aid, g in gt_rows.items():
            if aid in tp['C2_2026']:
                continue
            r = dict(g)
            for s in SYS:
                r[f'TP_{s}'] = aid in tp[s]
            r['C2_TP_seed_count'] = sum(r[f'TP_C2_{x}'] for x in ['2026', '43', '44'])
            r['missed_in_seeds'] = 3-r['C2_TP_seed_count']
            r['missed_all_3_seeds'] = r['C2_TP_seed_count'] == 0
            r['B0_TP_C2_2026_FN'] = r['TP_B0']
            x = out['gt'][('C2_2026', aid)]
            r.update({k: x.get(k) for k in ['best_same_class_score', 'best_same_class_IoU', 'best_same_class_IoU_box_score', 'best_hit_score_over_threshold',
                                            'best_hit_score_full_view', 'best_hit_score_tile_views', 'max_other_class_score_IoU50_raw', 'max_other_class_label_IoU50_raw',
                                            'hits_raw', 'hits_nms', 'hits_cap2000', 'hits_top500', 'hits_above_threshold',
                                            'best_other_class', 'best_other_class_score', 'best_other_class_IoU', 'best_other_class_operating', 'other_class_box_is_TP_of_other_GT',
                                            'near_operating_IoU', 'near_operating_score', 'near_operating_area_ratio', 'near_operating_centre_offset', 'near_operating_is_TP_of_other_GT',
                                            'other_model_same_class_hit_score', 'fold_threshold', 'source_view', 'ref_box_class', 'ref_box_score', 'ref_box_IoU', 'ref_box_xyxy',
                                            'removal_stage', 'primary_error', 'secondary_flags', 'evidence_status', 'covering_passes', 'unique_hit_top500', 'unique_hit_raw',
                                            'nms_suppressor_IoU_with_GT', 'nms_suppressor_is_TP_of_other_GT']})
            for s in ['C2_43', 'C2_44', 'B0']:
                y = out['gt'].get((s, aid))
                r[f'primary_error_{s}'] = y['primary_error'] if y else 'TP'
            b = out['tp_box'].get(('B0', aid))
            r['B0_TP_score'] = b['score'] if b else None
            r['B0_TP_threshold'] = b['threshold'] if b else None
            fn_rows.append(r)
        fn_rows.sort(key=lambda r: (r['size_bin'] != 'lt8px', r['label'] not in PROT, r['label'], r['annotation_id']))
        write_csv(RF/'FN_by_annotation.csv', fn_rows, list(fn_rows[0]))
        # ---- C2 TP, B0 FN
        rec = []
        for aid in sorted(tp['C2_2026']-tp['B0']):
            y = out['gt'][('B0', aid)]
            c2 = out['tp_box'][('C2_2026', aid)]
            rec.append(dict(gt_rows[aid], B0_primary_error=y['primary_error'], B0_best_same_class_score=y['best_same_class_score'], B0_best_same_class_IoU=y['best_same_class_IoU'],
                            B0_fold_threshold=y['fold_threshold'], B0_removal_stage=y['removal_stage'], B0_best_other_class=y['best_other_class'],
                            C2_match_score=c2['score'], C2_match_view=c2['view'], C2_match_IoU=c2['IoU'], C2_threshold=c2['threshold']))
        write_csv(RF/'B0_FN_recovered_by_C2_2026.csv', rec, list(rec[0]))
        # ---- FP tables
        fpl = {s: {} for s in SYS}
        for (s, iid), rows in out['fp'].items():
            fpl[s][iid] = rows
        fp_rows = []
        for s, others in [('C2_2026', ['C2_43', 'C2_44', 'B0']), ('B0', ['C2_2026'])]:
            for iid in sorted(fpl[s]):
                rows = fpl[s][iid]
                rr = {o: recurrence(rows, fpl[o][iid]) for o in others}
                for i, r in enumerate(rows):
                    r = dict(r)
                    for o in others:
                        r[f'recurs_in_{o}_FP'] = rr[o][i]
                    if s == 'C2_2026':
                        r['recurrence_count_other_seeds'] = int(rr['C2_43'][i])+int(rr['C2_44'][i])
                    r.setdefault('wrong_class_GT_id', None)
                    r.setdefault('wrong_class_GT_is_TP', None)
                    r.setdefault('overlaps_other_class_operating_box', False)
                    fp_rows.append(r)
        cols = list(dict.fromkeys(k for r in fp_rows for k in r))
        write_csv(RF/'FP_by_prediction.csv', [{k: r.get(k) for k in cols} for r in fp_rows], cols)
        summ = []
        for s in ['C2_2026', 'B0']:
            rs = [r for r in fp_rows if r['system'] == s]
            keys = sorted({(r['label'], r['group_id']) for r in rs})
            for lab in LABELS:
                for grp in sorted({r['group_id'] for r in rs})+['ALL']:
                    sub = [r for r in rs if r['label'] == lab and (grp == 'ALL' or r['group_id'] == grp)]
                    row = dict(system=s, label=lab, group_id=grp, FP=len(sub), **{k: sum(r['kind'] == k for r in sub) for k in FPK})
                    if s == 'C2_2026':
                        row['recurs_in_both_other_seeds'] = sum(r['recurrence_count_other_seeds'] == 2 for r in sub)
                        row['no_gt_overlap_recurs_in_both_other_seeds'] = sum(r['recurrence_count_other_seeds'] == 2 and r['kind'] == 'no_gt_overlap_unverified' for r in sub)
                        row['recurs_in_B0_FP'] = sum(r['recurs_in_B0_FP'] for r in sub)
                    else:
                        row['recurs_in_C2_2026_FP'] = sum(r['recurs_in_C2_2026_FP'] for r in sub)
                    summ.append(row)
        cols = list(dict.fromkeys(k for r in summ for k in r))
        write_csv(RF/'FP_summary_by_class_group.csv', [{k: r.get(k, '') for k in cols} for r in summ], cols)
        # ---- summaries
        tiny = [r for r in fn_rows if r['size_bin'] == 'lt8px']
        tiny3 = [r for r in tiny if r['missed_all_3_seeds']]
        per_seed = {}
        for s in SYS:
            rows = [dict(gt_rows[aid], **out['gt'][(s, aid)]) for (n, aid) in out['gt'] if n == s]
            per_seed[s] = dict(FN=len(rows), all=cnt(rows, 'primary_error'), tiny=cnt([r for r in rows if r['size_bin'] == 'lt8px'], 'primary_error'),
                               **{lab: cnt([r for r in rows if r['label'] == lab], 'primary_error') for lab in PROT})
        agree = Counter()
        for r in tiny3:
            ps = {out['gt'][(s, r['annotation_id'])]['primary_error'] for s in ['C2_2026', 'C2_43', 'C2_44']}
            agree['same_primary_in_3_seeds' if len(ps) == 1 else 'primary_differs_between_seeds'] += 1
        a_rows = [r for r in fn_rows if r['primary_error'].startswith('a')]
        near = [r for r in fn_rows if r['near_operating_IoU'] is not None]
        tpview = Counter()
        for (n, aid), b in out['tp_box'].items():
            if n == 'C2_2026' and gt_rows[aid]['size_bin'] == 'lt8px':
                tpview['full' if b['view'] == 'full' else 'tile'] += 1
        uniq = {}
        for lab in LABELS+['tiny']:
            rs = [r for r in fn_rows if (r['size_bin'] == 'lt8px' if lab == 'tiny' else r['label'] == lab)]
            uniq[lab] = dict(FN=len(rs), a_or_g_or_b_post=sum(r['primary_error'][0] in 'agb' and r['primary_error'] != 'b_routing' for r in rs),
                             unique_hit_top500=sum(bool(r['unique_hit_top500']) for r in rs), unique_hit_raw=sum(bool(r['unique_hit_raw']) for r in rs))
        lost = [r for r in fn_rows if r['TP_B0']]
        fp_c2 = [r for r in fp_rows if r['system'] == 'C2_2026']
        fp_b0 = [r for r in fp_rows if r['system'] == 'B0']
        fp_sum = {}
        for s, rs in [('C2_2026', fp_c2), ('B0', fp_b0)]:
            fp_sum[s] = dict(FP=len(rs), by_kind=cnt(rs, 'kind'), by_class_kind=table(rs, 'label', 'kind', FPK), by_group=cnt(rs, 'group_id'),
                             by_group_kind=table(rs, 'group_id', 'kind', FPK), by_source=cnt(rs, 'source'), by_box_size=cnt(rs, 'box_size_bin'),
                             wrong_class_pairs=dict(Counter(f"{r['label']}<-GT:{r['best_any_GT_label']}" for r in rs if r['kind'] == 'wrong_class').most_common(12)),
                             wrong_class_GT_is_TP=cnt([r for r in rs if r['kind'] == 'wrong_class'], 'wrong_class_GT_is_TP'),
                             overlaps_other_class_operating_box=sum(bool(r['overlaps_other_class_operating_box']) for r in rs),
                             score_over_threshold_lt_1_5=sum(r['score_over_threshold'] < 1.5 for r in rs))
        fp_sum['C2_2026']['recurrence_other_seeds'] = cnt(fp_c2, 'recurrence_count_other_seeds')
        fp_sum['C2_2026']['no_gt_overlap_by_recurrence'] = cnt([r for r in fp_c2 if r['kind'] == 'no_gt_overlap_unverified'], 'recurrence_count_other_seeds')
        fp_sum['C2_2026']['no_gt_overlap_recur_2_seeds_and_B0'] = sum(r['kind'] == 'no_gt_overlap_unverified' and r['recurrence_count_other_seeds'] == 2 and r['recurs_in_B0_FP'] for r in fp_c2)
        fp_sum['C2_2026']['recurs_in_B0_FP'] = sum(r['recurs_in_B0_FP'] for r in fp_c2)
        fp_sum['C2_2026']['per_image'] = dict(sorted(Counter(r['image_id'] for r in fp_c2).items()))
        img_fp = np.array(list(Counter(r['image_id'] for r in fp_c2).values()))
        fp_sum['C2_2026']['top5_images_share'] = float(np.sort(img_fp)[::-1][:5].sum()/img_fp.sum())
        summary = dict(
            at=now(), scope='merged_held40 (operating point); pre-threshold stages labelled separately', protocol_sha256=sha(PROTOCOL),
            verification=dict(replay_exact_images=out['replay_exact'], evaluator_agreement=ver,
                              published_counts_reproduced=dict(
                                  tiny_TP_in_0_of_3=sum(1 for aid, g in gt_rows.items() if g['size_bin'] == 'lt8px' and not any(aid in tp[s] for s in SYS[1:])),
                                  **{f'{lab}_TP_in_0_of_3': sum(1 for aid, g in gt_rows.items() if g['label'] == lab and not any(aid in tp[s] for s in SYS[1:])) for lab in PROT},
                                  tiny_GT=sum(g['size_bin'] == 'lt8px' for g in gt_rows.values()))),
            C2_2026_FN=dict(total=len(fn_rows), by_primary=cnt(fn_rows, 'primary_error'), primary_x_class=table(fn_rows, 'label', 'primary_error', PRIMARY),
                            primary_x_size=table(fn_rows, 'size_bin', 'primary_error', PRIMARY), primary_x_group=table(fn_rows, 'group_id', 'primary_error', PRIMARY),
                            primary_x_missed_in_seeds=table(fn_rows, 'missed_in_seeds', 'primary_error', PRIMARY), removal_stage=cnt(fn_rows, 'removal_stage'),
                            evidence_status=dict(Counter('observed_to_floor_0.001' if r['evidence_status'].startswith('observed') else 'head_cap_truncated' for r in fn_rows)),
                            secondary_flag_counts=dict(Counter(f for r in fn_rows for f in r['secondary_flags'].split('|') if f).most_common())),
            tiny=dict(GT=sum(g['size_bin'] == 'lt8px' for g in gt_rows.values()), C2_2026_FN=len(tiny), missed_all_3=len(tiny3),
                      primary_C2_2026_FN=cnt(tiny, 'primary_error'), primary_missed_all_3=cnt(tiny3, 'primary_error'),
                      primary_missed_all_3_x_class=table(tiny3, 'label', 'primary_error', PRIMARY), primary_missed_all_3_x_group=table(tiny3, 'group_id', 'primary_error', PRIMARY),
                      primary_agreement_across_seeds_missed_all_3=dict(agree), class_missed_all_3=cnt(tiny3, 'label'),
                      gt_side_1280_quantiles_missed_all_3=np.quantile([r['gt_side_1280'] for r in tiny3], [.1, .25, .5, .75, .9]).tolist(),
                      gt_side_1280_quantiles_TP_C2_2026=np.quantile([g['gt_side_1280'] for aid, g in gt_rows.items() if g['size_bin'] == 'lt8px' and aid in tp['C2_2026']], [.1, .25, .5, .75, .9]).tolist(),
                      view_of_TP_box=dict(tpview), view_of_ref_box_FN=dict(Counter('full' if r['source_view'] == 'full' else ('tile' if r['source_view'] else 'none') for r in tiny)),
                      best_same_class_IoU_quantiles_e=np.quantile([r['best_same_class_IoU'] for r in tiny if r['primary_error'].startswith('e')], [.25, .5, .75, .9]).tolist() if any(r['primary_error'].startswith('e') for r in tiny) else None),
            below_threshold=dict(score_ratio_band_all=cnt([dict(b=band(r['best_hit_score_over_threshold'])) for r in a_rows], 'b'),
                                 score_ratio_band_tiny=cnt([dict(b=band(r['best_hit_score_over_threshold'])) for r in a_rows if r['size_bin'] == 'lt8px'], 'b'),
                                 by_class=cnt(a_rows, 'label')),
            near_boxes=dict(n=len(near), IoU_band=dict(Counter('0.1-0.3' if r['near_operating_IoU'] < .3 else '0.3-0.4' if r['near_operating_IoU'] < .4 else '0.4-0.5' for r in near)),
                            median_area_ratio=float(np.median([r['near_operating_area_ratio'] for r in near])) if near else None,
                            median_centre_offset=float(np.median([r['near_operating_centre_offset'] for r in near])) if near else None,
                            area_ratio_gt1_share=float(np.mean([r['near_operating_area_ratio'] > 1 for r in near])) if near else None,
                            near_box_is_TP_of_other_GT=sum(bool(r['near_operating_is_TP_of_other_GT']) for r in near),
                            d_localization_tiny=dict(n=sum(r['primary_error'] == 'd_localization' and r['size_bin'] == 'lt8px' for r in fn_rows),
                                                     IoU_band=dict(Counter('0.1-0.3' if r['near_operating_IoU'] < .3 else '0.3-0.4' if r['near_operating_IoU'] < .4 else '0.4-0.5' for r in fn_rows if r['primary_error'] == 'd_localization' and r['size_bin'] == 'lt8px')),
                                                     median_area_ratio=float(np.median([r['near_operating_area_ratio'] for r in fn_rows if r['primary_error'] == 'd_localization' and r['size_bin'] == 'lt8px'] or [np.nan])),
                                                     median_centre_offset=float(np.median([r['near_operating_centre_offset'] for r in fn_rows if r['primary_error'] == 'd_localization' and r['size_bin'] == 'lt8px'] or [np.nan])))),
            ideal_one_to_one_recoverability=dict(note='IDEAL DIAGNOSTIC (no threshold, perfect ranking, one box per GT); not achievable performance', by_class=uniq),
            protected=dict(nodule=[{k: r[k] for k in ['annotation_id', 'image_id', 'group_id', 'size_bin', 'gt_w', 'gt_h', 'primary_error', 'best_same_class_score', 'best_same_class_IoU', 'fold_threshold',
                                                       'best_other_class', 'best_other_class_score', 'best_other_class_IoU', 'best_other_class_operating', 'other_model_same_class_hit_score', 'removal_stage', 'secondary_flags', 'missed_in_seeds']}
                                   for r in fn_rows if r['label'] == 'nodule'],
                           hypertrophic=dict(FN=sum(r['label'] == 'hypertrophic_scar' for r in fn_rows), primary=cnt([r for r in fn_rows if r['label'] == 'hypertrophic_scar'], 'primary_error'),
                                             size=cnt([r for r in fn_rows if r['label'] == 'hypertrophic_scar'], 'size_bin'),
                                             best_other_class=cnt([r for r in fn_rows if r['label'] == 'hypertrophic_scar' and r['best_other_class']], 'best_other_class'),
                                             wrong_class_operating=cnt([r for r in fn_rows if r['label'] == 'hypertrophic_scar' and r['primary_error'] == 'c_wrong_class'], 'best_other_class'),
                                             FT2_same_class_hit=sum(r['other_model_same_class_hit_score'] is not None for r in fn_rows if r['label'] == 'hypertrophic_scar'),
                                             FT2_same_class_hit_above_thr=sum((r['other_model_same_class_hit_score'] or 0) >= r['fold_threshold'] for r in fn_rows if r['label'] == 'hypertrophic_scar'),
                                             by_group=cnt([r for r in fn_rows if r['label'] == 'hypertrophic_scar'], 'group_id'),
                                             GT_by_group=cnt([g for g in gt_rows.values() if g['label'] == 'hypertrophic_scar'], 'group_id')),
                           atrophic=dict(FN=sum(r['label'] == 'atrophic_scar' for r in fn_rows), primary=cnt([r for r in fn_rows if r['label'] == 'atrophic_scar'], 'primary_error'),
                                         best_other_class=cnt([r for r in fn_rows if r['label'] == 'atrophic_scar' and r['best_other_class']], 'best_other_class'))),
            B0_vs_C2_2026=dict(B0_TP_C2_FN=dict(n=len(lost), by_class=cnt(lost, 'label'), primary=cnt(lost, 'primary_error'), primary_x_class=table(lost, 'label', 'primary_error', PRIMARY)),
                               C2_TP_B0_FN=dict(n=len(rec), by_class=cnt(rec, 'label'), B0_primary=cnt(rec, 'B0_primary_error'), tiny=sum(r['size_bin'] == 'lt8px' for r in rec))),
            per_system_primary=per_seed,
            FP=fp_sum,
            threshold_band_cost=read_json(RF/'_threshold_band_cost.json'))
        write_json(RF/'error_summary.json', summary)
    print('FN', len(fn_rows), cnt(fn_rows, 'primary_error'), flush=True)
    print('TINY3', len(tiny3), cnt(tiny3, 'primary_error'), flush=True)
    print('FP', fp_sum['C2_2026']['by_kind'], fp_sum['B0']['by_kind'], flush=True)


if __name__ == '__main__':
    main()
