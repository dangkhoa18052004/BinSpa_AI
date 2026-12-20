"""C1-08: pre-specified analysis on the locked cohort: GT transitions by annotation ID (C1 vs B0_deployed, C1 vs B0_valfit),
loss mechanism for B0-routed classes, per-group, paired group bootstrap (2000, seed 2026, 8 inferred groups),
cross-class above-threshold pairs, fixed-rule panel (<=24). No label edits, no threshold change."""
from collections import Counter
import numpy as np
from .common import *
from .evaluate import load
from scripts.skin_multicondition_v4.cache import Cache, metric_counts
from scripts.skin_multicondition_v1.evaluation.evaluator import iou
from scripts.skin_multicondition_v1.error_analysis import size_bin

COMPARE = [('C1_vs_B0_deployed', 'B0_deployed'), ('C1_vs_B0_valfit', 'B0_valfit')]
L, G = 'B0_TP_C1_lost', 'B0_missed_C1_gained'
BOOT = ['recall', 'small_recall', 'precision', 'FP_per_image', 'macro_acne_recall', 'macro_F1'] + [f'recall_{l}' for l in LABELS] + [f'precision_{LABELS[k]}' for k in PROTECTED]


def key(p):
    return (p['class_id'], p['detector_score'], tuple(p['bbox_xyxy']))


def matched_pred(cache, recs, th):
    """gt_id -> matched prediction (dict) under thresholds th (same greedy matching as evaluator)."""
    by = {r['image_id']: r for r in recs}
    return {e['gt_id']: by[e['image_id']]['predictions'][e['prediction_index']] for e in cache.events if e['TP'] and e['score'] >= th[e['cls']]}


def multiclass(recs, th, source_of):
    c = Counter()
    for r in recs:
        ps = [p for p in r['predictions'] if p['detector_score'] >= th[p['class_id']]]
        if len(ps) < 2:
            continue
        o = iou([p['bbox_xyxy'] for p in ps], [p['bbox_xyxy'] for p in ps])
        for i in range(len(ps)):
            for j in range(i+1, len(ps)):
                if ps[i]['class_id'] != ps[j]['class_id'] and o[i, j] >= .5:
                    c['pairs'] += 1
                    c['src:'+'|'.join(sorted([source_of(ps[i]), source_of(ps[j])]))] += 1
                    c['|'.join(sorted([LABELS[ps[i]['class_id']], LABELS[ps[j]['class_id']]]))] += 1
    return dict(c)


def flat(mm):
    d = {k: mm[k] for k in ['recall', 'small_recall', 'precision', 'FP_per_image', 'macro_acne_recall', 'macro_F1']}
    d.update({f'recall_{LABELS[k]}': mm['per_class'][k]['recall'] for k in range(8)})
    d.update({f'precision_{LABELS[k]}': mm['per_class'][k]['precision'] for k in PROTECTED})
    return d


def panel(tr, coco, recs, th, cohort, out):
    from PIL import Image, ImageDraw
    from scripts.skin_multicondition_v1.recall_recovery import read_bgr
    rows = [r for r in tr if r['comparison'] == 'C1_vs_B0_deployed']
    by = lambda rs: sorted(rs, key=lambda r: r['annotation_id'])
    spec = [('nodule_lost', lambda r: r['label'] == 'nodule' and r['transition'] == L, 3), ('melasma_lost', lambda r: r['label'] == 'melasma' and r['transition'] == L, 3),
            ('hypertrophic_lost', lambda r: r['label'] == 'hypertrophic_scar' and r['transition'] == L, 3), ('atrophic_lost', lambda r: r['label'] == 'atrophic_scar' and r['transition'] == L, 3),
            ('tiny_lost', lambda r: r['size'] == 'lt8px' and r['transition'] == L, 3), ('nodule_gained', lambda r: r['label'] == 'nodule' and r['transition'] == G, 2),
            ('hypertrophic_gained', lambda r: r['label'] == 'hypertrophic_scar' and r['transition'] == G, 2), ('tiny_gained', lambda r: r['size'] == 'lt8px' and r['transition'] == G, 3),
            ('open_comedo_or_papule_lost', lambda r: r['routed_to'] == 'NB1' and r['size'] != 'lt8px' and r['transition'] == L, 2),
            ('open_comedo_or_papule_gained', lambda r: r['routed_to'] == 'NB1' and r['size'] != 'lt8px' and r['transition'] == G, 2)]
    chosen, carry, seen = [], 0, set()
    for name, f, n in spec:
        rs = [r for r in by([r for r in rows if f(r)]) if r['annotation_id'] not in seen][:n+carry]
        carry = n+carry-len(rs)
        seen |= {r['annotation_id'] for r in rs}
        chosen += [(name, r) for r in rs]
    chosen = chosen[:24]
    ann = {a['id']: a for a in coco['annotations']}
    by_img = {k: {r['image_id']: r for r in v} for k, v in recs.items()}
    pol = {'B0': 'B0_deployed', 'C1': 'C1_valfit'}
    nrow = max(1, (len(chosen)+3)//4)
    sheet = Image.new('RGB', (4*610, nrow*330), '#222')
    d0 = ImageDraw.Draw(sheet)
    cache, cases = {}, []
    for i, (name, r) in enumerate(chosen):
        a = ann[r['annotation_id']]
        iid = a['image_id']
        if iid not in cache:
            cache = {iid: read_bgr(DATA/cohort['images'][str(iid)]['file'])[:, :, ::-1]}
        img = cache[iid]
        x, y, w, h = a['bbox']
        side = max(160, 3*max(w, h))
        cx, cy = x+w/2, y+h/2
        x0, y0 = int(max(0, cx-side/2)), int(max(0, cy-side/2))
        x1, y1 = int(min(img.shape[1], cx+side/2)), int(min(img.shape[0], cy+side/2))
        for j, k in enumerate(['B0', 'C1']):
            t = th[pol[k]]
            pic = Image.fromarray(np.ascontiguousarray(img[y0:y1, x0:x1])).convert('RGB')
            s = 300/max(pic.size)
            pic = pic.resize((max(1, int(pic.size[0]*s)), max(1, int(pic.size[1]*s))))
            d = ImageDraw.Draw(pic)
            for q in by_img[k][iid]['predictions']:
                if q['detector_score'] < t[q['class_id']]:
                    continue
                b = q['bbox_xyxy']
                if b[2] < x0 or b[0] > x1 or b[3] < y0 or b[1] > y1:
                    continue
                col = ('magenta' if q.get('source') == 'NB1' else 'red') if q['class_id'] == a['category_id']-1 else 'orange'
                d.rectangle([(b[0]-x0)*s, (b[1]-y0)*s, (b[2]-x0)*s, (b[3]-y0)*s], outline=col, width=1)
            d.rectangle([(x-x0)*s, (y-y0)*s, (x+w-x0)*s, (y+h-y0)*s], outline='lime', width=2)
            d.text((3, 3), f"{'B0_deployed' if k == 'B0' else 'C1_valfit'} {'TP' if r[k+'_TP'] else 'miss'}", fill='yellow')
            canvas = Image.new('RGB', (300, 300), '#111')
            canvas.paste(pic, (0, 0))
            sheet.paste(canvas, ((i % 4)*610+j*305, (i//4)*330))
        d0.text(((i % 4)*610+3, (i//4)*330+302), f"{name} img{iid} ann{a['id']} {r['label']} {r['size']} {r.get('mechanism', '')}", fill='white')
        cases.append(dict(slot=i, group=name, annotation_id=a['id'], image_id=iid, label=r['label'], size=r['size'], routed_to=r['routed_to'], transition=r['transition'], mechanism=r.get('mechanism', '')))
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=90)
    return cases


def main():
    protected_check()
    lock = assert_locked()
    task('C1-08', 'IN_PROGRESS', 'analysis')
    with session('cpu', 'C1-08_analysis'):
        coco, cohort, recs, th = load()
        recs_src = dict(B0=recs['B0'], C1=read_jsonl(RR/'predictions/C1_predictions.jsonl'))
        caches = {k: Cache(coco, v) for k, v in recs.items()}
        gmap = {int(i): v['group_id'] for i, v in cohort['images'].items()}
        ims = {i['id']: i for i in coco['images']}
        hit = {pol: caches[POLICY_MODEL[pol]].matched_ids(th[pol]) for pol in POLICIES}
        mp = {pol: matched_pred(caches[POLICY_MODEL[pol]], recs[POLICY_MODEL[pol]], th[pol]) for pol in POLICIES}
        c1_keys = {r['image_id']: {key(p): p for p in r['predictions']} for r in recs['C1']}
        tr = []
        for comp, bpol in COMPARE:
            for a in coco['annotations']:
                x, y, w, h = a['bbox']
                b, s = a['id'] in hit[bpol], a['id'] in hit['C1_valfit']
                cls = a['category_id']-1
                t = {(True, True): 'both', (True, False): L, (False, True): G, (False, False): 'neither'}[(b, s)]
                mech = ''
                if t == L:
                    if ROUTE[cls] == 'NB1':
                        mech = 'class_routed_to_NB1'
                    else:
                        p = mp[bpol][a['id']]
                        q = c1_keys[a['image_id']].get(key(p))
                        mech = 'B0_box_pushed_out_by_shared_cap' if q is None else 'B0_box_below_C1_threshold' if q['detector_score'] < th['C1_valfit'][cls] else 'matching_changed'
                elif t == G and ROUTE[cls] == 'B0':
                    p = mp['C1_valfit'][a['id']]
                    in_b0 = any(key(q) == key(p) for q in next(r for r in recs['B0'] if r['image_id'] == a['image_id'])['predictions'])
                    mech = 'B0_box_above_lower_C1_threshold' if in_b0 and p['detector_score'] < th[bpol][cls] else 'B0_box_entered_cap_via_freed_slot' if not in_b0 else 'matching_changed'
                elif t == G:
                    mech = 'class_routed_to_NB1'
                tr.append(dict(comparison=comp, annotation_id=a['id'], image_id=a['image_id'], group_id=gmap[a['image_id']], label=LABELS[cls], routed_to=ROUTE[cls],
                               size=size_bin([x, y, x+w, y+h], ims[a['image_id']]), B0_TP=b, C1_TP=s, transition=t, mechanism=mech))
        write_csv(RR/'GT_transitions.csv', tr, list(tr[0]))
        summ = {}
        for comp, _ in COMPARE:
            rs = [r for r in tr if r['comparison'] == comp]
            summ[comp] = dict(overall=dict(Counter(r['transition'] for r in rs)),
                              by_class={l: dict(Counter(r['transition'] for r in rs if r['label'] == l)) for l in LABELS},
                              by_size={s: dict(Counter(r['transition'] for r in rs if r['size'] == s)) for s in ['lt8px', '8_16px', '16_32px', 'ge32px']},
                              by_source={s: dict(Counter(r['transition'] for r in rs if r['routed_to'] == s)) for s in ['B0', 'NB1']},
                              loss_mechanism_B0_routed=dict(Counter(r['mechanism'] for r in rs if r['transition'] == L and r['routed_to'] == 'B0')),
                              gain_mechanism_B0_routed=dict(Counter(r['mechanism'] for r in rs if r['transition'] == G and r['routed_to'] == 'B0')),
                              protected_losses=[dict(annotation_id=r['annotation_id'], image_id=r['image_id'], label=r['label'], size=r['size'], mechanism=r['mechanism'])
                                                for r in rs if r['transition'] == L and r['label'] in ('nodule', 'melasma', 'atrophic_scar', 'hypertrophic_scar')])
        # per group
        groups = cohort['groups']['members']
        per_group = []
        cnt = {pol: {g: caches[POLICY_MODEL[pol]].counts(th[pol], ids) for g, ids in groups.items()} for pol in POLICIES}
        den = {g: caches['B0'].denominators(ids) for g, ids in groups.items()}
        for g, ids in groups.items():
            row = dict(group_id=g, images=len(ids), GT=int(den[g][0].sum()), tiny_GT=int(den[g][1][0]))
            for pol in POLICIES:
                mm = metric_counts(cnt[pol][g], den[g][0], den[g][1], len(ids))
                row.update({f'{pol}_TP': mm['TP'], f'{pol}_FP': mm['FP'], f'{pol}_recall': mm['recall'], f'{pol}_precision': mm['precision'], f'{pol}_FP_per_image': mm['FP_per_image']})
            for comp, bpol in COMPARE:
                row[f'{comp}_dTP'] = row['C1_valfit_TP']-row[f'{bpol}_TP']
                row[f'{comp}_dFP'] = row['C1_valfit_FP']-row[f'{bpol}_FP']
            per_group.append(row)
        write_csv(RR/'per_group.csv', per_group, list(per_group[0]))
        # paired group bootstrap
        names = list(groups)
        C = {pol: np.stack([cnt[pol][g] for g in names]) for pol in POLICIES}
        GT = np.stack([den[g][0] for g in names])
        SZ = np.stack([den[g][1] for g in names])
        NI = np.array([len(groups[g]) for g in names])
        rng = np.random.default_rng(2026)
        S = {pol: [] for pol in POLICIES}
        for _ in range(2000):
            ix = rng.integers(0, len(names), len(names))
            for pol in POLICIES:
                mm = metric_counts(C[pol][ix].sum(0), GT[ix].sum(0), SZ[ix].sum(0), int(NI[ix].sum()))
                S[pol].append([np.nan if v is None else v for v in flat(mm).values()])
        point = {pol: flat(metric_counts(C[pol].sum(0), GT.sum(0), SZ.sum(0), int(NI.sum()))) for pol in POLICIES}
        boot = {}
        for comp, bpol in COMPARE:
            d = np.array(S['C1_valfit'], float)-np.array(S[bpol], float)
            boot[comp] = {lab: dict(point=(None if point['C1_valfit'][lab] is None or point[bpol][lab] is None else point['C1_valfit'][lab]-point[bpol][lab]),
                                    CI95=(np.quantile(d[np.isfinite(d[:, j]), j], [.025, .975]).tolist() if np.isfinite(d[:, j]).any() else None),
                                    mean=float(np.nanmean(d[:, j])) if np.isfinite(d[:, j]).any() else None, valid_repeats=int(np.isfinite(d[:, j]).sum()),
                                    CI_includes_0=(bool(np.quantile(d[np.isfinite(d[:, j]), j], .025) <= 0 <= np.quantile(d[np.isfinite(d[:, j]), j], .975)) if np.isfinite(d[:, j]).any() else None))
                          for j, lab in enumerate(BOOT)}
        write_json(RR/'paired_bootstrap.json', dict(at=now(), repeats=2000, seed=2026, unit=f'{len(names)} inferred source groups (resampled with replacement; pooled TP/FP/denominators recomputed)',
                                                    groups=len(names), comparison='C1_valfit minus B0 policy', results=boot, AP_bootstrapped=False,
                                                    limitation='inferred groups are not verified patients; 8 clusters give coarse CIs; CI does not replace the gate; image-level bootstrap not used'))
        mc = {pol: multiclass(recs_src[POLICY_MODEL[pol]], th[pol], (lambda p: p.get('source', 'B0'))) for pol in POLICIES}
        cases = panel(tr, coco, recs_src, th, cohort, RR/'panel/C1_vs_B0_deployed_changes.jpg')
        write_json(RR/'analysis.json', dict(at=now(), transitions=summ, cross_class_pairs_above_threshold_iou50=mc, panel=dict(file=str(RR/'panel/C1_vs_B0_deployed_changes.jpg'), cases=cases,
                                            legend='lime GT; red B0-source box same class; magenta NB1-source box same class; orange other class; left B0_deployed, right C1_valfit'),
                                            labels_edited=False))
        write_json(RR/'visual_review.json', dict(at=now(), status='PENDING_DIRECT_REVIEW', panel=str(RR/'panel/C1_vs_B0_deployed_changes.jpg'), cases=cases,
                                                 rule='technical observations only; no diagnosis confirmed or changed; no relabel'))
    task('C1-08', 'IN_PROGRESS', 'GT_transitions.csv, per_group.csv, paired_bootstrap.json, analysis.json, panel/ written; visual review pending')
    for comp in summ:
        print(comp, summ[comp]['overall'], summ[comp]['loss_mechanism_B0_routed'], summ[comp]['gain_mechanism_B0_routed'], flush=True)
    print({c: {k: (round(v['point'], 4) if v['point'] is not None else None, [round(x, 4) for x in v['CI95']] if v['CI95'] else None) for k, v in boot[c].items() if k in ['recall', 'small_recall', 'precision', 'FP_per_image']} for c in boot}, flush=True)


if __name__ == '__main__':
    main()
