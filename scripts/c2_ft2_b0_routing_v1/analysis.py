"""C2-07 (CPU): GT transitions C2 vs B0/C1/FT2 (both scopes), per-group/per-image, paired group bootstrap, same-region multi-class boxes (C1 rule),
loss/gain mechanism per class vs the routed source model alone (cap / threshold / matching / other), two fixed-rule panels (C2 vs B0, C2 vs FT2)."""
from collections import Counter
import numpy as np
from .common import *
from .evaluate import load_all, thresholds, scopes, MODELS
from scripts.skin_multicondition_v4.cache import Cache, metric_counts
from scripts.skin_multicondition_v1.error_analysis import size_bin
from scripts.skin_multicondition_v1.evaluation.evaluator import iou

REFS = ['B0', 'C1', 'FT2']
TR = {(True, True): 'both', (True, False): 'loss', (False, True): 'gain', (False, False): 'neither'}
BOOT = ['recall', 'small_recall', 'precision', 'FP_per_image', 'macro_acne_recall', 'macro_F1'] + [f'recall_{l}' for l in LABELS] + [f'precision_{LABELS[k]}' for k in [4, 5, 6, 7]]


def flat(mm):
    d = {k: mm[k] for k in ['recall', 'small_recall', 'precision', 'FP_per_image', 'macro_acne_recall', 'macro_F1']}
    d.update({f'recall_{LABELS[k]}': mm['per_class'][k]['recall'] for k in range(8)})
    d.update({f'precision_{LABELS[k]}': mm['per_class'][k]['precision'] for k in [4, 5, 6, 7]})
    return d


def key(p):
    return (p['class_id'], round(p['detector_score'], 8), tuple(round(v, 4) for v in p['bbox_xyxy']))


def multiclass(recs, th, source_of):
    """Above-threshold boxes of different classes overlapping IoU>=.5 in the same image (no GT used) — C1 rule."""
    c = Counter()
    for r in recs:
        t = th[r['image_id']] if isinstance(th, dict) else th
        ps = [p for p in r['predictions'] if p['detector_score'] >= t[p['class_id']]]
        if len(ps) < 2:
            continue
        o = iou([p['bbox_xyxy'] for p in ps], [p['bbox_xyxy'] for p in ps])
        for i in range(len(ps)):
            for j in range(i+1, len(ps)):
                if ps[i]['class_id'] != ps[j]['class_id'] and o[i, j] >= .5:
                    c['pairs'] += 1
                    c['sources:'+'|'.join(sorted([source_of(ps[i]), source_of(ps[j])]))] += 1
                    c['classes:'+'|'.join(sorted([LABELS[ps[i]['class_id']], LABELS[ps[j]['class_id']]]))] += 1
    return dict(c)


def mechanism(coco, recs_sys, recs_ref, th_sys, th_ref, hit_sys, hit_ref, classes):
    """Per GT of `classes` whose TP status differs between C2 and the reference model alone."""
    by_sys = {r['image_id']: r['predictions'] for r in recs_sys}
    by_ref = {r['image_id']: r['predictions'] for r in recs_ref}
    out = []
    for a in coco['annotations']:
        c = a['category_id']-1
        if c not in classes:
            continue
        s, rf = a['id'] in hit_sys, a['id'] in hit_ref
        if s == rf:
            continue
        x, y, w, h = a['bbox']
        g = [[x, y, x+w, y+h]]
        iid = a['image_id']
        ts, tr = th_sys[iid] if isinstance(th_sys, dict) else th_sys, th_ref[iid] if isinstance(th_ref, dict) else th_ref
        if rf and not s:   # loss
            cand = [p for p in by_ref[iid] if p['class_id'] == c and p['detector_score'] >= tr[c] and iou([p['bbox_xyxy']], g)[0, 0] >= .5]
            other = {key(p): p for p in by_sys[iid]}
            t_other = ts
        else:              # gain
            cand = [p for p in by_sys[iid] if p['class_id'] == c and p['detector_score'] >= ts[c] and iou([p['bbox_xyxy']], g)[0, 0] >= .5]
            other = {key(p): p for p in by_ref[iid]}
            t_other = tr
        if not cand:
            why = 'other'
        else:
            b = max(cand, key=lambda p: p['detector_score'])
            if key(b) not in other:
                why = 'cap'
            elif other[key(b)]['detector_score'] < t_other[c]:
                why = 'threshold'
            else:
                why = 'matching'
        out.append(dict(annotation_id=a['id'], image_id=iid, label=LABELS[c], transition='loss' if rf else 'gain', mechanism=why))
    return out


def panel(tr, coco, recs, held_maps, ref, out):
    from PIL import Image, ImageDraw
    from scripts.post_pilot_inference_audit_v1.engine import load_image
    rows = sorted([r for r in tr if r['scope'] == 'merged_held40' and r['reference'] == ref], key=lambda r: r['annotation_id'])
    L, G = 'loss', 'gain'
    spec = [('nodule_loss', lambda r: r['label'] == 'nodule' and r['transition'] == L, 3), ('hypertrophic_loss', lambda r: r['label'] == 'hypertrophic_scar' and r['transition'] == L, 3),
            ('atrophic_loss', lambda r: r['label'] == 'atrophic_scar' and r['transition'] == L, 3), ('melasma_loss', lambda r: r['label'] == 'melasma' and r['transition'] == L, 3),
            ('tiny_loss', lambda r: r['size'] == 'lt8px' and r['transition'] == L, 2),
            ('nodule_gain', lambda r: r['label'] == 'nodule' and r['transition'] == G, 2), ('hypertrophic_gain', lambda r: r['label'] == 'hypertrophic_scar' and r['transition'] == G, 2),
            ('atrophic_gain', lambda r: r['label'] == 'atrophic_scar' and r['transition'] == G, 2), ('melasma_gain', lambda r: r['label'] == 'melasma' and r['transition'] == G, 2),
            ('tiny_gain', lambda r: r['size'] == 'lt8px' and r['transition'] == G, 2)]
    chosen, carry, seen = [], 0, set()
    for name, f, n in spec:
        rs = [r for r in rows if f(r) and r['annotation_id'] not in seen][:n+carry]
        carry = n+carry-len(rs)
        seen |= {r['annotation_id'] for r in rs}
        chosen += [(name, r) for r in rs]
    chosen = chosen[:24]
    ann = {a['id']: a for a in coco['annotations']}
    ims = {i['id']: i for i in coco['images']}
    by = {k: {r['image_id']: r for r in recs[k]} for k in [ref, 'C2']}
    nrow = max(1, (len(chosen)+3)//4)
    sheet = Image.new('RGB', (4*610, nrow*330), '#222')
    d0 = ImageDraw.Draw(sheet)
    cache, cases = {}, []
    for i, (name, r) in enumerate(chosen):
        a = ann[r['annotation_id']]
        iid = a['image_id']
        if iid not in cache:
            cache = {iid: load_image(ims[iid])[:, :, ::-1]}
        img = cache[iid]
        x, y, w, h = a['bbox']
        side = max(160, 3*max(w, h))
        cx, cy = x+w/2, y+h/2
        x0, y0 = int(max(0, cx-side/2)), int(max(0, cy-side/2))
        x1, y1 = int(min(img.shape[1], cx+side/2)), int(min(img.shape[0], cy+side/2))
        for j, k in enumerate([ref, 'C2']):
            t = held_maps[k][iid]
            pic = Image.fromarray(np.ascontiguousarray(img[y0:y1, x0:x1])).convert('RGB')
            s = 300/max(pic.size)
            pic = pic.resize((max(1, int(pic.size[0]*s)), max(1, int(pic.size[1]*s))))
            d = ImageDraw.Draw(pic)
            for q in by[k][iid]['predictions']:
                if q['detector_score'] < t[q['class_id']]:
                    continue
                b = q['bbox_xyxy']
                if b[2] < x0 or b[0] > x1 or b[3] < y0 or b[1] > y1:
                    continue
                col = ('red' if k == ref else 'magenta') if q['class_id'] == a['category_id']-1 else 'orange'
                d.rectangle([(b[0]-x0)*s, (b[1]-y0)*s, (b[2]-x0)*s, (b[3]-y0)*s], outline=col, width=1)
            d.rectangle([(x-x0)*s, (y-y0)*s, (x+w-x0)*s, (y+h-y0)*s], outline='lime', width=2)
            hit = r['ref_TP'] if k == ref else r['C2_TP']
            d.text((3, 3), f"{k} {'TP' if hit else 'miss'}", fill='yellow')
            canvas = Image.new('RGB', (300, 300), '#111')
            canvas.paste(pic, (0, 0))
            sheet.paste(canvas, ((i % 4)*610+j*305, (i//4)*330))
        d0.text(((i % 4)*610+3, (i//4)*330+302), f"{name} img{iid} ann{a['id']} {r['label']} {r['size']} C2src={ROUTE2[a['category_id']-1]}", fill='white')
        cases.append(dict(slot=i, group=name, annotation_id=a['id'], image_id=iid, label=r['label'], size=r['size'], transition=r['transition'], C2_source=ROUTE2[a['category_id']-1]))
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=90)
    return cases


def main():
    protected_check()
    task('C2-07', 'IN_PROGRESS', 'analysis')
    with session('cpu', 'C2-07_analysis'):
        coco, folds, recs = load_all()
        raw_c2 = read_jsonl(C2_REC)
        caches = {k: Cache(coco, v) for k, v in recs.items()}
        res = thresholds(folds, caches, coco, recs)
        m, held_maps, full_th, _ = scopes(folds, caches, res)
        images = {im['id']: im for im in coco['images']}
        gmap = {int(k): v for k, v in read_json(FOLDS)['group_mapping'].items()}
        tr, mech, mc = [], {}, {}
        for scope, th in [('merged_held40', held_maps), ('full40_refit', full_th)]:
            hit = {k: caches[k].matched_ids(th[k]) for k in MODELS}
            for ref in REFS:
                for a in coco['annotations']:
                    x, y, w, h = a['bbox']
                    b, f = a['id'] in hit[ref], a['id'] in hit['C2']
                    tr.append(dict(scope=scope, reference=ref, annotation_id=a['id'], image_id=a['image_id'], group_id=gmap[a['image_id']], label=LABELS[a['category_id']-1],
                                   C2_source=ROUTE2[a['category_id']-1], size=size_bin([x, y, x+w, y+h], images[a['image_id']]), ref_TP=b, C2_TP=f, transition=TR[(b, f)]))
            mech[scope] = dict(
                B0_classes_vs_B0_alone=mechanism(coco, recs['C2'], recs['B0'], th['C2'], th['B0'], hit['C2'], hit['B0'], B0_CLASSES),
                FT2_classes_vs_FT2_alone=mechanism(coco, recs['C2'], recs['FT2'], th['C2'], th['FT2'], hit['C2'], hit['FT2'], [k for k in range(8) if k not in B0_CLASSES]))
            mc[scope] = dict(B0=multiclass(recs['B0'], th['B0'], lambda p: 'B0'), FT2=multiclass(recs['FT2'], th['FT2'], lambda p: 'FT2'),
                             C1=multiclass(read_jsonl(C1_REC), th['C1'], lambda p: p['source']), C2=multiclass(raw_c2, th['C2'], lambda p: p['source']))
        write_csv(RF/'GT_transitions.csv', tr, list(tr[0]))
        mrows = [dict(scope=s, comparison=c, **r) for s, v in mech.items() for c, rows in v.items() for r in rows]
        if mrows:
            write_csv(RF/'mechanism_by_id.csv', mrows, list(mrows[0]))
        mech_summary = {s: {c: dict(Counter(f"{r['label']}|{r['transition']}|{r['mechanism']}" for r in rows)) for c, rows in v.items()} for s, v in mech.items()}
        summ = {}
        for scope in ['merged_held40', 'full40_refit']:
            for ref in REFS:
                rs = [r for r in tr if r['scope'] == scope and r['reference'] == ref]
                c = lambda f: dict(Counter(r['transition'] for r in rs if f(r)))
                summ[f'{scope}|C2_vs_{ref}'] = dict(overall=c(lambda r: True), tiny=c(lambda r: r['size'] == 'lt8px'),
                                                     tiny_net=sum(r['transition'] == 'gain' for r in rs if r['size'] == 'lt8px')-sum(r['transition'] == 'loss' for r in rs if r['size'] == 'lt8px'),
                                                     by_class={l: c(lambda r, l=l: r['label'] == l) for l in LABELS}, by_size={z: c(lambda r, z=z: r['size'] == z) for z in ['lt8px', '8_16px', '16_32px', 'ge32px']})
        write_json(RF/'transitions_summary.json', dict(at=now(), transitions=summ))
        per_group, per_image = [], []
        for f in folds:
            row = dict(fold=f['name'], images=len(f['held_ids']))
            for k in MODELS:
                mm = caches[k].metrics(held_maps[k], f['held_ids'])
                row.update({f'{k}_TP': mm['TP'], f'{k}_FP': mm['FP'], f'{k}_recall': mm['recall'], f'{k}_precision': mm['precision'], f'{k}_tiny_recall': mm['small_recall']})
                row['GT'] = mm['GT']
            for ref in REFS:
                row[f'C2_vs_{ref}_dTP'] = row['C2_TP']-row[f'{ref}_TP']
                row[f'C2_vs_{ref}_dFP'] = row['C2_FP']-row[f'{ref}_FP']
            per_group.append(row)
        for im in coco['images']:
            row = dict(image_id=im['id'], group_id=gmap[im['id']])
            for k in MODELS:
                mm = caches[k].metrics(held_maps[k], [im['id']])
                row.update({f'{k}_TP': mm['TP'], f'{k}_FP': mm['FP']})
                row['GT'] = mm['GT']
            per_image.append(row)
        write_csv(RF/'per_group.csv', per_group, list(per_group[0]))
        write_csv(RF/'per_image_held.csv', per_image, list(per_image[0]))
        gt = np.stack([caches['B0'].denominators(f['held_ids'])[0] for f in folds])
        sz = np.stack([caches['B0'].denominators(f['held_ids'])[1] for f in folds])
        ns = np.array([len(f['held_ids']) for f in folds])
        boot = {}
        for scope, th in [('merged_held40', held_maps), ('full40_refit', full_th)]:
            cnt = {k: np.stack([caches[k].counts(th[k], f['held_ids']) for f in folds]) for k in MODELS}
            point = {k: flat(metric_counts(cnt[k].sum(0), gt.sum(0), sz.sum(0), int(ns.sum()))) for k in MODELS}
            rng = np.random.default_rng(SEED)
            S = {k: [] for k in MODELS}
            for _ in range(2000):
                ix = rng.integers(0, 8, 8)
                for k in MODELS:
                    mm = metric_counts(cnt[k][ix].sum(0), gt[ix].sum(0), sz[ix].sum(0), int(ns[ix].sum()))
                    S[k].append([np.nan if v is None else v for v in flat(mm).values()])
            boot[scope] = {}
            for ref in REFS:
                d = np.array(S['C2'], float)-np.array(S[ref], float)
                boot[scope][f'C2_minus_{ref}'] = {lab: dict(point=None if point['C2'][lab] is None or point[ref][lab] is None else point['C2'][lab]-point[ref][lab],
                                                            CI95=np.quantile(d[np.isfinite(d[:, j]), j], [.025, .975]).tolist() if np.isfinite(d[:, j]).any() else None,
                                                            valid_repeats=int(np.isfinite(d[:, j]).sum())) for j, lab in enumerate(BOOT)}
        write_json(RF/'paired_bootstrap.json', dict(at=now(), repeats=2000, seed=SEED, unit='8 inferred source groups (fold held sets; not patients); pooled TP/FP/denominators recomputed per replicate',
                                                    results=boot, note='CI does not change the gate; val reused across rounds'))
        cases = {ref: panel(tr, coco, recs, held_maps, ref, RF/f'panel/C2_vs_{ref}_merged_held.jpg') for ref in ['B0', 'FT2']}
        write_json(RF/'analysis.json', dict(at=now(), mechanism_summary=mech_summary, mechanism_rule=read_json(CF/'protocol.json')['analysis']['mechanism'], same_region_multiclass=mc))
        write_json(RF/'visual_review.json', dict(at=now(), status='PENDING_DIRECT_REVIEW', panels={ref: str(RF/f'panel/C2_vs_{ref}_merged_held.jpg') for ref in cases}, cases=cases,
                                                 legend='lime GT; red reference same class; magenta C2 same class; orange other class; merged-held thresholds; left reference, right C2',
                                                 rule='fixed before scoring: losses before gains; nodule->hypertrophic->atrophic->melasma->tiny; sorted by annotation id; technical notes only, no GT edits'))
    task('C2-07', 'IN_PROGRESS', 'GT_transitions.csv, mechanism_by_id.csv, transitions_summary.json, per_group.csv, paired_bootstrap.json, analysis.json, panels written; visual review pending')
    for k, v in summ.items():
        print(k, v['overall'], 'tiny_net', v['tiny_net'], 'nodule', v['by_class']['nodule'], 'hyp', v['by_class']['hypertrophic_scar'], flush=True)
    print('MECH', mech_summary['merged_held40'], flush=True)
    print('MULTICLASS held', {k: v.get('pairs', 0) for k, v in mc['merged_held40'].items()}, flush=True)


if __name__ == '__main__':
    main()
