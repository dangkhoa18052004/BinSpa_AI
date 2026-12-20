"""F2-11 (CPU): GT transitions FT2 vs B0/NB1/C1/FT1 (both scopes), per-group and per-image, paired group bootstrap,
two fixed-rule panels (FT2 vs B0, FT2 vs FT1). Copied from scripts/b0_ft_nb1_v1/analysis.py with FT2 as the candidate."""
from collections import Counter
import numpy as np
from .common import *
from .evaluate import load_all, thresholds, scopes, MODELS
from scripts.skin_multicondition_v4.cache import Cache, metric_counts
from scripts.skin_multicondition_v1.error_analysis import size_bin

REFS = ['B0', 'NB1', 'C1', 'FT1']
TR = {(True, True): 'both', (True, False): 'loss', (False, True): 'gain', (False, False): 'neither'}
BOOT = ['recall', 'small_recall', 'precision', 'FP_per_image', 'macro_acne_recall', 'macro_F1'] + [f'recall_{l}' for l in LABELS] + [f'precision_{LABELS[k]}' for k in [4, 5, 6, 7]]


def flat(mm):
    d = {k: mm[k] for k in ['recall', 'small_recall', 'precision', 'FP_per_image', 'macro_acne_recall', 'macro_F1']}
    d.update({f'recall_{LABELS[k]}': mm['per_class'][k]['recall'] for k in range(8)})
    d.update({f'precision_{LABELS[k]}': mm['per_class'][k]['precision'] for k in [4, 5, 6, 7]})
    return d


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
    by = {k: {r['image_id']: r for r in recs[k]} for k in [ref, 'FT2']}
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
        for j, k in enumerate([ref, 'FT2']):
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
            hit = r['ref_TP'] if k == ref else r['FT2_TP']
            d.text((3, 3), f"{k} {'TP' if hit else 'miss'}", fill='yellow')
            canvas = Image.new('RGB', (300, 300), '#111')
            canvas.paste(pic, (0, 0))
            sheet.paste(canvas, ((i % 4)*610+j*305, (i//4)*330))
        d0.text(((i % 4)*610+3, (i//4)*330+302), f"{name} img{iid} ann{a['id']} {r['label']} {r['size']}", fill='white')
        cases.append(dict(slot=i, group=name, annotation_id=a['id'], image_id=iid, label=r['label'], size=r['size'], transition=r['transition']))
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=90)
    return cases


def main():
    protected_check()
    task('F2-11', 'IN_PROGRESS', 'analysis')
    with session('cpu', 'F2-11_analysis'):
        coco, folds, recs = load_all()
        caches = {k: Cache(coco, v) for k, v in recs.items()}
        res = thresholds(folds, caches, coco, recs)
        m, held_maps, full_th, _ = scopes(folds, caches, res)
        images = {im['id']: im for im in coco['images']}
        gmap = {int(k): v for k, v in read_json(FOLDS)['group_mapping'].items()}
        tr = []
        for scope, th in [('merged_held40', held_maps), ('full40_refit', full_th)]:
            hit = {k: caches[k].matched_ids(th[k]) for k in MODELS}
            for ref in REFS:
                for a in coco['annotations']:
                    x, y, w, h = a['bbox']
                    b, f = a['id'] in hit[ref], a['id'] in hit['FT2']
                    tr.append(dict(scope=scope, reference=ref, annotation_id=a['id'], image_id=a['image_id'], group_id=gmap[a['image_id']], label=LABELS[a['category_id']-1],
                                   size=size_bin([x, y, x+w, y+h], images[a['image_id']]), ref_TP=b, FT2_TP=f, transition=TR[(b, f)]))
        write_csv(RF/'GT_transitions.csv', tr, list(tr[0]))
        summ = {}
        for scope in ['merged_held40', 'full40_refit']:
            for ref in REFS:
                rs = [r for r in tr if r['scope'] == scope and r['reference'] == ref]
                c = lambda f: dict(Counter(r['transition'] for r in rs if f(r)))
                summ[f'{scope}|FT2_vs_{ref}'] = dict(overall=c(lambda r: True), tiny=c(lambda r: r['size'] == 'lt8px'),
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
                row[f'FT2_vs_{ref}_dTP'] = row['FT2_TP']-row[f'{ref}_TP']
                row[f'FT2_vs_{ref}_dFP'] = row['FT2_FP']-row[f'{ref}_FP']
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
                d = np.array(S['FT2'], float)-np.array(S[ref], float)
                boot[scope][f'FT2_minus_{ref}'] = {lab: dict(point=None if point['FT2'][lab] is None or point[ref][lab] is None else point['FT2'][lab]-point[ref][lab],
                                                             CI95=np.quantile(d[np.isfinite(d[:, j]), j], [.025, .975]).tolist() if np.isfinite(d[:, j]).any() else None,
                                                             valid_repeats=int(np.isfinite(d[:, j]).sum())) for j, lab in enumerate(BOOT)}
        write_json(RF/'paired_bootstrap.json', dict(at=now(), repeats=2000, seed=SEED, unit='8 inferred source groups (fold held sets; not patients); pooled TP/FP/denominators recomputed per replicate',
                                                    results=boot, note='CI does not change the gate; one seed; val reused across rounds'))
        cases = {ref: panel(tr, coco, recs, held_maps, ref, RF/f'panel/FT2_vs_{ref}_merged_held.jpg') for ref in ['B0', 'FT1']}
        write_json(RF/'visual_review.json', dict(at=now(), status='PENDING_DIRECT_REVIEW', panels={ref: str(RF/f'panel/FT2_vs_{ref}_merged_held.jpg') for ref in cases}, cases=cases,
                                                 legend='lime GT; red reference same class; magenta FT2 same class; orange other class; merged-held thresholds; left reference, right FT2',
                                                 rule='fixed before scoring: losses before gains; nodule->hypertrophic->atrophic->melasma->tiny; sorted by annotation id; technical notes only, no GT edits'))
    task('F2-11', 'IN_PROGRESS', 'GT_transitions.csv, transitions_summary.json, per_group.csv, per_image_held.csv, paired_bootstrap.json, panels written; latency + visual review pending')
    for k, v in summ.items():
        print(k, v['overall'], 'tiny_net', v['tiny_net'], flush=True)


if __name__ == '__main__':
    main()
