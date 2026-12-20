"""NB1-04 (CPU part): geometry roundtrip, affine/flip oracle, ID lineage, real affine-fallback rate over the schedule, input panel."""
import random
from collections import Counter
import cv2
import numpy as np
from .common import *
from .data import Inputs, ViewCache, augment, affine_matrix, apply_boxes, S, TRANSLATE, SCALE
from scripts.skin_multicondition_v1.error_analysis import size_bin


def roundtrip(pool):
    """Letterbox boxes -> source coordinates must equal clipped source boxes (arithmetic, no augmentation)."""
    vc = ViewCache(pool)
    worst = 0.
    for r in pool:
        x0, y0, x1, y1 = r['window']
        w, h = x1-x0, y1-y0
        ratio = S/max(w, h)
        nw, nh = min(int(np.ceil(w*ratio)), S), min(int(np.ceil(h*ratio)), S)
        sc = (nw/w, nh/h)
        pad = (int(round((S-nw)/2-.1)), int(round((S-nh)/2-.1)))
        b, ids = vc.boxes(r, sc, pad)
        back = (b-np.array([pad[0], pad[1], pad[0], pad[1]]))/np.array([sc[0], sc[1], sc[0], sc[1]])+np.array([x0, y0, x0, y0])
        src = np.array([np.clip(a['original_box'], [x0, y0, x0, y0], [x1, y1, x1, y1]) for a in r['annotations']]).reshape(-1, 4)
        if len(src):
            worst = max(worst, float(np.abs(back-src).max()))
        assert list(ids) == [a['annotation_id'] for a in r['annotations']]
    return worst


def affine_oracle(cache, pool, n=12):
    """Rasterize each GT as a labelled mask, warp the mask with the same matrix; mask bbox must match transformed boxes."""
    fulls = [r for r in pool if r['kind'] == 'full'][:n]
    errs, flips = [], []
    for k, r in enumerate(fulls):
        it = cache.get(r['id'])
        for seed in [11*k+1, 11*k+2]:
            random.seed(seed)
            s, tx, ty = random.uniform(1-SCALE, 1+SCALE), random.uniform(-TRANSLATE, TRANSLATE), random.uniform(-TRANSLATE, TRANSLATE)
            M = affine_matrix(s, tx, ty)
            nb = apply_boxes(it['boxes'], M)
            for j in range(min(len(it['boxes']), 6)):
                m = np.zeros((S, S), np.uint8)
                x0, y0, x1, y1 = np.round(it['boxes'][j]).astype(int)
                if x1-x0 < 6 or y1-y0 < 6:
                    continue
                m[y0:y1, x0:x1] = 255
                wm = cv2.warpAffine(m, M[:2], (S, S), flags=cv2.INTER_NEAREST)
                ys, xs = np.nonzero(wm)
                if not len(xs):
                    continue
                errs.append(float(np.abs(np.array([xs.min(), ys.min(), xs.max()+1, ys.max()+1])-nb[j]).max()))
        out = augment(it, 'full', 999+k)
        if out['flags']['flip'] and out['flags']['affine'] == 'none':
            flips.append(True)
    return dict(boxes_checked=len(errs), max_px_error=max(errs), p95_px_error=float(np.quantile(errs, .95)), note='mask rasterization quantization ~2px expected')


def fallback_rate(pool, order):
    """Exact replay of the affine draws for every scheduled full input (boxes only)."""
    rows = {r['id']: r for r in pool}
    cache = ViewCache(pool)
    stats = Counter()
    lost = Counter()
    for o in order:
        if rows[o['view_id']]['kind'] != 'full':
            continue
        r = rows[o['view_id']]
        x0, y0, x1, y1 = r['window']
        w, h = x1-x0, y1-y0
        ratio = S/max(w, h)
        nw, nh = min(int(np.ceil(w*ratio)), S), min(int(np.ceil(h*ratio)), S)
        b, _ = cache.boxes(r, (nw/w, nh/h), (int(round((S-nw)/2-.1)), int(round((S-nh)/2-.1))))
        random.seed(o['augmentation_seed'])
        s, tx, ty = random.uniform(1-SCALE, 1+SCALE), random.uniform(-TRANSLATE, TRANSLATE), random.uniform(-TRANSLATE, TRANSLATE)
        nb = apply_boxes(b, affine_matrix(s, tx, ty))
        a0 = (b[:, 2]-b[:, 0])*(b[:, 3]-b[:, 1])*s*s
        a1 = np.clip(nb[:, 2]-nb[:, 0], 0, None)*np.clip(nb[:, 3]-nb[:, 1], 0, None)
        bad = (a1/np.maximum(a0, 1e-16) < .5).sum() if len(b) else 0
        key = 'fallback_parent_full' if o['tag'] == 'FULL_FALLBACK_NO_SAFE_TILE' else 'full_slot'
        stats[(key, 'AFFINE_FALLBACK' if bad else 'applied')] += 1
        lost['GT_that_would_be_cut'] += int(bad)
    out = {f'{k}_{v}': c for (k, v), c in stats.items()}
    total = sum(stats.values())
    out.update(full_inputs=total, fallback_rate=sum(c for (k, v), c in stats.items() if v == 'AFFINE_FALLBACK')/total, **lost)
    return out


def panel(inputs, order, pool, out):
    from PIL import Image, ImageDraw
    rows = {r['id']: r for r in pool}
    tr = read_json(DATA/'coco/train.json')
    ims = {i['id']: i for i in tr['images']}
    anns = {a['id']: a for a in tr['annotations']}
    def has(o, pred):
        return any(pred(a) for a in rows[o['view_id']]['annotations'])
    tiny = lambda a: size_bin([*a['original_box']], ims[rows_parent[a['annotation_id']]]) == 'lt8px'
    rows_parent = {a['id']: a['image_id'] for a in tr['annotations']}
    picks = []
    rules = [('full_affine_applied', lambda o: o['slot'] == 0 and o['tag'] == 'full'), ('tile_nodule', lambda o: o['view_kind'] == 'tile' and has(o, lambda a: a['class_id'] == 4)),
             ('tile_hypertrophic', lambda o: o['view_kind'] == 'tile' and has(o, lambda a: a['class_id'] == 7)), ('tile_atrophic', lambda o: o['view_kind'] == 'tile' and has(o, lambda a: a['class_id'] == 6)),
             ('tile_clipped', lambda o: o['view_kind'] == 'tile' and has(o, lambda a: a['retained_fraction'] < 1)), ('tile_tiny', lambda o: o['view_kind'] == 'tile' and has(o, tiny)),
             ('FULL_FALLBACK_NO_SAFE_TILE', lambda o: o['tag'] == 'FULL_FALLBACK_NO_SAFE_TILE'), ('full_nodule', lambda o: o['slot'] == 0 and has(o, lambda a: a['class_id'] == 4))]
    used = set()
    for name, rule in rules:
        o = next((o for o in order[:7600] if rule(o) and o['view_id'] not in used), None)
        if o:
            used.add(o['view_id'])
            picks.append((name, o))
    # one AFFINE_FALLBACK example if any in first 10 epochs
    for o in order[:7600]:
        if o['slot'] == 0 and o['view_id'] not in used:
            it = inputs.item(o)
            if it['flags']['affine'] == 'AFFINE_FALLBACK':
                picks.append(('AFFINE_FALLBACK', o))
                break
    colors = {4: 'red', 6: 'yellow', 7: 'magenta'}
    sheet = Image.new('RGB', (4*420, ((len(picks)+3)//4)*440), '#222')
    d0 = ImageDraw.Draw(sheet)
    cases = []
    for i, (name, o) in enumerate(picks):
        it = inputs.item(o)
        pic = Image.fromarray(it['img'].permute(1, 2, 0).numpy())
        d = ImageDraw.Draw(pic)
        for b, c, a in zip(it['boxes'], it['cls'], it['ids']):
            d.rectangle(b.tolist(), outline=colors.get(int(c), 'cyan'), width=3 if int(c) in colors else 1)
        pic = pic.resize((420, 420))
        sheet.paste(pic, ((i % 4)*420, (i//4)*440))
        d0.text(((i % 4)*420+3, (i//4)*440+422), f"{name} {o['view_id']} e{o['epoch']}p{o['position']} {it['flags']['affine']} flip={it['flags']['flip']} n={len(it['ids'])}", fill='white')
        src_ids = [a['annotation_id'] for a in rows[o['view_id']]['annotations']]
        cases.append(dict(case=name, view_id=o['view_id'], epoch=o['epoch'], position=o['position'], flags=it['flags'], GT_in=len(src_ids), GT_out=len(it['ids']), ids_preserved=list(it['ids']) == src_ids,
                          classes_match=[int(c) for c in it['cls']] == [a['class_id'] for a in rows[o['view_id']]['annotations']]))
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=90)
    return cases


def main():
    task('NB1-04', 'IN_PROGRESS', 'geometry/augmentation QA')
    with session('cpu', 'NB1-04_geometry'):
        pool = read_jsonl(CN/'pool_manifest.jsonl')
        order = read_jsonl(CN/'sample_order.jsonl')
        rt = roundtrip(pool)
        inputs = Inputs(pool, order, limit_GiB=1.)
        orc = affine_oracle(inputs.cache, pool)
        fb = fallback_rate(pool, order)
        # ID lineage on 200 scheduled inputs spread over the run
        lin = []
        for o in order[::228]:
            it = inputs.item(o)
            src = [a['annotation_id'] for a in inputs.pool[o['view_id']]['annotations']]
            lin.append(list(it['ids']) == src and len(it['boxes']) == len(src) and bool(np.all(it['boxes'][:, 2] > it['boxes'][:, 0])) if len(src) else True)
        cases = panel(inputs, order, pool, RN/'panel/inputs.jpg')
        g = dict(at=now(), roundtrip_max_source_px=rt, roundtrip_pass=rt <= .1, affine_oracle=orc, affine_fallback=fb, lineage_inputs_checked=len(lin), lineage_all_ok=all(lin),
                 panel=str(RN/'panel/inputs.jpg'), panel_cases=cases, transforms='letterbox -> [full] affine(translate .05, scale .2) or identity fallback -> RandomHSV(.015,.3,.2) -> fliplr .5 -> RGB',
                 no_small_box_filter=True, albumentations_installed=False, train_vs_inference='train: square letterbox 1280 and only safe tiles; inference P0: rect letterbox and every geometric tile (no GT)')
        write_json(RN/'geometry_checks.json', g)
        assert g['roundtrip_pass'] and g['lineage_all_ok'] and all(c['ids_preserved'] and c['classes_match'] for c in cases)
    task('NB1-04', 'IN_PROGRESS', f"geometry PASS (roundtrip {rt:.2e}px, affine fallback {fb['fallback_rate']:.3f}); panel needs review; training checks next")
    print('GEOMETRY', rt, orc, fb, flush=True)


if __name__ == '__main__':
    main()
