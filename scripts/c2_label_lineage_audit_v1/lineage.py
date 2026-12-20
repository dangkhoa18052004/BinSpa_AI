"""Step 1: independent lineage of every train/val author shape through every stage (L0-L7).
python -m scripts.c2_label_lineage_audit_v1.lineage
Outputs: annotation_lineage.csv, lineage_checks.json, _lineage.pkl (intermediate for geometry/panels)."""
import base64
import csv
import hashlib
import math
import pickle
from collections import Counter, defaultdict

import cv2
import numpy as np
from PIL import Image

from .common import *
from scripts.skin_multicondition_v1.recall_recovery import tile_windows
from scripts.skin_multicondition_v1.error_analysis import gt_by_image, size_bin
from scripts.nb1_parent_context_v1 import data as nb1data

import ultralytics.data.utils as uutils
from ultralytics.data.augment import LetterBox
from ultralytics.utils.instance import Instances
from ultralytics.data.utils import load_dataset_cache_file


def _no_write(*a, **k):
    raise RuntimeError('Ultralytics attempted to rewrite an image; refused in this read-only audit')


uutils._replace_image = _no_write  # verify_image_label must never write in this round


# ---------------------------------------------------------------- polygon geometry
def shoelace(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5*abs(np.dot(x, np.roll(y, -1))-np.dot(y, np.roll(x, -1)))


def self_intersects(p):
    n = len(p)
    if n < 4:
        return False
    a = p
    b = np.roll(p, -1, 0)

    def orient(p1, p2, p3):
        return np.sign((p2[..., 0]-p1[..., 0])*(p3[..., 1]-p1[..., 1])-(p2[..., 1]-p1[..., 1])*(p3[..., 0]-p1[..., 0]))
    A1, B1 = a[:, None], b[:, None]
    A2, B2 = a[None], b[None]
    o1, o2 = orient(A1, B1, A2), orient(A1, B1, B2)
    o3, o4 = orient(A2, B2, A1), orient(A2, B2, B1)
    proper = (o1*o2 < 0) & (o3*o4 < 0)
    i, j = np.indices((n, n))
    nonadj = (np.abs(i-j) > 1) & ~((i == 0) & (j == n-1)) & ~((j == 0) & (i == n-1))
    return bool((proper & nonadj).any())


def poly_geometry(points, W, H):
    p = np.asarray(points, float)
    out = dict(n_vertices=len(p))
    finite = p.ndim == 2 and p.shape[1] == 2 and np.isfinite(p).all()
    distinct = len(np.unique(p, axis=0)) if finite else 0
    raw = np.r_[p.min(0), p.max(0)]
    clip = np.clip(raw, [0, 0, 0, 0], [W, H, W, H])
    area = shoelace(p) if finite else 0.
    hull = cv2.convexHull(p.astype(np.float32))
    hull_area = float(cv2.contourArea(hull)) if len(hull) >= 3 else 0.
    (cx, cy), (rw, rh), ang = cv2.minAreaRect(p.astype(np.float32))
    si = self_intersects(p) if finite else True
    raw_area = (raw[2]-raw[0])*(raw[3]-raw[1])
    valid = bool(finite and distinct >= 3 and area > 0 and not si)
    out.update(raw=raw.tolist(), clip=clip.tolist(), polygon_area=float(area), self_intersect=si, distinct_vertices=int(distinct),
               polygon_valid=valid, fill=float(area/raw_area) if valid and raw_area > 0 else None,
               solidity=float(area/hull_area) if valid and hull_area > 0 else None,
               mar_elongation=float(max(rw, rh)/max(min(rw, rh), 1e-9)) if valid else None)
    return out


def author_box(box):
    b = np.asarray(box, float)
    xs, ys = b[:, 0], b[:, 1]
    rect = bool(len(b) == 4 and len(set(np.round(xs, 9))) <= 2 and len(set(np.round(ys, 9))) <= 2)
    return [xs.min(), ys.min(), xs.max(), ys.max()], rect


def from_yolo(v, w, h):
    x, y, bw, bh = v
    return [(x-bw/2)*w, (y-bh/2)*h, (x+bw/2)*w, (y+bh/2)*h]


def dev(a, b):
    return float(np.max(np.abs(np.asarray(a, float)-np.asarray(b, float))))


# ---------------------------------------------------------------- letterbox, two implementations
def lb_independent(box, w0, h0):
    r = S/max(w0, h0)
    nw, nh = (min(math.ceil(w0*r), S), min(math.ceil(h0*r), S)) if r != 1 else (w0, h0)
    dw, dh = (S-nw)/2, (S-nh)/2
    left, top = int(round(dw-.1)), int(round(dh-.1))
    sx, sy = nw/w0, nh/h0
    b = np.asarray(box, float)
    return [b[0]*sx+left, b[1]*sy+top, b[2]*sx+left, b[3]*sy+top]


def lb_ultralytics(boxes_norm_xywh, w0, h0):
    """Actual Ultralytics LetterBox (training path: load_image long side -> imgsz with ceil, then LetterBox(new_shape, scaleup=False))."""
    r = S/max(h0, w0)
    nw, nh = (min(math.ceil(w0*r), S), min(math.ceil(h0*r), S)) if r != 1 else (w0, h0)
    img = np.zeros((nh, nw, 3), np.uint8)
    inst = Instances(np.asarray(boxes_norm_xywh, np.float32).reshape(-1, 4), segments=np.zeros((0, 1000, 2), np.float32),
                     keypoints=None, bbox_format='xywh', normalized=True)
    labels = dict(img=img, instances=inst, cls=np.zeros((len(boxes_norm_xywh), 1)), ori_shape=(h0, w0), resized_shape=(nh, nw), ratio_pad=(nh/h0, nw/w0))
    out = LetterBox(new_shape=(S, S), scaleup=False)(labels=labels)
    out['instances'].convert_bbox('xyxy')
    return out['instances'].bboxes.astype(float)


def nb1_view(dummy, row):
    img, scale = nb1data.resize_view(dummy, row['window'])
    lb, pad = nb1data.letterbox(img)
    b, ids = nb1data.ViewCache.boxes(None, row, scale, pad)
    return b, ids, scale, pad


# ---------------------------------------------------------------- main
def main():
    assert_protocol_locked()
    with cpu_session('lineage'):
        run()


def run():
    man = {r['image_id']: r for r in read_jsonl(DATA/'manifest.jsonl')}
    coco = {s: read_json(DATA/f'coco/{s}.json') for s in ('train', 'val')}
    coco_ann = {a['id']: (s, a) for s in coco for a in coco[s]['annotations']}
    coco_img = {i['id']: (s, i) for s in coco for i in coco[s]['images']}
    cats_ok = all(coco[s]['categories'] == [{'id': i+1, 'name': n} for i, n in enumerate(LABELS)] for s in coco)
    import yaml
    yA = yaml.safe_load((DATA/'data.yaml').read_text(encoding='utf-8'))
    yB = yaml.safe_load((RR/'data.yaml').read_text(encoding='utf-8'))
    names_ok = dict(stage_A=[yA['names'][k] for k in sorted(yA['names'], key=int)] == LABELS, stage_B=[yB['names'][k] for k in sorted(yB['names'], key=int)] == LABELS, coco_categories=cats_ok)
    master = {int(r['source_id']): r for r in csv.DictReader((ROOT/'datasets/acnedet_master_split.csv').open(encoding='utf-8-sig'))}
    ids = sorted(i for i, r in man.items() if r['split'] in ('train', 'val'))
    assert len(ids) == 230

    rows, checks = [], defaultdict(lambda: dict(n=0, max_dev=0., over_tol=0, ids=[]))
    img_checks, mism = [], []

    def chk(stage, split, label, d, tol, aid):
        c = checks[(stage, split, label)]
        c['n'] += 1
        c['max_dev'] = max(c['max_dev'], d)
        if d > tol:
            c['over_tol'] += 1
            if len(c['ids']) < 20:
                c['ids'].append(aid)

    geom = {}
    for sid in ids:
        m = man[sid]
        split = m['split']
        assert master[sid]['split'] == split
        lm_path = AUTHOR/'labelme'/f'{sid}.json'
        lm = read_json(lm_path)
        ip = AUTHOR/'images'/f'{sid}.jpg'
        with Image.open(ip) as im:
            W, H = im.size
            exif = im.getexif().get(274, 1)
        emb = hashlib.sha256(base64.b64decode(lm['imageData'])).hexdigest()
        src_sha = sha(ip)
        exp_img = DATA/'yolo/images'/split/f'{sid}.jpg'
        ic = dict(source_id=sid, split=split, labelme_stem_eq_image_stem=True, imagePath=lm.get('imagePath'),
                  embedded_sha_eq_image=emb == src_sha, manifest_sha_eq=m['sha256'] == src_sha, exported_image_sha_eq=sha(exp_img) == src_sha,
                  labelme_size_eq=(lm['imageWidth'], lm['imageHeight']) == (W, H), manifest_size_eq=(m['width'], m['height']) == (W, H),
                  coco_image=coco_img.get(sid, (None, {}))[0] == split and (coco_img[sid][1]['width'], coco_img[sid][1]['height']) == (W, H),
                  exif_orientation=exif, n_shapes=len(lm['shapes']), manifest_annotations=len(m['annotations']), annotation_sha_eq=sha(lm_path) == m['annotation_sha256'])
        img_checks.append(ic)
        if not all(v for k, v in ic.items() if k.endswith('_eq') or k == 'coco_image') or exif != 1 or ic['n_shapes'] != ic['manifest_annotations']:
            mism.append(('image', sid, {k: v for k, v in ic.items()}))
        man_ann = {a['annotation_id']: a for a in m['annotations']}
        yolo_lines = (DATA/'yolo/labels'/split/f'{sid}.txt').read_text().splitlines()
        target_order = [a['annotation_id'] for a in m['annotations'] if a['class_id'] is not None]
        assert len(yolo_lines) == len(target_order)
        yolo_by_aid = dict(zip(target_order, yolo_lines))
        # actual Ultralytics label verification (stage A train / val)
        res = uutils.verify_image_label((str(exp_img), str(DATA/'yolo/labels'/split/f'{sid}.txt'), '', False, 8, 0, 0, False))
        ul_lb, ul_shape, ul_msg = res[1], res[2], res[9]
        ul_dups = len(target_order)-len(ul_lb)
        ic.update(ultralytics_shape_eq=tuple(ul_shape) == (H, W), ultralytics_duplicates_removed=ul_dups, ultralytics_msg=ul_msg)
        if ul_dups or tuple(ul_shape) != (H, W) or ul_msg:
            mism.append(('ultralytics', sid, ul_dups, ul_shape, ul_msg))
        ul_by_aid = dict(zip(target_order, ul_lb)) if not ul_dups else {}
        ul_lb_boxes = lb_ultralytics(ul_lb[:, 1:], W, H) if len(ul_lb) else np.zeros((0, 4))
        ul_lb_by_aid = dict(zip(target_order, ul_lb_boxes)) if not ul_dups else {}
        for j, s in enumerate(lm['shapes']):
            aid = sid*10000+j+1
            lab = s['label']
            cls = LABELS.index(lab) if lab in LABELS else None
            g = poly_geometry(s['points'], W, H)
            ab, rect = author_box(s['box'])
            r = dict(annotation_id=aid, source_id=sid, shape_index=j, split=split, group_id=m['group_id'], image_w=W, image_h=H,
                     source_label=lab, mapped_class_id=cls, target=cls is not None, author_box_is_rect=rect,
                     dev_author_box_vs_polygon=dev(ab, g['raw']), clipped=g['raw'] != g['clip'], **{k: v for k, v in g.items() if k not in ('raw', 'clip')},
                     poly_bbox_raw=[round(v, 4) for v in g['raw']], canonical_expected=[round(v, 4) for v in g['clip']])
            chk('L1b_author_box_vs_polygon', split, lab, r['dev_author_box_vs_polygon'], TOL['author_box'], aid)
            ma = man_ann.get(aid)
            if ma is None:
                r['manifest'] = 'MISSING'
                mism.append(('manifest_missing', aid))
            else:
                r['manifest_label_eq'] = ma['source_label'] == lab and ma['class_id'] == cls and ma['source_shape_index'] == j
                r['manifest_points_eq'] = ma['source_geometry']['points'] == s['points']
                r['dev_manifest_raw'] = dev(ma['source_geometry']['bbox_xyxy'], g['raw'])
                r['dev_manifest_bbox'] = dev(ma['bbox_xyxy'], g['clip'])
                r['manifest_status'] = ma['validation_status']
                chk('L2_manifest_bbox', split, lab, r['dev_manifest_bbox'], TOL['f64'], aid)
                chk('L2_manifest_raw', split, lab, r['dev_manifest_raw'], TOL['f64'], aid)
                if not (r['manifest_label_eq'] and r['manifest_points_eq']):
                    mism.append(('manifest_label_or_points', aid))
            ca = coco_ann.get(aid)
            if cls is None:
                r['coco'] = 'ABSENT_AS_EXPECTED' if ca is None else 'UNEXPECTED_PRESENT'
                r['drop_reason'] = f'non_target_source_label:{lab}'
                if ca is not None:
                    mism.append(('coco_non_target_present', aid))
            else:
                if ca is None:
                    r['coco'] = 'MISSING'
                    mism.append(('coco_missing', aid))
                else:
                    cs, c = ca
                    x, y, w, h_ = c['bbox']
                    r['coco'] = 'OK' if (cs == split and c['image_id'] == sid and c['category_id']-1 == cls) else 'MISMATCH'
                    r['dev_coco'] = dev([x, y, x+w, y+h_], g['clip'])
                    chk('L3_coco', split, lab, r['dev_coco'], TOL['f64'], aid)
                    if r['coco'] != 'OK':
                        mism.append(('coco_mismatch', aid))
                v = list(map(float, yolo_by_aid[aid].split()))
                r['yolo_class_eq'] = int(v[0]) == cls
                r['dev_yolo'] = dev(from_yolo(v[1:], W, H), g['clip'])
                chk('L4_yolo_txt', split, lab, r['dev_yolo'], TOL['yoloA'], aid)
                if not r['yolo_class_eq']:
                    mism.append(('yolo_class', aid))
                if aid in ul_by_aid:
                    u = ul_by_aid[aid]
                    r['dev_ultralytics_A'] = dev(from_yolo(u[1:].astype(float), W, H), g['clip'])
                    r['ultralytics_class_eq'] = int(u[0]) == cls
                    chk('L4u_ultralytics_verify', split, lab, r['dev_ultralytics_A'], TOL['f32'], aid)
                    ind = lb_independent(g['clip'], W, H)
                    r['full1280_box'] = [round(t, 3) for t in ind]
                    r['dev_letterbox_A'] = dev(ul_lb_by_aid[aid], ind)
                    chk('L7_letterbox_full_ultralytics_vs_independent', split, lab, r['dev_letterbox_A'], TOL['lb32'], aid)
                im_meta = dict(width=W, height=H)
                r['size_bin_full1280'] = size_bin(g['clip'], im_meta)
            bw, bh = g['clip'][2]-g['clip'][0], g['clip'][3]-g['clip'][1]
            r.update(w=bw, h=bh, area=bw*bh, side_geo=math.sqrt(max(bw*bh, 0)), side_1280_full=math.sqrt(max(bw*bh, 0))*S/max(W, H),
                     side_1280_tile=math.sqrt(max(bw*bh, 0))*S/TILE if max(W, H) > TILE else None,
                     aspect=max(bw, bh)/max(min(bw, bh), 1e-9), degenerate=bw < 1 or bh < 1)
            # inference-window coverage (val and train alike; tile1920 overlap .25 as the C2 P0 pipeline)
            wins = tile_windows(W, H, TILE)
            inside = [wn for wn in wins if g['clip'][0] >= wn[0] and g['clip'][1] >= wn[1] and g['clip'][2] <= wn[2] and g['clip'][3] <= wn[3]]
            r['n_tile1920_windows_containing'] = len(inside)
            rows.append(r)
            geom[aid] = dict(points=s['points'], raw=g['raw'], clip=g['clip'], label=lab, sid=sid, split=split)

    # ---------------- B0 stage B: recall_recovery_v1 pool
    tr_gts = gt_by_image(coco['train'])
    rr = read_jsonl(RR/'manifest.jsonl')
    rr_ex = read_jsonl(RR/'excluded.jsonl')
    cache = load_dataset_cache_file(RR/'labels/train.cache')
    cache_by = {Path(l['im_file']).name: l for l in cache['labels']}
    by_aid = {r['annotation_id']: r for r in rows}
    stageB = dict(views=len(rr), excluded=len(rr_ex), view_set_matches_rule=None, problems=[])
    expected_views, expected_excl = {}, {}
    for im in coco['train']['images']:
        iid, W, H = im['id'], im['width'], im['height']
        wins = [(0, 0, W, H)]+tile_windows(W, H, TILE)
        for n, wn in enumerate(wins):
            x0, y0, x1, y1 = wn
            rows_ = []
            bad = []
            for gt in tr_gts[iid]:
                b = np.asarray(geom[gt['ann_id']]['clip'])
                c = [max(b[0], x0), max(b[1], y0), min(b[2], x1), min(b[3], y1)]
                if c[2]-c[0] <= 0 or c[3]-c[1] <= 0:
                    continue
                ret = (c[2]-c[0])*(c[3]-c[1])/((b[2]-b[0])*(b[3]-b[1]))
                if ret < .5:
                    bad.append(gt['ann_id'])
                rows_.append((gt['ann_id'], [c[0]-x0, c[1]-y0, c[2]-x0, c[3]-y0], ret))
            key = (iid, tuple(wn))
            if n and (bad or not rows_):
                expected_excl[key] = ('target_retained_below_half' if bad else 'empty_unverified_negative', sorted(bad))
            else:
                expected_views[key] = (f"{'full' if n == 0 else 'tile'}_{iid}_{n}", rows_)
    got_views = {(r['parent_image_id'], tuple(r['window'])): r for r in rr}
    got_excl = {(e['parent_image_id'], tuple(e['window'])): e for e in rr_ex}
    stageB['view_set_matches_rule'] = set(got_views) == set(expected_views) and set(got_excl) == set(expected_excl)
    stageB['excluded_reason_matches'] = all(got_excl[k]['reason'] == v[0] and sorted(got_excl[k]['truncated_annotation_ids']) == v[1] for k, v in expected_excl.items() if k in got_excl)
    b_cov = defaultdict(lambda: dict(B_tiles_intact=0, B_tiles_partial=0, B_tile_rejections_caused=0, FT2_tiles_intact=0, FT2_tiles_partial=0, FT2_tile_rejections_caused=0))
    for k, (reason, bad) in expected_excl.items():
        for a in bad:
            b_cov[a]['B_tile_rejections_caused'] += 1
    dummy_cache = {}
    for key, (stem, exp_rows) in expected_views.items():
        r = got_views.get(key)
        if r is None:
            stageB['problems'].append(('missing_view', key))
            continue
        if r['id'] != stem:
            stageB['problems'].append(('stem', r['id'], stem))
        got = {a['annotation_id']: a for a in r['annotations']}
        if set(got) != {a for a, _, _ in exp_rows}:
            stageB['problems'].append(('ann_set', r['id']))
        x0, y0, x1, y1 = r['window']
        vw, vh = x1-x0, y1-y0
        lines = (RR/'labels/train'/f"{r['id']}.txt").read_text().splitlines()
        cl = cache_by.get(f"{r['id']}.png")
        if cl is None or tuple(cl['shape']) != (vh, vw) or len(cl['bboxes']) != len(lines):
            stageB['problems'].append(('cache', r['id']))
        order = [a['annotation_id'] for a in r['annotations']]
        ul_lb = lb_ultralytics(cl['bboxes'], vw, vh) if cl is not None and len(cl['bboxes']) else np.zeros((0, 4))
        for i, (aid, tb, ret) in enumerate(sorted(exp_rows, key=lambda t: order.index(t[0]) if t[0] in order else 1e9)):
            if aid not in got:
                continue
            a = got[aid]
            lab = by_aid[aid]['source_label']
            idx = order.index(aid)
            d_tile = max(dev(a['tile_box'], tb), dev(a['original_box'], geom[aid]['clip']), abs(a['retained_fraction']-ret))
            chk('L5_B0_stageB_manifest_tile_box', 'train', lab, d_tile, TOL['f64'], aid)
            v = list(map(float, lines[idx].split()))
            if int(v[0]) != by_aid[aid]['mapped_class_id'] or a['class_id'] != by_aid[aid]['mapped_class_id']:
                stageB['problems'].append(('class', aid, r['id']))
            chk('L5_B0_stageB_label_txt', 'train', lab, dev(from_yolo(v[1:], vw, vh), tb), TOL['yoloB'], aid)
            if cl is not None:
                chk('L5_B0_stageB_ultralytics_cache', 'train', lab, dev(from_yolo(cl['bboxes'][idx].astype(float), vw, vh), tb), TOL['f32'], aid)
                if int(cl['cls'][idx][0]) != by_aid[aid]['mapped_class_id']:
                    stageB['problems'].append(('cache_class', aid, r['id']))
                chk('L7_letterbox_B0_stageB_ultralytics_vs_independent', 'train', lab, dev(ul_lb[idx], lb_independent(tb, vw, vh)), TOL['lb32'], aid)
            if r['kind'] == 'tile':
                b_cov[aid]['B_tiles_intact' if ret >= 1-1e-9 else 'B_tiles_partial'] += 1
                lbb = lb_independent(tb, vw, vh)
                b_cov[aid].setdefault('B_tile_example', (r['id'], [round(t, 2) for t in lbb]))
    # ---------------- FT2 pool
    pool = read_jsonl(POOL)
    ft2 = dict(views=len(pool), problems=[], origins=dict(Counter(r.get('origin') for r in pool)), min_retained=1.)
    parents = defaultdict(list)
    for r in pool:
        parents[r['parent_image_id']].append(r)
    for pid, views in parents.items():
        W, H = views[0]['width'], views[0]['height']
        dummy = np.zeros((H, W, 3), np.uint8)
        for r in views:
            x0, y0, x1, y1 = r['window']
            exp = {}
            trunc = False
            for gt in tr_gts[pid]:
                b = np.asarray(geom[gt['ann_id']]['clip'])
                c = [max(b[0], x0), max(b[1], y0), min(b[2], x1), min(b[3], y1)]
                if c[2]-c[0] <= 0 or c[3]-c[1] <= 0:
                    continue
                ret = (c[2]-c[0])*(c[3]-c[1])/((b[2]-b[0])*(b[3]-b[1]))
                trunc |= ret < .5
                exp[gt['ann_id']] = ([c[0]-x0, c[1]-y0, c[2]-x0, c[3]-y0], ret)
            got = {a['annotation_id']: a for a in r['annotations']}
            if set(got) != set(exp):
                ft2['problems'].append(('ann_set', r['id']))
            if trunc:
                ft2['problems'].append(('truncated_tile_present', r['id']))
            if r['source_sha256'] != man[pid]['sha256']:
                ft2['problems'].append(('source_sha', r['id']))
            nbb, nids, scale, pad = nb1_view(dummy, r)
            for k, aid in enumerate(nids.tolist()):
                a = got[aid]
                lab = by_aid[aid]['source_label']
                tb, ret = exp[aid]
                ft2['min_retained'] = min(ft2['min_retained'], a['retained_fraction'])
                chk('L6_FT2_pool_tile_box', 'train', lab, max(dev(a['tile_box'], tb), dev(a['original_box'], geom[aid]['clip']), abs(a['retained_fraction']-ret)), TOL['f64'], aid)
                if a['class_id'] != by_aid[aid]['mapped_class_id']:
                    ft2['problems'].append(('class', aid, r['id']))
                chk('L7_letterbox_FT2_nb1_vs_independent', 'train', lab, dev(nbb[k], lb_independent(tb, x1-x0, y1-y0)), TOL['lb64'], aid)
                if r['kind'] == 'tile':
                    b_cov[aid]['FT2_tiles_intact' if ret >= 1-1e-9 else 'FT2_tiles_partial'] += 1
    # FT2 rejected tiles: annotations whose every overlapping P0 grid tile was rejected
    for r in rows:
        r.update(b_cov.get(r['annotation_id'], {}))
    # ---------------- val evaluator reference + prior-round FN labels
    val_gt = {g['ann_id']: (iid, g) for iid, gs in gt_by_image(coco['val']).items() for g in gs}
    eval_problems = []
    for r in rows:
        if r['split'] == 'val' and r['target']:
            iid, g = val_gt.get(r['annotation_id'], (None, None))
            if g is None or iid != r['source_id'] or g['cls'] != r['mapped_class_id']:
                eval_problems.append(r['annotation_id'])
            else:
                chk('L3e_val_evaluator_reference', 'val', r['source_label'], dev(g['box'], geom[r['annotation_id']]['clip']), TOL['f64'], r['annotation_id'])
    fn = list(csv.DictReader((PRIOR/'FN_by_annotation.csv').open(encoding='utf-8')))
    fn_problems = []
    for f in fn:
        r = by_aid.get(int(f['annotation_id']))
        if r is None or r['source_label'] != f['label'] or int(f['image_id']) != r['source_id'] or abs(float(f['gt_w'])-r['w']) > .051 or abs(float(f['gt_h'])-r['h']) > .051:
            fn_problems.append(f['annotation_id'])
    out_checks = [dict(stage=k[0], split=k[1], source_label=k[2], **v) for k, v in sorted(checks.items())]
    write_json(RF/'lineage_checks.json', dict(
        at=now(), tolerances_px=TOL, class_name_order=names_ok, images_checked=len(img_checks),
        image_problems=[m for m in mism if m[0] in ('image', 'ultralytics')], annotation_problems=[m for m in mism if m[0] not in ('image', 'ultralytics')],
        images_exif_non_identity=[i['source_id'] for i in img_checks if i['exif_orientation'] != 1],
        labelme_imagePath_values=dict(Counter(str(i['imagePath']) for i in img_checks)),
        stage_B=dict(stageB, problems=stageB['problems'][:50], n_problems=len(stageB['problems'])),
        FT2_pool=dict(ft2, problems=ft2['problems'][:50], n_problems=len(ft2['problems'])),
        val_evaluator_reference_problems=eval_problems, prior_FN_rows_checked=len(fn), prior_FN_label_or_size_problems=fn_problems,
        checks=out_checks, image_checks=img_checks))
    with open(RF/'_lineage.pkl', 'wb') as f:
        pickle.dump(dict(rows=rows, geom=geom), f)
    cols = ['annotation_id', 'source_id', 'shape_index', 'split', 'group_id', 'image_w', 'image_h', 'source_label', 'mapped_class_id', 'target', 'drop_reason',
            'n_vertices', 'distinct_vertices', 'polygon_valid', 'self_intersect', 'polygon_area', 'fill', 'solidity', 'mar_elongation',
            'poly_bbox_raw', 'canonical_expected', 'clipped', 'manifest_status', 'author_box_is_rect', 'dev_author_box_vs_polygon',
            'manifest_label_eq', 'manifest_points_eq', 'dev_manifest_raw', 'dev_manifest_bbox', 'coco', 'dev_coco', 'yolo_class_eq', 'dev_yolo',
            'ultralytics_class_eq', 'dev_ultralytics_A', 'full1280_box', 'dev_letterbox_A', 'w', 'h', 'area', 'side_geo', 'side_1280_full', 'side_1280_tile',
            'size_bin_full1280', 'aspect', 'degenerate', 'n_tile1920_windows_containing', 'B_tiles_intact', 'B_tiles_partial', 'B_tile_rejections_caused',
            'B_tile_example', 'FT2_tiles_intact', 'FT2_tiles_partial']
    with (RF/'annotation_lineage.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
    over = [c for c in out_checks if c['over_tol']]
    print('images', len(img_checks), 'shapes', len(rows), 'names', names_ok, 'mism', len(mism), 'stageB problems', len(stageB['problems']),
          'B view rule', stageB['view_set_matches_rule'], stageB.get('excluded_reason_matches'), 'FT2 problems', len(ft2['problems']), 'min_ret', ft2['min_retained'],
          'eval problems', len(eval_problems), 'fn problems', len(fn_problems), flush=True)
    for c in out_checks:
        if c['over_tol'] or c['stage'].startswith('L7') or c['stage'].startswith('L1b'):
            print(c['stage'], c['split'], c['source_label'], c['n'], f"{c['max_dev']:.3g}", c['over_tol'], c['ids'][:5])


if __name__ == '__main__':
    main()
