"""Stage reconstruction for C3 S1T1 from raw caches, reusing the historical helpers.

Stages per image and seed (indices refer to the routed list `pp`, exactly as continuation_evaluate):
  observed raw  = NB2 decoded (native top500 query/class per pass, floor .001) + B0 P0 raw
  routed        = NB2 classes != 4  +  B0 class 4                     (pp)
  NMS           = class-aware NMS .70 over pp, full kept order        (keep)
  S1            = source_budget(pp, keep, 1) (63 B0 / 437 main, redistribution)
  operating     = S1 predictions with score >= held threshold of the image fold, per class
Routing-removed sources: NB2 class 4 and B0 classes != 4 (kept separately, never routed back).
Query level (diagnostic only): all 300 queries x 8 class sigmoid per NB2 pass, decoded from saved logits.
"""
from .common import *
import numpy as np
from scripts.c3_s1t1_seed_stability_v1.continuation_evaluate import new_raw  # verbatim continuation loader
from scripts.c3_inference_policy_v1.backend import load_raw, merge_trace, record, Cache, subset, coco_metrics, validate_predictions
from scripts.c3_inference_policy_v1.selector import source_budget
from scripts.skin_multicondition_v1.evaluation.evaluator import iou
from scripts.skin_multicondition_v1.error_analysis import size_bin
from scripts.post_pilot_inference_audit_v1.grid import p0_windows
assert not torch.cuda.is_available()  # continuation_evaluate import rewrites the env var to ''; CUDA was already initialized hidden


def load_coco():
    coco = read_json(DATA/'coco/val.json')
    ims = sorted(coco['images'], key=lambda im: im['id'])
    return coco, ims


def folds():
    ff = read_json(FOLDS)['folds']
    group = {i: f['group'] for f in ff for i in f['held_ids']}
    fold = {i: f['name'] for f in ff for i in f['held_ids']}
    return ff, group, fold


def held_thresholds(s):
    t = read_json(CONT/'thresholds_by_seed.json')['held_thresholds'][str(s)]
    return {int(i): v for i, v in t.items()}


def build_seed(s, coco, ims):
    """Returns per-image traces with routed list, NMS, S1 and the routed-out raw boxes."""
    traces = {}; records = []
    for im in ims:
        iid = im['id']
        main = new_raw(s, im)
        bo = load_raw('B0', iid, im)
        pp = [p for p in main if p['class_id'] != 4]+[p for p in bo if p['class_id'] == 4]
        removed = [p for p in main if p['class_id'] == 4]+[p for p in bo if p['class_id'] != 4]
        keep, cap, top = merge_trace(pp)
        chosen, meta = source_budget(pp, keep, 1)
        rec = record(iid, im['width'], im['height'], pp, chosen)
        records.append(rec)
        traces[iid] = dict(pp=pp, removed=removed, NMS=keep, S1=chosen, meta=meta)
    return traces, records


def gt_table(coco, ims):
    imd = {im['id']: im for im in ims}; out = {}
    for a in coco['annotations']:
        x, y, w, h = a['bbox']; box = [x, y, x+w, y+h]
        out.setdefault(a['image_id'], []).append(dict(id=a['id'], image_id=a['image_id'], cls=a['category_id']-1, box=box,
                                                      size=size_bin(box, imd[a['image_id']]),
                                                      side1280=float(np.sqrt(w*h)*1280/max(imd[a['image_id']]['width'], imd[a['image_id']]['height']))))
    return out


def boxes(pp, idx=None):
    idx = range(len(pp)) if idx is None else idx
    return np.array([pp[i]['bbox_xyxy'] for i in idx], float).reshape(-1, 4)


def query_level(s, im):
    """Decode all 300 queries of every NB2 pass from saved logits (diagnostic; beyond native top500/floor).

    Box conversion mirrors infer_01.Predictor.passes: cxcywh*[W,H] padded input -> /scale -> clip crop -> parent offset+clip.
    Verified against the saved native top500 boxes in qa (verify_query_decoding)."""
    out = []
    with np.load(RAW[s]/f'{im["id"]}.npz', allow_pickle=False) as z:
        wins = z['windows'].tolist()
        for tid, win in enumerate(wins):
            lg = z[f'logits_{tid}'][:, :8].astype(np.float64); nb = z[f'normalized_boxes_{tid}'].astype(np.float64)
            H, W, ih, iw = z[f'input_shape_{tid}'].tolist()
            cw, ch = win[2]-win[0], win[3]-win[1]
            sx, sy = iw/cw, ih/ch
            cx, cy, bw, bh = nb.T
            b = np.stack([(cx-bw/2)*W, (cy-bh/2)*H, (cx+bw/2)*W, (cy+bh/2)*H], 1)
            b[:, [0, 2]] /= sx; b[:, [1, 3]] /= sy
            b[:, [0, 2]] = b[:, [0, 2]].clip(0, cw); b[:, [1, 3]] = b[:, [1, 3]].clip(0, ch)
            b += [win[0], win[1], win[0], win[1]]
            b = np.clip(b, 0, [im['width'], im['height'], im['width'], im['height']])
            prob = 1/(1+np.exp(-lg))
            out.append(dict(tile=tid, window=win, boxes=b, prob=prob, native_query=z[f'native_query_{tid}'],
                            native_class=z[f'native_class_{tid}'], native_score=z[f'native_score_{tid}']))
    return out


def verify_query_decoding(s, im, pp_main):
    """Max abs deviation between decoded query boxes/probs and the saved native decoded proposals."""
    q = query_level(s, im); dev_b = 0.; dev_s = 0.; n = 0
    by_tile = {}
    for p in pp_main:
        by_tile.setdefault(p['tile_id'], []).append(p)
    for t in q:
        qq = t['native_query']; cc = t['native_class']; ss = t['native_score']
        dev_s = max(dev_s, float(np.abs(t['prob'][qq, cc]-ss).max()))
        cand = t['boxes'][qq]
        keep = (cand[:, 2] > cand[:, 0]) & (cand[:, 3] > cand[:, 1]) & (ss >= .001)
        saved = by_tile.get(t['tile'], [])
        mine = cand[keep]
        assert len(saved) == len(mine), (s, im['id'], t['tile'], len(saved), len(mine))
        if len(saved):
            dev_b = max(dev_b, float(np.abs(np.array([p['bbox_xyxy'] for p in saved])-mine).max()))
            assert [p['class_id'] for p in saved] == cc[keep].tolist()
        n += len(saved)
    return dict(max_box_abs=dev_b, max_score_abs=dev_s, proposals=n)
