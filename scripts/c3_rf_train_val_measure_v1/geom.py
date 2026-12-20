"""Prediction-free geometry: passes, visible fractions, reference pass, density, pool membership (plan R1 section 4)."""
import numpy as np
from .common import *
from scripts.post_pilot_inference_audit_v1.grid import p0_windows
from scripts.skin_multicondition_v1.error_analysis import size_bin

LOCAL_RADIUS = 32  # input px at reference pass scale


def gt_rows(coco):
    ims = {i['id']: i for i in coco['images']}; out = {}
    for a in coco['annotations']:
        x, y, w, h = a['bbox']; box = [x, y, x+w, y+h]
        out.setdefault(a['image_id'], []).append(dict(id=a['id'], image_id=a['image_id'], cls=a['category_id']-1, box=box, size=size_bin(box, ims[a['image_id']])))
    return out


def pool_windows():
    out = {}
    for line in POOL.open(encoding='utf8'):
        r = json.loads(line)
        if r['kind'] == 'tile':
            out.setdefault(r['parent_image_id'], set()).add(tuple(r['window']))
    return out


def image_geometry(im, gts, pool):
    """Per image: windows, per-pass target lists, per-GT reference pass and densities. No predictions used."""
    wins = [tuple(w) for w in p0_windows(im['width'], im['height'])]
    G = gts.get(im['id'], [])
    B = np.array([g['box'] for g in G], float).reshape(-1, 4)
    area = np.maximum((B[:, 2]-B[:, 0])*(B[:, 3]-B[:, 1]), 1e-12)
    vis = np.zeros((len(wins), len(G)))
    for p, w in enumerate(wins):
        ix = np.clip(np.minimum(B[:, 2], w[2])-np.maximum(B[:, 0], w[0]), 0, None)
        iy = np.clip(np.minimum(B[:, 3], w[3])-np.maximum(B[:, 1], w[1]), 0, None)
        vis[p] = ix*iy/area
    scale = np.array([1280/max(w[2]-w[0], w[3]-w[1]) for w in wins])
    in_pool = [True]+[w in pool.get(im['id'], set()) for w in wins[1:]]
    target = vis >= .5; full = vis >= 1-1e-9; deep = (vis > 0) & (vis < .5)
    # AMENDMENT_01: geometric pool-eligibility (NB1 pool rule: tile dropped if any GT has visible fraction in (0,.5)); defined for train AND val
    eligible = [True]+[not deep[p].any() for p in range(1, len(wins))]
    ntarget = target.sum(1)
    ref = []
    for j in range(len(G)):
        cand = [p for p in range(len(wins)) if full[p, j]]
        ref.append(max(cand, key=lambda p: (scale[p], -p)))
    ctr = np.stack([(B[:, 0]+B[:, 2])/2, (B[:, 1]+B[:, 3])/2], 1) if len(G) else np.zeros((0, 2))
    D = np.sqrt(((ctr[:, None]-ctr[None])**2).sum(-1)) if len(G) else np.zeros((0, 0))
    rows = []
    for j, g in enumerate(G):
        p = ref[j]; s = scale[p]
        local = int(((D[j]*s <= LOCAL_RADIUS).sum())-1)
        side = float(np.sqrt(area[j])*s)
        rows.append(dict(annotation_id=g['id'], image_id=im['id'], class_id=g['cls'], size=g['size'], ref_pass=p, ref_scale=float(s), ref_in_pool_manifest=bool(in_pool[p]),
                         ref_in_pool=bool(eligible[p]),
                         ref_side_input=side, pass_density=int(ntarget[p]), local_density=local, target_passes=int(target[:, j].sum()),
                         deep_cut_passes=int(deep[:, j].sum())))
    passes = [dict(image_id=im['id'], pass_id=p, window=list(w), scale=float(scale[p]), in_pool=bool(eligible[p]), in_pool_manifest=bool(in_pool[p]), targets=int(ntarget[p]),
                   full_GT=int(full[p].sum()), deep_cut=int(deep[p].sum()), over_300=int(max(0, ntarget[p]-300))) for p, w in enumerate(wins)]
    return dict(windows=wins, scale=scale, in_pool=eligible, in_pool_manifest=in_pool, target=target, vis=vis, ref=ref, rows=rows, passes=passes, G=G, B=B)
