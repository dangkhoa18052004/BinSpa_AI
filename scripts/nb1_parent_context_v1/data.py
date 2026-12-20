"""NB1 inputs: bounded RAM cache of resized (pre-augmentation) views, explicit per-input augmentation with annotation lineage.

Pipeline per input: source crop -> long side 1280 (ceil, INTER_LINEAR) -> square letterbox 1280 (pad 114, centered)
-> [full only] affine translate .05 / scale .2 with identity fallback -> HSV (Ultralytics RandomHSV) -> fliplr .5 -> RGB CHW uint8.
Boxes are carried as xyxy pixel arrays aligned with annotation ids; class is looked up from the id after all transforms.
"""
import math
import random
from collections import OrderedDict
import cv2
import numpy as np
import torch
from scripts.skin_multicondition_v1.recall_recovery import read_bgr
from .common import *

S = 1280
HSV = (.015, .3, .2)
TRANSLATE, SCALE = .05, .2


def resize_view(img, window):
    x0, y0, x1, y1 = window
    crop = img[y0:y1, x0:x1]
    h, w = crop.shape[:2]
    r = S/max(h, w)
    nw, nh = min(math.ceil(w*r), S), min(math.ceil(h*r), S)
    out = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_LINEAR) if r != 1 else crop.copy()
    return out, (nw/w, nh/h)


def letterbox(img):
    h, w = img.shape[:2]
    dw, dh = (S-w)/2, (S-h)/2
    top, bottom = int(round(dh-.1)), int(round(dh+.1))
    left, right = int(round(dw-.1)), int(round(dw+.1))
    return cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)), (left, top)


class ViewCache:
    """Pre-augmentation letterboxed views (uint8 BGR 1280x1280) + boxes in letterbox pixels. Bounded: one entry per pool view."""
    def __init__(self, pool, limit_GiB=8.):
        self.rows = {r['id']: r for r in pool}
        self.data = OrderedDict()
        self.limit = limit_GiB*2**30
        self.bytes = 0
        self._src = (None, None)

    def boxes(self, row, scale, pad):
        x0, y0 = row['window'][:2]
        b = np.array([a['tile_box'] for a in row['annotations']], dtype=np.float64).reshape(-1, 4)
        b = b*np.array([scale[0], scale[1], scale[0], scale[1]])+np.array([pad[0], pad[1], pad[0], pad[1]])
        ids = np.array([a['annotation_id'] for a in row['annotations']], dtype=np.int64)
        return b, ids

    def get(self, vid):
        if vid in self.data:
            self.data.move_to_end(vid)
            return self.data[vid]
        row = self.rows[vid]
        if self._src[0] != row['source']:
            self._src = (row['source'], read_bgr(row['source']))
        img, scale = resize_view(self._src[1], row['window'])
        lb, pad = letterbox(img)
        b, ids = self.boxes(row, scale, pad)
        item = dict(img=lb, boxes=b, ids=ids, scale=scale, pad=pad, content=(pad[0], pad[1], pad[0]+img.shape[1], pad[1]+img.shape[0]))
        self.data[vid] = item
        self.bytes += lb.nbytes
        while self.bytes > self.limit:
            _, old = self.data.popitem(last=False)
            self.bytes -= old['img'].nbytes
        return item

    def warm(self, order_ids):
        """Decode each parent once (pool sorted by parent) to fill the cache before training."""
        for vid in sorted(set(order_ids), key=lambda v: (self.rows[v]['parent_image_id'], v)):
            self.get(vid)
        self._src = (None, None)


def affine_matrix(s, tx, ty):
    C = np.eye(3)
    C[0, 2] = C[1, 2] = -S/2
    R = np.eye(3)
    R[0, 0] = R[1, 1] = s
    T = np.eye(3)
    T[0, 2] = (.5+tx)*S
    T[1, 2] = (.5+ty)*S
    return T @ R @ C


def apply_boxes(b, M):
    n = len(b)
    if not n:
        return b.copy()
    xy = np.ones((n*4, 3))
    xy[:, :2] = b[:, [0, 1, 2, 3, 0, 3, 2, 1]].reshape(n*4, 2)
    xy = (xy @ M.T)[:, :2].reshape(n, 8)
    out = np.stack([xy[:, [0, 2, 4, 6]].min(1), xy[:, [1, 3, 5, 7]].min(1), xy[:, [0, 2, 4, 6]].max(1), xy[:, [1, 3, 5, 7]].max(1)], 1)
    return out.clip(0, S)


def hsv(img, rs):
    """Exact copy of the local Ultralytics 8.4 RandomHSV(.015,.3,.2) LUT logic, with an explicit RandomState (thread-safe)."""
    dtype = img.dtype
    r = rs.uniform(-1, 1, 3)*list(HSV)
    x = np.arange(0, 256, dtype=r.dtype)
    lut_hue = ((x+r[0]*180) % 180).astype(dtype)
    lut_sat = np.clip(x*(r[1]+1), 0, 255).astype(dtype)
    lut_val = np.clip(x*(r[2]+1), 0, 255).astype(dtype)
    lut_sat[0] = 0
    hue, sat, val = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
    im_hsv = cv2.merge((cv2.LUT(hue, lut_hue), cv2.LUT(sat, lut_sat), cv2.LUT(val, lut_val)))
    cv2.cvtColor(im_hsv, cv2.COLOR_HSV2BGR, dst=img)
    return img


def augment(item, kind, seed):
    """Deterministic per-input augmentation with local RNGs (random.Random(seed), RandomState(seed)); no global RNG touched.
    Returns dict(img CHW RGB uint8 tensor, boxes xyxy px, ids, flags)."""
    pr = random.Random(seed)
    rs = np.random.RandomState(seed % 2**32)
    img = item['img'].copy()
    b = item['boxes'].copy()
    flags = dict(affine='none', s=1., tx=0., ty=0., flip=False)
    if kind == 'full':
        s = pr.uniform(1-SCALE, 1+SCALE)
        tx = pr.uniform(-TRANSLATE, TRANSLATE)
        ty = pr.uniform(-TRANSLATE, TRANSLATE)
        M = affine_matrix(s, tx, ty)
        nb = apply_boxes(b, M)
        area0 = (b[:, 2]-b[:, 0])*(b[:, 3]-b[:, 1])*s*s
        area1 = np.clip(nb[:, 2]-nb[:, 0], 0, None)*np.clip(nb[:, 3]-nb[:, 1], 0, None)
        ratio = area1/np.maximum(area0, 1e-16)
        flags.update(s=s, tx=tx, ty=ty)
        if len(b) and (ratio < .5).any():
            flags['affine'] = 'AFFINE_FALLBACK'
            flags['fallback_GT'] = int((ratio < .5).sum())
        else:
            img = cv2.warpAffine(img, M[:2], dsize=(S, S), borderValue=(114, 114, 114))
            b = nb
            flags['affine'] = 'applied'
    img = hsv(img, rs)
    if pr.random() < .5:
        img = np.ascontiguousarray(img[:, ::-1])
        b = b.copy()
        b[:, [0, 2]] = S-b[:, [2, 0]]
        flags['flip'] = True
    t = torch.from_numpy(np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1)))  # BGR->RGB, CHW
    return dict(img=t, boxes=b, ids=item['ids'].copy(), flags=flags)


class Inputs:
    def __init__(self, pool, order, limit_GiB=8.):
        self.pool = {r['id']: r for r in pool}
        self.cls = {a['annotation_id']: a['class_id'] for r in pool for a in r['annotations']}
        self.order = order
        self.cache = ViewCache(pool, limit_GiB)

    def item(self, o):
        it = self.cache.get(o['view_id'])
        a = augment(it, self.pool[o['view_id']]['kind'], o['augmentation_seed'])
        a['cls'] = np.array([self.cls[int(i)] for i in a['ids']], dtype=np.int64)
        return a

    def batch(self, entries, device='cuda'):
        return self.to_device(self.cpu_batch(entries), device)

    def cpu_batch(self, entries):
        return [self.item(o) for o in entries]

    def to_device(self, items, device='cuda'):
        cls, boxes, bidx, ids = [], [], [], []
        for j, it in enumerate(items):
            b = it['boxes']
            xywh = np.stack([(b[:, 0]+b[:, 2])/2, (b[:, 1]+b[:, 3])/2, b[:, 2]-b[:, 0], b[:, 3]-b[:, 1]], 1)/S if len(b) else np.zeros((0, 4))
            cls.append(torch.tensor(it['cls'], dtype=torch.float32).reshape(-1, 1))
            boxes.append(torch.tensor(xywh, dtype=torch.float32).reshape(-1, 4))
            bidx.append(torch.full((len(b),), j, dtype=torch.float32))
            ids.append(torch.tensor(it['ids'], dtype=torch.int64))
        out = dict(img=torch.stack([i['img'] for i in items]).to(device, non_blocking=True).float()/255, cls=torch.cat(cls).to(device), bboxes=torch.cat(boxes).to(device),
                   batch_idx=torch.cat(bidx).to(device), ann_id=torch.cat(ids))
        return out, [i['flags'] for i in items]
