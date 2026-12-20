"""Locked routing pipeline (per image):
P0 inference of each checkpoint (per-pass floor .001, head cap 2000, remap/clip to source)
-> class routing on raw pass proposals (B0 boxes only for B0 classes, NB1 boxes only for NB1 classes; concatenated B0 then NB1)
-> class-aware NMS IoU .70 on the union (classes are disjoint between sources, so no cross-model suppression)
-> intermediate cap 2000 (score order) -> global top500 (stable sort by score)  [cap before threshold]
-> per-class thresholds -> greedy class-wise IoU .5 matching (evaluator).
"""
import numpy as np
from scripts.post_pilot_inference_audit_v1.engine import merge_trace, unpack
from .common import *


def tag(preds, source):
    return [dict(p, source=source) for p in preds]


def routed(b0_raw, nb1_raw):
    sel = [p for p in b0_raw if ROUTE[p['class_id']] == 'B0']+[p for p in nb1_raw if ROUTE[p['class_id']] == 'NB1']
    kept, cap, top = merge_trace(sel)
    return sel, kept, cap, top


def b0_raw(iid):
    z = np.load(PPU/'P1/B0'/f'{iid}.npz')
    return tag(unpack(z)[:int(z['n0_pred'])], 'B0')


def nb1_raw(iid):
    z = np.load(UR/'raw/NB1'/f'{iid}.npz')
    return tag(unpack(z), 'NB1')


def record(iid, size, preds, top):
    return dict(image_id=iid, image_size=size, predictions=[preds[i] for i in top])
