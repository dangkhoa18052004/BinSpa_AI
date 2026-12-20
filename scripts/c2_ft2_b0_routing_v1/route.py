"""Locked C2 pipeline (per image), protocol configs/c2_ft2_b0_routing_v1/protocol.json:
P0 raw pass proposals of FT2 and B0 -> routing (classes 0,1,2,3,5,6 from FT2; 4,7 from B0) -> union FT2 then B0
-> class-aware NMS .70 -> cap 2000 -> global top500 (stable score sort) -> [per-class thresholds -> evaluator matching]."""
import numpy as np
from scripts.post_pilot_inference_audit_v1.engine import merge_trace, unpack
from .common import *


def tag(preds, source):
    return [dict(p, source=source) for p in preds]


def routed(ft2_raw, b0_raw):
    sel = [p for p in ft2_raw if ROUTE2[p['class_id']] == 'FT2']+[p for p in b0_raw if ROUTE2[p['class_id']] == 'B0']
    kept, cap, top = merge_trace(sel)
    return sel, kept, cap, top


def b0_raw(iid):
    z = np.load(PPU/'P1/B0'/f'{iid}.npz')
    return tag(unpack(z)[:int(z['n0_pred'])], 'B0')


def ft2_raw(iid):
    z = np.load(UF/'raw/FT2'/f'{iid}.npz')
    return tag(unpack(z), 'FT2')


def strip(preds):
    return [{k: v for k, v in p.items() if k != 'source'} for p in preds]
