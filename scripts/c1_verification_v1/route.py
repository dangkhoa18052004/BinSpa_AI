"""Locked C1 pipeline (identical semantics to scripts/b0_nb1_class_routing_v1/route.py; re-implemented here so this round never
imports the old round's globals; equality with the old outputs is verified on val in C1-04).

per image: P0 pass-level raw of each checkpoint -> keep B0 proposals of B0 classes, NB1 proposals of NB1 classes (B0 first)
-> class-aware NMS .70 -> intermediate cap 2000 -> stable global top500 by score (before thresholds).
B0 alone: same merge on all B0 proposals.
"""
from scripts.post_pilot_inference_audit_v1.engine import merge_trace
from .common import ROUTE


def tag(preds, source):
    return [dict(p, source=source) for p in preds]


def routed(b0_raw, nb1_raw):
    sel = [p for p in b0_raw if ROUTE[p['class_id']] == 'B0']+[p for p in nb1_raw if ROUTE[p['class_id']] == 'NB1']
    kept, cap, top = merge_trace(sel)
    return sel, kept, cap, top


def alone(raw):
    kept, cap, top = merge_trace(raw)
    return raw, kept, cap, top


def record(iid, size, preds, top, keep_source=True):
    return dict(image_id=iid, image_size=list(size),
                predictions=[preds[i] if keep_source else {k: v for k, v in preds[i].items() if k != 'source'} for i in top])


def strip(recs):
    return [dict(r, predictions=[{k: v for k, v in p.items() if k != 'source'} for p in r['predictions']]) for r in recs]
