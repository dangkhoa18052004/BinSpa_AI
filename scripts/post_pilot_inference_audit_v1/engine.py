"""Pass-level inference with the exact pilot wrapper and per-stage merge trace.

The per-pass body is a verbatim copy of scripts.skin_multicondition_v2.inference.Predictor.raw_predict (same predict
kwargs, canonical_record, to_parent remap/clip); the backend is the pilot CorrectedPredictor (AuditedPredictor set up on
the real model, FP16 fused one-to-one head, internal cap 2000). The decode guard wraps the actual forwarded backend for
the whole image. Merge is the pilot class-aware NMS 0.70 on all passes in source coordinates -> cap 2000 -> global top500.
"""
import numpy as np
import torch
from torchvision.ops import batched_nms
from scripts.full_train_lr_pilot_v1.infer import CorrectedPredictor
from scripts.optimization_stability_diagnostic.precision_v1.inference import decode_guard
from scripts.skin_multicondition_v1.adapters.records import canonical_record
from scripts.skin_multicondition_v1.recall_recovery import to_parent, merge_predictions, read_bgr
from scripts.skin_multicondition_v2.inference import AuditedPredictor
from .common import LABELS, DATA
from .grid import p1_windows

PROFILE = {'head': 'one2one', 'imgsz': 1280, 'tile': 1920, 'cap': 2000}
INTERNAL_CAP = 2000
OUTPUT_CAP = 500
NMS_IOU = .7


class PassPredictor(CorrectedPredictor):
    def __init__(self, weights):
        super().__init__(weights, PROFILE)

    def run_passes(self, img, windows, image_id=0, first_tile_id=0, view=None):
        h, w = img.shape[:2]
        p = self.profile
        out = []
        for j, (x0, y0, x1, y1) in enumerate(windows):
            tid = first_tile_id+j
            r = self.model.predict(img[y0:y1, x0:x1], predictor=AuditedPredictor, imgsz=p['imgsz'], conf=.001, max_det=p['cap'],
                                   nms=p['head'] == 'one2many', iou=.7, agnostic_nms=False, rect=True, half=True, device='0', batch=1, verbose=False)[0]
            audit = dict(self.model.predictor.last_audit)
            assert audit['end2end'] == (p['head'] == 'one2one'), 'Wrong detection head selected'
            rec = canonical_record(image_id, [x1-x0, y1-y0], r.boxes.xyxy.cpu().tolist(), r.boxes.conf.cpu().tolist(), r.boxes.cls.cpu().tolist())
            preds = [dict(q, bbox_xyxy=to_parent(q['bbox_xyxy'], (x0, y0), (w, h)), tile_id=tid) for q in rec['predictions']]
            out.append(dict(tile_id=tid, view=view(j) if callable(view) else view, window=[x0, y0, x1, y1], count=len(preds),
                            rejected=len(rec['rejected_predictions']), input_shape=list(r.orig_shape), predictions=preds, **audit))
        return out

    def predict_image(self, img, image_id, include_detail=True):
        """Returns all passes (P0 then detail). Decode guard spans the real backend for every forwarded pass."""
        h, w = img.shape[:2]
        base, extra, dropped = p1_windows(w, h)
        events = []
        actual = self.model.predictor.model.model
        with decode_guard(actual, events):
            passes = self.run_passes(img, base, image_id, 0, lambda j: 'full' if j == 0 else 'tile1920')
            if include_detail:
                passes += self.run_passes(img, extra, image_id, len(base), 'detail768')
        assert self.model.predictor.model.model is actual and len(events) >= len(passes)
        return passes, events, dict(P0_windows=len(base), detail_windows=len(extra), dropped_duplicates=[list(d) for d in dropped])


def flatten(passes):
    preds = [q for ps in passes for q in ps['predictions']]
    return preds


def merge_trace(preds):
    """Same NMS as recall_recovery.merge_predictions, keeping the full kept order for stage tracing."""
    if not preds:
        return [], [], []
    kept = batched_nms(torch.tensor([p['bbox_xyxy'] for p in preds], dtype=torch.float32),
                       torch.tensor([p['detector_score'] for p in preds], dtype=torch.float32),
                       torch.tensor([p['class_id'] for p in preds]), NMS_IOU).tolist()
    cap2000 = kept[:INTERNAL_CAP]
    top = sorted(cap2000, key=lambda i: -preds[i]['detector_score'])[:OUTPUT_CAP]  # stable, as Predictor.raw_predict
    return kept, cap2000, top


def record(image_id, w, h, preds, top):
    return dict(image_id=image_id, image_size=[w, h], predictions=[preds[i] for i in top])


def merged_record(image_id, w, h, preds):
    """Bit-identical path of the pilot helper; used to verify merge_trace."""
    merged, _ = merge_predictions(preds, INTERNAL_CAP)
    return dict(image_id=image_id, image_size=[w, h], predictions=sorted(merged, key=lambda q: -q['detector_score'])[:OUTPUT_CAP])


def pack(passes):
    """Compressed per-pass raw arrays (source coordinates after remap/clip) for lineage and stage tracing."""
    preds = flatten(passes)
    return dict(boxes=np.array([p['bbox_xyxy'] for p in preds], dtype=np.float64).reshape(-1, 4),
                scores=np.array([p['detector_score'] for p in preds], dtype=np.float64),
                classes=np.array([p['class_id'] for p in preds], dtype=np.uint8),
                tiles=np.array([p['tile_id'] for p in preds], dtype=np.int16),
                windows=np.array([ps['window'] for ps in passes], dtype=np.int32).reshape(-1, 4))


def unpack(z):
    return [dict(bbox_xyxy=b.tolist(), class_id=int(c), label=LABELS[int(c)], detector_score=float(s), tile_id=int(t))
            for b, s, c, t in zip(z['boxes'], z['scores'], z['classes'], z['tiles'])]


def load_image(im):
    return read_bgr(DATA/im['file_name'])
