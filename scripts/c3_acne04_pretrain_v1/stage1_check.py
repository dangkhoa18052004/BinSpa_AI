"""Sanity only (not used for selection): how well stage 1 and C3's COCO start localize ACNE04 val lesions, one class."""
import numpy as np
import torch
from .common import *
from scripts.c3_rf_lr_ab_v1.infer import Predictor as P
from scripts.nb2_rfdetr_context_v1.infer_01 import Predictor as H
from scripts.c3_s1t1_seed_stability_v1.adapter import Adapter
from scripts.c3_s1t1_seed_stability_v1.engine import seed
from scripts.c3_inference_policy_v1.backend import merge_trace
from scripts.skin_multicondition_v1.evaluation.evaluator import iou
from scripts.skin_multicondition_v1.recall_recovery import read_bgr


class S1(H):
    def __init__(self, ck, digest_):
        seed(SEED); self.adapter = Adapter(read_json(CF/'stage1/effective_config.json')['recipe'], SEED); self.model = self.adapter.build(False).cuda().eval(); seed(SEED)
        assert sha(ck) == digest_; self.model.load_state_dict(torch.load(ck, map_location='cpu', weights_only=False)['model'], strict=True)


def main():
    protocol_check(); s = read_json(RF/'stage1/training_summary.json'); assert s['status'] == 'COMPLETE'
    with session('stage1_check', 'GPU') as check:
        p = S1(ROOT/s['checkpoint'], s['checkpoint_sha256']); ev = []; n = 0
        ims = [r for r in read_json(ROOT/'datasets/phase1_acne_detection/manifest.json')['images'] if r['split'] == 'val']
        for r in ims:
            check(); img = read_bgr(ROOT/'raw/ACNE04_images'/r['file_name']); h, w = img.shape[:2]
            l = np.loadtxt(ROOT/'datasets/phase1_acne_detection/labels/val'/f"{Path(r['file_name']).stem}.txt", ndmin=2)
            g = [[(x-a/2)*w, (y-b/2)*h, (x+a/2)*w, (y+b/2)*h] for _, x, y, a, b in l]; n += len(g)
            pr = [dict(q, raw_index=i) for i, q in enumerate(q for ps in p.passes(img, r['image_id']) for q in ps['predictions'] if q['class_id'] == 0)]
            keep = merge_trace(pr)[2]; pr = sorted([pr[i] for i in keep], key=lambda q: -q['detector_score']); ov = iou([q['bbox_xyxy'] for q in pr], g); used = set()
            for j, q in enumerate(pr):
                c = [v for v in range(len(g)) if v not in used and ov[j, v] >= .5]; hit = max(c, key=lambda v: ov[j, v]) if c else None
                if hit is not None: used.add(hit)
                ev.append((q['detector_score'], hit is not None))
        ev.sort(reverse=True); tp = np.cumsum([b for _, b in ev]); pre = tp/np.arange(1, len(ev)+1); rec = tp/n; env = np.maximum.accumulate(pre[::-1])[::-1]
        ap = float(np.mean([env[np.searchsorted(rec, t)] if t <= rec[-1] else 0 for t in np.linspace(0, 1, 101)])); f1 = 2*pre*rec/np.maximum(pre+rec, 1e-9); k = int(f1.argmax())
        res = dict(at=now(), images=len(ims), lesions=n, AP50=ap, max_F1=dict(precision=float(pre[k]), recall=float(rec[k])), role='sanity only; never used for selection')
        write_json(RF/'STAGE1_ACNE04_VAL.json', res); print(res, flush=True)


if __name__ == '__main__':
    main()
