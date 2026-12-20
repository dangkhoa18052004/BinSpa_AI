"""Detector scores with one evaluator for every architecture (plan section 9, detector).

Raw boxes: conf >= 0.001, at most 300 per photo, at the stored size of the det_v1 files (long side <= 1280).
Metrics: phase-1 common evaluator (scripts/phase1/evaluate_detector_common.compute_metrics: Ultralytics AP rules,
greedy matching) per source and pooled; the selection metric is the mean of the per-source mAP50-95, so no source
dominates. Also recall at the val max-F1 point and recall by GT size (small < 10 px, medium 10-17 px, large >= 17 px
sqrt(area) on the stored file: train tertiles, fixed before any result).
Usage: venv/Scripts/python.exe scripts/bench_v1/eval_detectors.py --arch rtdetr --weights <best> --list val_select --out x.json
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'phase1'))
from common_bench import BENCH_DATA, IMGSZ, MAX_DET, write_json  # noqa: E402

SIZE_EDGES = (10, 17)  # tertiles of sqrt(area) of stage C train GT boxes (sampled 1/5, 2026-11-05)
SOURCES = ('acnedet_author', 'detectdataskin2', 'xnbio', 'acne04')


def source_of(name):
    return next(s for s in SOURCES if name.startswith(s + '_'))


class Predictor:
    def __init__(self, arch, weights):
        self.arch = arch
        if arch == 'frcnn':
            import torch
            from train_frcnn import make_model
            state = torch.load(str(weights), map_location='cpu', weights_only=False)
            self.model = make_model(state['config'], weights).cuda().eval()
            self.model.roi_heads.score_thresh = 0.001
            self.torch = torch
        else:
            from ultralytics import RTDETR, YOLO
            self.model = (RTDETR if arch == 'rtdetr' else YOLO)(str(weights))

    def __call__(self, image_bgr):
        if self.arch == 'frcnn':
            import cv2
            torch = self.torch
            with torch.inference_mode(), torch.autocast('cuda'):
                x = torch.from_numpy(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)).cuda().permute(2, 0, 1).float().div_(255)
                out = self.model([x])[0]
            b, s = out['boxes'].float().cpu().numpy(), out['scores'].float().cpu().numpy()
        else:
            r = self.model.predict(image_bgr, imgsz=IMGSZ, conf=0.001, iou=0.7, max_det=MAX_DET, device=0, verbose=False)[0]
            b, s = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()
        o = np.argsort(-s, kind='stable')[:MAX_DET]
        return b[o].astype(np.float64).reshape(-1, 4), s[o].astype(np.float64)


def evaluate(arch, weights, list_name='val_select', stage='C'):
    import cv2
    from evaluate_detector_common import compute_metrics
    from train_frcnn import load
    files = [Path(x) for x in (BENCH_DATA / f'stage_{stage}_{list_name}.txt').read_text(encoding='utf-8').split()]
    pred = Predictor(arch, weights)
    records, preds = [], []
    for f in files:
        _, gt = load(f)
        b, s = pred(cv2.imread(str(f)))
        records.append(dict(file_name=f.name, gt=gt.astype(np.float64)))
        preds.append(dict(boxes=b, scores=s))
    by_src = defaultdict(list)
    for i, r in enumerate(records):
        by_src[source_of(r['file_name'])].append(i)
    out = dict(arch=arch, weights=str(weights), list=f'stage_{stage}_{list_name}', photos=len(files), per_source={})
    for src, idx in sorted(by_src.items()):
        m, _ = compute_metrics([records[i] for i in idx], [preds[i] for i in idx])
        out['per_source'][src] = dict(photos=len(idx), gt=m['gt_boxes'], mAP50=m['mAP50'], mAP50_95=m['mAP50_95'],
                                      operating_point=m['operating_point'])
    pooled, _ = compute_metrics(records, preds)
    out['pooled'] = dict(mAP50=pooled['mAP50'], mAP50_95=pooled['mAP50_95'], operating_point=pooled['operating_point'])
    out['mean_source_mAP50_95'] = float(np.mean([v['mAP50_95'] for v in out['per_source'].values()]))
    out['mean_source_mAP50'] = float(np.mean([v['mAP50'] for v in out['per_source'].values()]))
    # recall by GT size at the pooled max-F1 confidence (IoU 0.5)
    from evaluate_detector_common import box_iou
    conf = pooled['operating_point']['conf']
    hit, tot = defaultdict(int), defaultdict(int)
    for r, p in zip(records, preds):
        keep = p['scores'] >= conf
        side = np.sqrt((r['gt'][:, 2] - r['gt'][:, 0]) * (r['gt'][:, 3] - r['gt'][:, 1])) if len(r['gt']) else np.zeros(0)
        bucket = np.digitize(side, SIZE_EDGES)
        found = np.zeros(len(r['gt']), bool)
        if keep.any() and len(r['gt']):
            iou = box_iou(r['gt'], p['boxes'][keep])
            for j in range(iou.shape[1]):  # boxes in descending score, each takes the best free GT (IoU >= 0.5)
                cand = np.where(~found & (iou[:, j] >= 0.5), iou[:, j], -1)
                if cand.max() >= 0.5:
                    found[int(cand.argmax())] = True
        for k, name in enumerate(('small', 'medium', 'large')):
            tot[name] += int((bucket == k).sum()); hit[name] += int((found & (bucket == k)).sum())
    out['recall_by_size_at_pooled_op'] = {k: dict(gt=tot[k], recall=hit[k] / tot[k] if tot[k] else None) for k in tot}
    out['photos_at_box_cap'] = int(sum(len(p['scores']) >= MAX_DET for p in preds))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arch', choices=['yolo26s', 'rtdetr', 'frcnn'], required=True)
    p.add_argument('--weights', required=True)
    p.add_argument('--list', default='val_select', choices=['val_select', 'val_cal'])
    p.add_argument('--out', required=True)
    a = p.parse_args()
    res = evaluate(a.arch, a.weights, a.list)
    write_json(a.out, res)
    print({k: res[k] for k in ('mean_source_mAP50_95', 'mean_source_mAP50')}, res['pooled']['mAP50_95'])


if __name__ == '__main__':
    main()
