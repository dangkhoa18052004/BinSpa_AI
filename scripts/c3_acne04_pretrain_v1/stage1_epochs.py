"""Is 10 epochs of ACNE04 enough? Scores the EMA weights of epochs 8, 9 and 10 on ACNE04 val (175 images, one class).
Same metric code path as stage1_check.py, but merge_trace comes from its original module (the historical backend replaces torch.load)."""
import numpy as np
import torch
from .common import *
from scripts.nb2_rfdetr_context_v1.infer_01 import Predictor as H
from scripts.c3_s1t1_seed_stability_v1.adapter import Adapter
from scripts.c3_s1t1_seed_stability_v1.engine import seed
from scripts.post_pilot_inference_audit_v1.engine import merge_trace
from scripts.skin_multicondition_v1.evaluation.evaluator import iou
from scripts.skin_multicondition_v1.recall_recovery import read_bgr

SNAP = ROOT/'runs/c3_acne04_stage1_snapshots'
DATA04 = ROOT/'datasets/phase1_acne_detection'


class S1(H):
    def __init__(self, state):
        seed(SEED); self.adapter = Adapter(read_json(CF/'stage1/effective_config.json')['recipe'], SEED); self.model = self.adapter.build(False).cuda().eval(); seed(SEED)
        self.model.load_state_dict(state, strict=True)


def curve(ev, n):
    """ev: (score, hit) -> AP50 and best-F1 precision/recall."""
    ev = sorted(ev, reverse=True); tp = np.cumsum([b for _, b in ev]); pre = tp/np.arange(1, len(ev)+1); rec = tp/n; env = np.maximum.accumulate(pre[::-1])[::-1]
    ap = float(np.mean([env[np.searchsorted(rec, t)] if t <= rec[-1] else 0 for t in np.linspace(0, 1, 101)])); f1 = 2*pre*rec/np.maximum(pre+rec, 1e-9); k = int(f1.argmax())
    return ap, float(pre[k]), float(rec[k]), float(f1[k])


def score(state, ims, check):
    p = S1(state); per = []
    for r in ims:
        check(); img = read_bgr(ROOT/'raw/ACNE04_images'/r['file_name']); h, w = img.shape[:2]
        l = np.loadtxt(DATA04/'labels/val'/f"{Path(r['file_name']).stem}.txt", ndmin=2)
        g = [[(x-a/2)*w, (y-b/2)*h, (x+a/2)*w, (y+b/2)*h] for _, x, y, a, b in l]
        pr = [dict(q, raw_index=i) for i, q in enumerate(q for ps in p.passes(img, r['image_id']) for q in ps['predictions'] if q['class_id'] == 0)]
        pr = sorted([pr[i] for i in merge_trace(pr)[2]], key=lambda q: -q['detector_score']); ov = iou([q['bbox_xyxy'] for q in pr], g); used = set(); ev = []
        for j, q in enumerate(pr):
            c = [v for v in range(len(g)) if v not in used and ov[j, v] >= .5]; hit = max(c, key=lambda v: ov[j, v]) if c else None
            if hit is not None: used.add(hit)
            ev.append((q['detector_score'], hit is not None))
        per.append((ev, len(g)))
    del p; torch.cuda.empty_cache()
    return per


def main():
    protocol_check(); s = read_json(RF/'stage1/training_summary.json'); assert s['status'] == 'COMPLETE'
    final = ROOT/s['checkpoint']; assert sha(final) == s['checkpoint_sha256']
    ims = [r for r in read_json(DATA04/'manifest.json')['images'] if r['split'] == 'val']; runs = {}; rows = []
    with session('stage1_epochs', 'GPU') as check:
        for epoch, path, key, calls in [(8, SNAP/'call_3112.pt', 'ema', 3112), (9, SNAP/'call_3501.pt', 'ema', 3501), (10, final, 'model', 3890)]:
            ck = torch.load(path, map_location='cpu', weights_only=False); assert ck.get('calls', ck.get('optimizer_calls')) == calls
            runs[epoch] = per = score(ck[key], ims, check); del ck
            ap, pr, rc, f1 = curve([e for ev, _ in per for e in ev], sum(n for _, n in per))
            rows.append(dict(epoch=epoch, calls=calls, images=len(ims), lesions=sum(n for _, n in per), AP50=ap, best_F1=f1, precision=pr, recall=rc)); print(rows[-1], flush=True)
    rng = np.random.default_rng(SEED); diffs = {'9-8': [], '10-9': [], '10-8': []}
    for _ in range(1000):
        ix = rng.integers(0, len(ims), len(ims)); a = {e: curve([x for i in ix for x in per[i][0]], sum(per[i][1] for i in ix))[0] for e, per in runs.items()}
        for k in diffs: hi, lo = map(int, k.split('-')); diffs[k].append(a[hi]-a[lo])
    ci = {k: dict(delta=next(r['AP50'] for r in rows if r['epoch'] == int(k.split('-')[0]))-next(r['AP50'] for r in rows if r['epoch'] == int(k.split('-')[1])), CI95=np.percentile(v, [2.5, 97.5]).tolist()) for k, v in diffs.items()}
    res = dict(at=now(), status='COMPLETE', rows=rows, AP50_paired_image_bootstrap=ci, role='diagnostic after DECISION.json; never used for selection')
    write_json(RF/'STAGE1_EPOCHS_ACNE04_VAL.json', res); print(json.dumps(ci, indent=1), flush=True)


if __name__ == '__main__':
    main()
