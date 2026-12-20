"""M5 step 1 (GPU): raw pipeline outputs of one benchmark detector checkpoint with both classifiers of the same seed.

Pipelines = 3 detectors x 2 classifiers (plan section 7), each at seeds 42/43/44; detector seed s is paired with
classifier seed s. The detector is the stage-C best checkpoint of its locked recipe (runs/bench_v1/recipe_selection.json),
the classifier the best.pth of its locked recipe (runs/bench_v1/cls_recipe_selection.json).

Per photo, as scripts/phase2/tiered_pipeline.raw_analyze, nothing withheld:
  - input check: copied from the earlier caches of the same photos (runs/selfie_v1/raw_cache/baseline for val, T1,
    T3, T4; runs/selfie_v1/final for T2). Same gate file (sha256 checked); it does not depend on the models;
  - detector: photo scaled to long side <= 1280 with INTER_AREA (how the det_v1 training files were made), boxes
    scaled back; every box with score >= floor = 0.5 x the checkpoint's val_select max-F1 confidence (common
    evaluator, IoU 0.5), at most 300. Display thresholds are chosen later on calibrated probabilities; the floor only
    removes boxes far below any threshold the location-precision target allows (fixed before any pipeline result);
  - crops from the full photo (crop rule of crops_v1), classifier logits at temperature 1 and Mahalanobis crop
    distances to the classifier's own domain statistics (its features of the crops_v1 train GT crops, as for the
    P08b candidates).
Sets: val (val_select + val_cal), T1, T2, T3 (T1 x t3_degrade.VARIANTS), T4 (SCIN head/neck). T2 was used once by
P11; here it is a development set like T1 (plan section 8).
Writes runs/bench_v1/pipe/<arch>_<cls>_s<seed>/{meta.json, <set>.jsonl} (append, resumable) and
runs/bench_v1/pipe/domain_<cls>_s<seed>.npz; done file runs/bench_v1/pipe/cache_<arch>_s<seed>.json.
Usage: venv/Scripts/python.exe -u scripts/bench_v1/pipe_cache.py --arch rtdetr --seed 42
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[0] / 'phase1'))
sys.path.insert(0, str(HERE.parents[0] / 'phase2'))
sys.path.insert(0, str(HERE.parents[0] / 'evaluation_v2'))
from common_bench import ARCHS, IMGSZ, MAX_DET, ROOT, RUNS, best_weights, read_json, run_dir, write_json  # noqa: E402

PIPE = RUNS / 'pipe'
CLS = ('effnet', 'convnext')
SETS = ('val', 'T1', 'T2', 'T3', 'T4')
FLOOR_FRACTION = 0.5
OLD_CACHE = dict(val='runs/selfie_v1/raw_cache/baseline/val.jsonl', T1='runs/selfie_v1/raw_cache/baseline/T1.jsonl',
                 T3='runs/selfie_v1/raw_cache/baseline/T3.jsonl', T4='runs/selfie_v1/raw_cache/baseline/T4.jsonl',
                 T2='runs/selfie_v1/final/T2.jsonl')


def chosen():
    det = read_json(RUNS / 'recipe_selection.json')['chosen']
    cls = read_json(RUNS / 'cls_recipe_selection.json')['chosen']
    return det, cls


def det_weights(arch, seed):
    return best_weights(arch, chosen()[0][arch], seed, 'C')


def cls_weights(cls, seed):
    return ROOT / 'runs/selfie_v1' / f'bench_v1_cls_{cls}_{chosen()[1][cls]}_s{seed}' / 'best.pth'


def tag(arch, cls, seed):
    return f'{arch}_{cls}_s{seed}'


def det_conf(arch, seed):
    """Pooled val_select max-F1 confidence of the checkpoint (eval_detectors.evaluate; computed once if missing)."""
    f = run_dir(arch, chosen()[0][arch], seed, 'C') / 'eval_val_select.json'
    if not f.exists():
        from eval_detectors import evaluate
        write_json(f, evaluate(arch, det_weights(arch, seed)))
    return float(read_json(f)['pooled']['operating_point']['conf'])


def items_of(name):
    from evaluate_pipeline import eval_items
    from run_raw_cache import items_of as old_items
    if name == 'T2':
        return [dict(key=it['path']) for it in eval_items('T2')]
    return old_items(name)


def input_checks(name):
    from common2 import digest
    meta = read_json(ROOT / 'runs/selfie_v1/raw_cache/baseline/meta.json')
    if meta['gate_sha256'] != digest(ROOT / 'models/phase2/input_gate.json'):
        raise SystemExit('input gate changed since the baseline cache; the input checks cannot be reused')
    out = {}
    for line in (ROOT / OLD_CACHE[name]).read_text(encoding='utf-8').splitlines():
        r = json.loads(line)
        if 'input_check' in r:
            out[r['key']] = r['input_check']
    return out


def domain_of(clf, cls, seed):
    from input_gate import DomainScore
    from run_raw_cache import fit_domain
    f = PIPE / f'domain_{cls}_s{seed}.npz'
    return DomainScore.load(f) if f.exists() else fit_domain(clf, f)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--arch', choices=ARCHS, required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--sets', nargs='+', default=list(SETS))
    a = p.parse_args()
    from common2 import digest
    from eval_detectors import Predictor
    from make_crops import crop_box
    from predict_acne_type import TypeClassifier
    from run_raw_cache import load
    done = PIPE / f'cache_{a.arch}_s{a.seed}.json'
    if done.exists():
        print('already done:', done)
        return
    PIPE.mkdir(parents=True, exist_ok=True)
    conf = det_conf(a.arch, a.seed)
    floor = FLOOR_FRACTION * conf
    dw = det_weights(a.arch, a.seed)
    clfs = {c: TypeClassifier(cls_weights(c, a.seed), temperature=1.0) for c in CLS}
    domains = {c: domain_of(clfs[c], c, a.seed) for c in CLS}
    pred = Predictor(a.arch, dw)
    pred(np.zeros((640, 640, 3), np.uint8))  # warm-up
    for c in CLS:
        d = PIPE / tag(a.arch, c, a.seed)
        d.mkdir(parents=True, exist_ok=True)
        meta = dict(arch=a.arch, cls=c, seed=a.seed, detector=str(dw.relative_to(ROOT)), detector_sha256=digest(dw),
                    detector_val_select_conf=conf, box_floor=floor, classifier=str(cls_weights(c, a.seed).relative_to(ROOT)),
                    classifier_sha256=digest(cls_weights(c, a.seed)), classes=clfs[c].classes, temperature=1.0,
                    domain_stats=f'runs/bench_v1/pipe/domain_{c}_s{a.seed}.npz', imgsz=IMGSZ, max_det=MAX_DET,
                    input_check='copied from ' + ', '.join(sorted(set(OLD_CACHE.values()))))
        old = d / 'meta.json'
        if old.exists() and {k: v for k, v in read_json(old).items() if k.endswith('sha256')} != {k: v for k, v in meta.items() if k.endswith('sha256')}:
            raise SystemExit(f'{d} was made with other checkpoints; move it away first')
        write_json(old, meta)
    for name in a.sets:
        checks = input_checks(name)
        items = items_of(name)
        files = {c: PIPE / tag(a.arch, c, a.seed) / f'{name}.jsonl' for c in CLS}
        have = {c: {json.loads(x)['key'] for x in f.read_text(encoding='utf-8').splitlines()} if f.exists() else set()
                for c, f in files.items()}
        todo = [it for it in items if not all(it['key'] in h for h in have.values())]
        missing = [it['key'] for it in items if it['key'] not in checks]
        if missing:
            raise SystemExit(f'{name}: {len(missing)} photos without a cached input check, e.g. {missing[:3]}')
        print(f'{a.arch} s{a.seed} {name}: {len(items)} photos, {len(todo)} to run', flush=True)
        outs = {c: f.open('a', encoding='utf-8') for c, f in files.items()}
        try:
            for k, it in enumerate(todo):
                img = load(it)
                t0 = time.perf_counter()
                H, W = img.shape[:2]
                s = min(1.0, IMGSZ / max(H, W))
                small = cv2.resize(img, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA) if s < 1 else img
                b, sc = pred(small)
                keep = sc >= floor
                b, sc = b[keep] / s, sc[keep]
                t_det = time.perf_counter() - t0
                crops = []
                for (x1, y1, x2, y2) in b:
                    x0, y0, side = crop_box([x1, y1, x2 - x1, y2 - y1], W, H)
                    crops.append(img[y0:y0 + side, x0:x0 + side])
                extra = {x: v for x, v in it.items() if x not in ('boxes', 'path')}
                for c in CLS:
                    if it['key'] in have[c]:  # written before an interruption
                        continue
                    t1 = time.perf_counter()
                    feats, logits = clfs[c].embed(crops)
                    dist = domains[c].crops(feats) if len(feats) else np.zeros(0)
                    rec = dict(size=[int(W), int(H)], input_check=checks[it['key']],
                               boxes=[dict(bbox=[float(v) for v in bb], score=float(ss), logits=[float(v) for v in lg], crop_domain=float(dd))
                                      for bb, ss, lg, dd in zip(b, sc, logits, dist)],
                               seconds_det=round(t_det, 4), seconds_cls=round(time.perf_counter() - t1, 4), set=name, **extra)
                    outs[c].write(json.dumps(rec, ensure_ascii=False) + '\n')
                    outs[c].flush()
                if (k + 1) % 100 == 0:
                    print(f'  {name} {k + 1}/{len(todo)}', flush=True)
        finally:
            for f in outs.values():
                f.close()
    if set(a.sets) == set(SETS):
        write_json(done, dict(arch=a.arch, seed=a.seed, detector=str(dw.relative_to(ROOT)), floor=floor,
                              tags=[tag(a.arch, c, a.seed) for c in CLS]))
    print('done', flush=True)


if __name__ == '__main__':
    main()
