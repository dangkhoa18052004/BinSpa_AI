"""Shared classifier crop pool (plan section 5): crops_v1 train crops + crops of real detector boxes.

- Base: every crops_v1 train crop (GT and one jittered crop per typed box), unchanged.
- Detector crops: the three seed-42 R1 detectors after stage C (YOLO26s, RT-DETR-L, Faster R-CNN) run on the same
  train photos (lineage role train; long side scaled to <= 1280 with INTER_AREA as in det_v1, boxes scaled back).
  Each detector keeps boxes with score >= its own max-F1 confidence on val_select (pooled, common evaluator), so
  every detector contributes the boxes it would show. Boxes are matched one-to-one to the typed GT (descending score,
  IoU >= 0.3, the primary acceptance IoU) and take the GT type; unmatched boxes are dropped (never a negative class).
  At most one crop per (GT box, detector). Crop rule = crops_v1 (square, 2 x box side, min 32 px, cap 512 px).
- Val: crops_v1 val GT crops of the lineage groups in val_select only (val_cal is kept for calibration).
- Train photos only: no val/T1/T2 photo is cropped. The detectors were fitted on these same train photos, so the
  detector crops are in-sample (not out-of-fold); reported as such.
Writes datasets/selfie_v1/crops_bench_v1/{crop_manifest.csv, train/<cls>/*.jpg, cache_*_256.npy (+ _paths.txt, built
row by row so the pool never has to fit in RAM), build.json}. The same pool is used by every classifier.
Usage: venv/Scripts/python.exe -u scripts/bench_v1/build_crop_pool.py
"""
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[0] / 'phase1'))
sys.path.insert(0, str(HERE.parents[0] / 'phase2'))
sys.path.insert(0, str(HERE.parents[0] / 'data_v2'))
sys.path.insert(0, str(HERE.parents[0] / 'evaluation_v2'))
from common_bench import ARCHS, BENCH_DATA, ROOT, best_weights, read_json, run_dir, write_json  # noqa: E402

CROPS_V1 = ROOT / 'datasets/selfie_v1/crops_v1'
OUT = ROOT / 'datasets/selfie_v1/crops_bench_v1'
FIELDS = ['source_id', 'source_image', 'annotation_id', 'cls', 'bbox', 'crop_xywh', 'crop_side', 'crop_path', 'split',
          'source', 'kind', 'lineage_group_id']
MATCH_IOU, CAP, SIDE, CACHE_SIDE = 0.3, 512, 1280, 256


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def val_select_groups():
    from build_splits import parse
    lineage = [json.loads(x) for x in (ROOT / 'datasets/selfie_v1/lineage.jsonl').read_text(encoding='utf-8').splitlines()]
    key = {(r['source'], Path(r['path']).stem): r['lineage_group_id'] for r in lineage}
    split = read_json(BENCH_DATA / 'val_split.json')['split']
    return {key[parse(n)[:2]] for n, h in split.items() if h == 'val_select'}


def conf_of(arch):
    f = run_dir(arch, 'R1', 42, 'C') / 'eval_val_select.json'
    if not f.exists():
        from eval_detectors import evaluate
        write_json(f, evaluate(arch, best_weights(arch, 'R1', 42, 'C')))
    return read_json(f)['pooled']['operating_point']['conf']


def read_photo(path, w, h):
    img = cv2.imread(str(ROOT / path))
    if w is None:
        h, w = img.shape[:2]
    if img.shape[:2] != (h, w):
        img = cv2.imread(str(ROOT / path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if img.shape[:2] != (h, w):
        raise SystemExit(f'{path}: size differs from annotation')
    return img


def match(gt, boxes):
    """Detector boxes (descending score) -> {gt index: box}, one-to-one, IoU >= MATCH_IOU."""
    from evaluate_pipeline import iou
    if not len(gt) or not len(boxes):
        return {}
    m = iou(boxes, gt)
    taken, out = set(), {}
    for j in range(len(boxes)):
        cand = [(m[j, k], k) for k in range(len(gt)) if k not in taken and m[j, k] >= MATCH_IOU]
        if cand:
            _, k = max(cand)
            taken.add(k)
            out[k] = boxes[j]
    return out


def write_cache(rows, split, root):
    """cache_<split>_256.npy exactly as train_v2/train_classifier.load_split would build it, written row by row."""
    paths = [r['crop_path'] for r in rows]
    x = np.lib.format.open_memmap(root / f'cache_{split}_{CACHE_SIDE}.npy', mode='w+', dtype=np.uint8,
                                  shape=(len(paths), CACHE_SIDE, CACHE_SIDE, 3))
    old_idx = {p: i for i, p in enumerate((CROPS_V1 / f'cache_{split}_{CACHE_SIDE}_paths.txt').read_text(encoding='utf-8').split('\n'))}
    old = np.load(CROPS_V1 / f'cache_{split}_{CACHE_SIDE}.npy', mmap_mode='r')
    for i, p in enumerate(paths):
        rel = p.removeprefix('../crops_v1/')
        if p.startswith('../crops_v1/') and rel in old_idx:
            x[i] = old[old_idx[rel]]
        else:
            x[i] = cv2.resize(cv2.imread(str(root / p)), (CACHE_SIDE, CACHE_SIDE), interpolation=cv2.INTER_AREA)[:, :, ::-1]
    x.flush()
    del x
    (root / f'cache_{split}_{CACHE_SIDE}_paths.txt').write_text('\n'.join(paths), encoding='utf-8')


def main():
    from build_cls_dataset import photos
    from eval_detectors import Predictor
    from make_crops import crop_box
    if (OUT / 'build.json').exists():
        print('Already built:', OUT)
        return
    with (CROPS_V1 / 'crop_manifest.csv').open(encoding='utf-8-sig') as f:
        base = list(csv.DictReader(f))
    groups = val_select_groups()
    train_rows = [dict(r, crop_path='../crops_v1/' + r['crop_path']) for r in base if r['split'] == 'train']
    val_rows = [dict(r, crop_path='../crops_v1/' + r['crop_path']) for r in base if r['split'] == 'val'
                and r['lineage_group_id'] in groups]
    train_photos = photos('train')
    confs, stats = {}, Counter()
    for arch in ARCHS:
        confs[arch] = conf_of(arch)
        pred = Predictor(arch, best_weights(arch, 'R1', 42, 'C'))
        for n, (src, path, w, h, gid, boxes) in enumerate(train_photos):
            img = read_photo(path, w, h)
            H, W = img.shape[:2]
            s = min(1.0, SIDE / max(H, W))
            small = cv2.resize(img, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA) if s < 1 else img
            b, sc = pred(small)
            b = b[sc >= confs[arch]] / s
            gt = np.array([bx['bbox'] for bx in boxes], float).reshape(-1, 4)
            stem = f'{src}_{Path(path).stem}'
            for k, (x1, y1, x2, y2) in sorted(match(gt, b).items()):
                cls = boxes[k]['label']
                x0, y0, side = crop_box([x1, y1, x2 - x1, y2 - y1], W, H)
                crop = img[y0:y0 + side, x0:x0 + side]
                if crop.size == 0:
                    continue
                if side > CAP:
                    crop = cv2.resize(crop, (CAP, CAP), interpolation=cv2.INTER_AREA)
                rel = f'train/{cls}/{stem}_{k}_{arch}.jpg'
                (OUT / 'train' / cls).mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(OUT / rel), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                train_rows.append(dict(source_id=stem, source_image=path, annotation_id=k, cls=cls,
                                       bbox=json.dumps([round(x1, 1), round(y1, 1), round(x2 - x1, 1), round(y2 - y1, 1)]),
                                       crop_xywh=json.dumps([x0, y0, side, side]), crop_side=side, crop_path=rel,
                                       split='train', source=src, kind=f'det_{arch}', lineage_group_id=gid))
                stats[f'{arch}:{cls}'] += 1
            stats[f'{arch}:typed_gt'] += len(boxes)
            if n % 200 == 0:
                print(arch, n, len(train_photos), flush=True)
        del pred
    rows = train_rows + val_rows
    with (OUT / 'crop_manifest.csv').open('w', newline='', encoding='utf-8-sig') as f:
        wr = csv.DictWriter(f, FIELDS)
        wr.writeheader()
        wr.writerows(rows)
    for split, rs in (('train', train_rows), ('val', val_rows)):
        write_cache(rs, split, OUT)
    write_json(OUT / 'build.json', dict(
        script=str(Path(__file__).relative_to(ROOT)), script_sha256=sha(__file__), crops_v1_manifest_sha256=sha(CROPS_V1 / 'crop_manifest.csv'),
        detectors={a: dict(weights=str(best_weights(a, 'R1', 42, 'C')), sha256=sha(best_weights(a, 'R1', 42, 'C')), conf=confs[a])
                   for a in ARCHS},
        match_iou=MATCH_IOU, val='crops_v1 val GT crops of val_select lineage groups',
        counts=dict(train=dict(Counter(r['kind'] for r in train_rows)), val=len(val_rows)), stats=dict(sorted(stats.items())),
        manifest_sha256=sha(OUT / 'crop_manifest.csv')))
    print(json.dumps(dict(sorted(stats.items())), indent=1))


if __name__ == '__main__':
    main()
