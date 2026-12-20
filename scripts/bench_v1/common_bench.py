"""Shared definitions of the architecture benchmark (docs/TRAINING_COMPARISON_PLAN_2026-11-05.md).

Stages (every detector, every recipe, every seed of the recipe search starts from its own COCO checkpoint):
  A  ACNE04-v2 photos of lineage role train                      100 epochs / patience 20
  B  A + ACNE-DET author photos of role train                     40 epochs / patience 10   (start: A best)
  C  datasets/selfie_v1/det_v1 train (mixed + phone copies)       20 epochs / patience 6    (start: B best)
Training images are the det_v1 files (long side <= 1280, `ignore` boxes left out); stage A/B use the clean
originals only (no `_phone` / `_rep` copies). Validation = the val_select half of the det_v1 val photos restricted
to the stage's sources; val_cal is never read by training or checkpoint selection.
Recipes: R1 = the project's existing recipe per architecture, R2 = every learning rate halved. Nothing else differs.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DET_V1 = ROOT / 'datasets/selfie_v1/det_v1'
BENCH_DATA = ROOT / 'datasets/selfie_v1/bench_v1'
RUNS = ROOT / 'runs/bench_v1'
PRETRAINED = ROOT / 'models/phase1/pretrained'
VENV_PY = ROOT / 'venv/Scripts/python.exe'

STAGES = {
    'A': dict(sources=('acne04',), epochs=100, patience=20, warmup_epochs=3),
    'B': dict(sources=('acne04', 'acnedet_author'), epochs=40, patience=10, warmup_epochs=1),
    'C': dict(sources=('acne04', 'acnedet_author', 'detectdataskin2'), epochs=20, patience=6, warmup_epochs=1),
}
PREV = dict(B='A', C='B')
ARCHS = ('yolo26s', 'rtdetr', 'frcnn')
SEEDS_SEARCH, SEEDS_EXTRA = (42,), (43, 44)
MAX_DET = 300            # same output cap for every detector (RT-DETR has 300 queries)
IMGSZ = 1280

# Learning rate per stage for R1 (existing recipes: phase-1 A, combined fine-tune B, D1 C keeps B's rate).
LR_R1 = dict(yolo26s=dict(A=1e-3, B=5e-4, C=5e-4),
             rtdetr=dict(A=2e-4, B=1e-4, C=1e-4),
             frcnn=dict(A=1e-2, B=5e-3, C=5e-3))
RECIPE_LR_SCALE = dict(R1=1.0, R2=0.5)

# Ultralytics: existing optimiser settings; mosaic/mixup off (no equivalent for Faster R-CNN); nbs 64 accumulation
# is Ultralytics' own and stays (its weight decay is scaled with it); geometric/colour defaults kept.
ULTRA = dict(
    yolo26s=dict(batch=4, optimizer='AdamW', weight_decay=5e-4),
    rtdetr=dict(batch=2, optimizer='AdamW', weight_decay=1e-4, warmup_bias_lr=0.0),
)
ULTRA_COMMON = dict(imgsz=IMGSZ, mosaic=0.0, mixup=0.0, close_mosaic=0, copy_paste=0.0, max_det=MAX_DET,
                    cache=False, workers=4, deterministic=True, amp=True, plots=True)
# Faster R-CNN: the project's SGD recipe (cfg_c: lr 0.01 at 4 images per step) at 1280, full backbone trainable,
# small anchors; 4 images per optimiser step = micro-batch x accumulation (batch the recipe was tuned at).
# Pilot 2026-11-05: micro-batch 2 at 1280 spills out of the 8 GB VRAM (1.66 s/photo); micro-batch 1 runs 0.22 s/photo.
FRCNN = dict(imgsz=IMGSZ, images_per_step=4, micro_batch=1, momentum=0.9, weight_decay=1e-4, warmup_iters=300,
             min_lr_ratio=0.01, clip_grad=10.0, amp=True, trainable_layers=5, anchors=(8, 16, 32, 64, 128),
             hflip=0.5, crop_p=0.5, crop_scale=(0.6, 1.0), color_jitter=True, workers=4)


def lr(arch, recipe, stage):
    return LR_R1[arch][stage] * RECIPE_LR_SCALE[recipe]


def run_dir(arch, recipe, seed, stage):
    return RUNS / 'det' / f'{arch}_{recipe}_s{seed}' / stage


def best_weights(arch, recipe, seed, stage):
    d = run_dir(arch, recipe, seed, stage)
    return d / ('best.pth' if arch == 'frcnn' else 'weights/best.pt')


def start_weights(arch, recipe, seed, stage, chain_seed=None):
    """COCO checkpoint for stage A; otherwise the best checkpoint of the previous stage of the chain. Extra seeds
    (43/44) re-run stage C only, from the B checkpoint of the seed-42 chain of the same recipe (chain_seed)."""
    if stage == 'A':
        return 'coco' if arch == 'frcnn' else PRETRAINED / ('yolo26s.pt' if arch == 'yolo26s' else 'rtdetr-l.pt')
    return best_weights(arch, recipe, chain_seed or seed, PREV[stage])


def stage_lists(stage):
    return BENCH_DATA / f'stage_{stage}_train.txt', BENCH_DATA / f'stage_{stage}_val_select.txt'


def data_yaml(stage):
    return BENCH_DATA / f'stage_{stage}.yaml'


def read_json(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def write_json(p, v):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(v, indent=2, ensure_ascii=False, default=str), encoding='utf-8')
    tmp.replace(p)


def labels_of(image_path):
    """YOLO label file of a det_v1 image (Ultralytics rule: /images/ -> /labels/, .txt)."""
    p = Path(image_path)
    return p.parents[2] / 'labels' / p.parent.name / (p.stem + '.txt')
