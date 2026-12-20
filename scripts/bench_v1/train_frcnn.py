"""One benchmark stage of Faster R-CNN ResNet-50-FPN (torchvision) at 1280; settings in common_bench.py.

- Same train/val lists and label files as the Ultralytics stages (det_v1 files, long side <= 1280); images are read
  at their stored size, never cached at a smaller side; torchvision's transform keeps long side 1280.
- Project SGD recipe (warm-up + cosine, AMP, grad clip 10), 4 images per optimiser step = micro-batch x gradient
  accumulation (the backbone uses FrozenBatchNorm, so accumulation is exact). Full backbone trainable, anchors 8-128.
- Augmentation: random crop (p 0.5, side 0.6-1.0), horizontal flip, brightness/contrast jitter; seeded per
  (seed, epoch, photo).
- Every epoch: val_select mAP50-95 with the phase-1 common evaluator (pooled); best.pth = best epoch, early stop on it.
An interrupted run resumes from last.pth; a completed run is never retrained. Micro-batch falls back 2 -> 1 on OOM
(same 4 images per step).
Usage: venv/Scripts/python.exe -u scripts/bench_v1/train_frcnn.py --recipe R1 --seed 42 --stage A
       ... --stage C --seed 43 --chain-seed 42 ;  ... --pilot 60
"""
import argparse
import csv
import gc
import hashlib
import math
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'phase1'))
from common_bench import (BENCH_DATA, FRCNN, MAX_DET, RUNS, STAGES, labels_of, lr, run_dir, stage_lists,  # noqa: E402
                          start_weights, write_json)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read_list(path):
    return [Path(x) for x in Path(path).read_text(encoding='utf-8').split()]


def load(path):
    img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    boxes = []
    lab = labels_of(path)
    for line in (lab.read_text().splitlines() if lab.exists() else []):
        _, cx, cy, bw, bh = map(float, line.split())
        boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
    return img, np.array(boxes, np.float32).reshape(-1, 4)


class TrainSet:
    def __init__(self, files, cfg, seed):
        self.files, self.cfg, self.seed, self.epoch = files, cfg, seed, 0

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        import torch
        image, boxes = load(self.files[i])
        c = self.cfg
        rng = np.random.default_rng([self.seed, self.epoch, i])
        if rng.random() < c['crop_p'] and len(boxes):
            h, w = image.shape[:2]
            f = rng.uniform(*c['crop_scale'])
            ch, cw = int(h * f), int(w * f)
            y0, x0 = int(rng.integers(0, h - ch + 1)), int(rng.integers(0, w - cw + 1))
            ctr = (boxes[:, :2] + boxes[:, 2:]) / 2
            keep = (ctr[:, 0] >= x0) & (ctr[:, 0] < x0 + cw) & (ctr[:, 1] >= y0) & (ctr[:, 1] < y0 + ch)
            if keep.any():  # never produce a crop without supervision
                image = image[y0:y0 + ch, x0:x0 + cw]
                boxes = boxes[keep] - [x0, y0, x0, y0]
                boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, cw)
                boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, ch)
        if rng.random() < c['hflip']:
            image = image[:, ::-1]
            w = image.shape[1]
            boxes = np.stack([w - boxes[:, 2], boxes[:, 1], w - boxes[:, 0], boxes[:, 3]], 1).reshape(-1, 4)
        if c['color_jitter']:
            image = np.clip(image.astype(np.float32) * rng.uniform(0.8, 1.2) + rng.uniform(-20, 20), 0, 255)
        boxes = boxes[((boxes[:, 2] - boxes[:, 0]) > 0.5) & ((boxes[:, 3] - boxes[:, 1]) > 0.5)]
        x = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float().div_(255)
        return x, dict(boxes=torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                       labels=torch.ones(len(boxes), dtype=torch.int64))


def collate(batch):
    return tuple(zip(*batch))


def make_model(cfg, start):
    import torch
    from train_faster_rcnn import build_model
    # Always built from the COCO weights: without them torchvision swaps FrozenBatchNorm for trainable BatchNorm
    # (useless at micro-batch 1) and ignores trainable_layers. A later stage then overwrites every weight.
    model = build_model(cfg, pretrained=True)
    if start != 'coco':
        state = torch.load(str(start), map_location='cpu', weights_only=False)
        model.load_state_dict({k: v.float() for k, v in state['model'].items()})
    model.roi_heads.detections_per_img = MAX_DET
    return model


def predict(model, files):
    """-> records, preds for the common evaluator (pixels of the stored file)."""
    import torch
    model.eval()
    records, preds = [], []
    with torch.inference_mode(), torch.autocast('cuda'):
        for f in files:
            image, gt = load(f)
            x = torch.from_numpy(image).cuda().permute(2, 0, 1).float().div_(255)
            out = model([x])[0]
            s = out['scores'].float().cpu().numpy().astype(np.float64)
            o = np.argsort(-s, kind='stable')
            preds.append(dict(boxes=out['boxes'].float().cpu().numpy().astype(np.float64)[o].reshape(-1, 4), scores=s[o]))
            records.append(dict(file_name=f.name, gt=gt.astype(np.float64)))
    return records, preds


def jsonable(cfg):
    return {k: list(v) if isinstance(v, tuple) else v for k, v in cfg.items()}


def fit(run, cfg, start, train_files, val_files, epochs, patience, seed):
    import torch
    from evaluate_detector_common import compute_metrics
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    run.mkdir(parents=True, exist_ok=True)
    model = make_model(cfg, start).cuda()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=cfg['lr'], momentum=cfg['momentum'], weight_decay=cfg['weight_decay'])
    ds = TrainSet(train_files, cfg, seed)
    accum = cfg['images_per_step'] // cfg['micro_batch']
    loader_gen = torch.Generator().manual_seed(seed)
    steps_per_epoch = len(train_files) // cfg['images_per_step']
    total = epochs * steps_per_epoch

    def lam(it):
        if it < cfg['warmup_iters']:
            return 0.001 + (1 - 0.001) * it / cfg['warmup_iters']
        prog = (it - cfg['warmup_iters']) / max(1, total - cfg['warmup_iters'])
        return cfg['min_lr_ratio'] + (1 - cfg['min_lr_ratio']) * 0.5 * (1 + math.cos(math.pi * prog))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lam)
    scaler = torch.amp.GradScaler('cuda', enabled=cfg['amp'])
    history, first, best, stale = [], 0, -1.0, 0
    if (run / 'last.pth').exists():
        st = torch.load(run / 'last.pth', map_location='cpu', weights_only=False)
        if st['config'] != jsonable(cfg):
            raise RuntimeError(f'{run}/last.pth has another config')
        model.load_state_dict(st['model']); opt.load_state_dict(st['optimizer'])
        sched.load_state_dict(st['scheduler']); scaler.load_state_dict(st['scaler'])
        history, first, best, stale = st['history'], st['epoch'], st['best'], st['stale']
        loader_gen.set_state(st['loader_gen'])
        print(f'Resuming {run} from epoch {first}', flush=True)
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(first, epochs):
        if stale >= patience:
            break
        ds.epoch = epoch
        loader = torch.utils.data.DataLoader(ds, batch_size=cfg['micro_batch'], shuffle=True, generator=loader_gen,
                                             num_workers=cfg['workers'], collate_fn=collate, drop_last=True,
                                             pin_memory=True)
        model.train()
        t0, sums, n = time.time(), {}, 0
        opt.zero_grad(set_to_none=True)
        for k, (images, targets) in enumerate(loader):
            if k >= steps_per_epoch * accum:
                break
            images = [im.cuda(non_blocking=True) for im in images]
            targets = [{kk: v.cuda() for kk, v in t.items()} for t in targets]
            with torch.autocast('cuda', enabled=cfg['amp']):
                losses = model(images, targets)
            loss = sum(losses.values())
            if not torch.isfinite(loss):
                raise RuntimeError(f'non-finite loss at epoch {epoch + 1}: { {kk: float(v) for kk, v in losses.items()} }')
            scaler.scale(loss / accum).backward()
            for kk, v in losses.items():
                sums[kk] = sums.get(kk, 0.0) + v.item()
            n += 1
            if (k + 1) % accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, cfg['clip_grad'])
                scaler.step(opt); scaler.update(); sched.step()
                opt.zero_grad(set_to_none=True)
        train_sec = time.time() - t0
        m, _ = compute_metrics(*predict(model, val_files))
        row = dict(epoch=epoch + 1, **{f'train/{kk}': v / max(n, 1) for kk, v in sums.items()}, lr=opt.param_groups[0]['lr'],
                   val_mAP50=m['mAP50'], val_mAP50_95=m['mAP50_95'], train_seconds=train_sec, epoch_seconds=time.time() - t0,
                   peak_vram_gb=torch.cuda.max_memory_reserved() / 1024 ** 3)
        history.append(row)
        print(row, flush=True)
        if row['val_mAP50_95'] > best:
            best, stale = row['val_mAP50_95'], 0
            torch.save(dict(config=jsonable(cfg), model=model.state_dict(), epoch=epoch + 1, val=row), run / 'best.pth')
        else:
            stale += 1
        with open(run / 'results.csv', 'w', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, fieldnames=list(history[-1]))
            w.writeheader(); w.writerows(history)
        torch.save(dict(config=jsonable(cfg), model=model.state_dict(), optimizer=opt.state_dict(), scheduler=sched.state_dict(),
                        scaler=scaler.state_dict(), epoch=epoch + 1, best=best, stale=stale, history=history,
                        loader_gen=loader_gen.get_state()), run / 'last.pth')
        write_json(run.parent / f'{run.name}_status.json', dict(updated_utc=datetime.now(timezone.utc).isoformat(),
                                                                epoch=epoch + 1, epochs=epochs, last=row, best=best))
    return history


def main():
    import torch
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--recipe', choices=['R1', 'R2'])
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--stage', choices=list(STAGES))
    p.add_argument('--chain-seed', type=int)
    p.add_argument('--pilot', type=int)
    a = p.parse_args()
    if a.pilot:
        return pilot(a.pilot)
    spec = STAGES[a.stage]
    run = run_dir('frcnn', a.recipe, a.seed, a.stage)
    if (run / 'completed.json').exists():
        print('Already completed:', run)
        return
    start = start_weights('frcnn', a.recipe, a.seed, a.stage, a.chain_seed)
    if start != 'coco' and not Path(start).exists():
        raise SystemExit(f'start checkpoint missing: {start}')
    train_list, val_list = stage_lists(a.stage)
    cfg = dict(FRCNN, lr=lr('frcnn', a.recipe, a.stage))
    for mb in dict.fromkeys((cfg['micro_batch'], 1)):
        if (run / f'oom_mb{mb}.flag').exists():
            continue
        try:
            t0 = time.time()
            history = fit(run, dict(cfg, micro_batch=mb), start, read_list(train_list), read_list(val_list),
                          spec['epochs'], spec['patience'], a.seed)
            break
        except torch.OutOfMemoryError as e:
            (run / f'oom_mb{mb}.flag').write_text(str(e)[:2000])
            for f in ('last.pth', 'best.pth', 'results.csv'):
                (run / f).unlink(missing_ok=True)   # restart this stage cleanly at the smaller micro-batch
            gc.collect(); torch.cuda.empty_cache()
            print(f'OOM at micro-batch {mb}; restarting with 1 (same 4 images per step)', flush=True)
    else:
        raise RuntimeError('OOM at micro-batch 1')
    b = max(history, key=lambda r: r['val_mAP50_95'])
    (run / 'last.pth').unlink(missing_ok=True)
    write_json(run / 'completed.json', dict(
        arch='frcnn', recipe=a.recipe, seed=a.seed, stage=a.stage, chain_seed=a.chain_seed, settings=jsonable(dict(cfg, micro_batch=mb)),
        epochs=spec['epochs'], patience=spec['patience'], start=str(start), start_sha256=None if start == 'coco' else sha(start),
        pretrained='torchvision FasterRCNN_ResNet50_FPN_Weights.COCO_V1' if start == 'coco' else None,
        data_build_sha256=sha(BENCH_DATA / 'build.json'), train_list_sha256=sha(train_list), val_list_sha256=sha(val_list),
        actual_epochs=len(history), best_epoch=b['epoch'], best_val_select=dict(mAP50=b['val_mAP50'], mAP50_95=b['val_mAP50_95']),
        logged_train_hours=sum(r['epoch_seconds'] for r in history) / 3600, wall_hours_this_process=(time.time() - t0) / 3600,
        best_sha256=sha(run / 'best.pth'), peak_train_vram_gb=max(r['peak_vram_gb'] for r in history),
        torch=torch.__version__, completed_utc=datetime.now(timezone.utc).isoformat()))


def pilot(n):
    """Speed / VRAM on n stage-C train photos (no checkpoint kept) and inference time on 30 val photos."""
    import torch
    files = read_list(stage_lists('C')[0])
    files = files[::max(1, len(files) // n)][:n]
    out = {}
    for mb in (2, 1):
        cfg = dict(FRCNN, lr=1e-3, micro_batch=mb)
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        model = make_model(cfg, 'coco').cuda().train()
        opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=1e-3, momentum=0.9)
        scaler = torch.amp.GradScaler('cuda')
        loader = torch.utils.data.DataLoader(TrainSet(files, cfg, 42), batch_size=mb, shuffle=False,
                                             num_workers=cfg['workers'], collate_fn=collate)
        stamps = []
        try:
            for images, targets in loader:
                images = [im.cuda() for im in images]
                targets = [{k: v.cuda() for k, v in t.items()} for t in targets]
                with torch.autocast('cuda'):
                    loss = sum(model(images, targets).values())
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
                torch.cuda.synchronize(); stamps.append(time.perf_counter())
        except torch.OutOfMemoryError:
            out[f'mb{mb}'] = 'OOM'
            del model, opt; gc.collect(); torch.cuda.empty_cache()
            continue
        per = float(np.median(np.diff(stamps[3:])))
        out[f'mb{mb}'] = dict(seconds_per_micro_batch=per, seconds_per_photo=per / mb,
                              peak_reserved_gb=torch.cuda.max_memory_reserved() / 1024 ** 3)
        t0 = time.time()
        predict(model, read_list(stage_lists('C')[1])[:30])
        out[f'mb{mb}']['val_seconds_per_photo'] = (time.time() - t0) / 30
        del model, opt; gc.collect(); torch.cuda.empty_cache()
    write_json(RUNS / 'pilot/frcnn.json', dict(photos=n, **out))
    print(out)


if __name__ == '__main__':
    main()
