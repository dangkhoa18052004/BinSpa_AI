"""One benchmark stage of an Ultralytics detector (YOLO26s or RT-DETR-L); settings in common_bench.py.

An interrupted run resumes from its last.pt; a completed run (completed.json) is never retrained.
Usage: venv/Scripts/python.exe -u scripts/bench_v1/train_ultra.py --arch rtdetr --recipe R1 --seed 42 --stage A
       ... --stage C --seed 43 --chain-seed 42        (extra seed: stage C only, from the seed-42 B checkpoint)
       ... --pilot 40                                 (VRAM / speed check: 40 train photos of stage C, 1 epoch)
"""
import argparse
import csv
import hashlib
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'phase1'))
from common_bench import (BENCH_DATA, RUNS, STAGES, ULTRA, ULTRA_COMMON, data_yaml, lr, read_json, run_dir,  # noqa: E402
                          stage_lists, start_weights, write_json)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def patch_amp():
    """Same AMP policy as every earlier run on this machine (phase-1 AMP certificate)."""
    import ultralytics.engine.trainer as trainer_module
    from common import REPORTS
    from train_ultralytics_common import environment
    cert = REPORTS / 'phase1_amp_certificate.json'
    if cert.is_file() and read_json(cert).get('environment') == environment() and read_json(cert).get('amp_enabled') is True:
        trainer_module.check_amp = lambda _: True


def settings(arch, recipe, seed, stage):
    spec = STAGES[stage]
    return dict(ULTRA_COMMON, **ULTRA[arch], lr0=lr(arch, recipe, stage), lrf=0.05 if stage == 'C' else 0.01,
                epochs=spec['epochs'], patience=spec['patience'], warmup_epochs=spec['warmup_epochs'], seed=seed)


def main():
    import torch
    from ultralytics import RTDETR, YOLO
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arch', choices=['yolo26s', 'rtdetr'], required=True)
    p.add_argument('--recipe', choices=['R1', 'R2'], required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--stage', choices=list(STAGES), required=True)
    p.add_argument('--chain-seed', type=int)
    p.add_argument('--pilot', type=int, help='photos for a 1-epoch speed/VRAM check (no checkpoint kept)')
    a = p.parse_args()
    cls = RTDETR if a.arch == 'rtdetr' else YOLO
    patch_amp()
    cfg = settings(a.arch, a.recipe, a.seed, a.stage)
    if a.pilot:
        return pilot(a, cls, cfg)
    run = run_dir(a.arch, a.recipe, a.seed, a.stage)
    if (run / 'completed.json').exists():
        print('Already completed:', run)
        return
    start = start_weights(a.arch, a.recipe, a.seed, a.stage, a.chain_seed)
    if not Path(start).exists():
        raise SystemExit(f'start checkpoint missing: {start}')
    last = run / 'weights/last.pt'
    status = run.parent / f'{a.stage}_status.json'
    cb = lambda t: write_json(status, dict(updated_utc=datetime.now(timezone.utc).isoformat(), epoch=t.epoch + 1,  # noqa: E731
                                           epochs=cfg['epochs'], metrics={k: float(v) for k, v in t.metrics.items()},
                                           vram_gb=torch.cuda.max_memory_reserved() / 1024 ** 3))
    t0 = time.time()
    if last.exists():
        model = cls(str(last))
        model.add_callback('on_fit_epoch_end', cb)
        model.train(resume=True)
    else:
        if run.exists():
            raise RuntimeError(f'{run} exists without last.pt; inspect it, it is never reset silently')
        model = cls(str(start))
        model.add_callback('on_fit_epoch_end', cb)
        model.train(data=str(data_yaml(a.stage)), device='0', project=str(run.parent), name=run.name, exist_ok=False, **cfg)
    best = run / 'weights/best.pt'
    rows = list(csv.DictReader(open(run / 'results.csv', encoding='utf-8')))
    fit = lambda r: 0.1 * float(r['metrics/mAP50(B)']) + 0.9 * float(r['metrics/mAP50-95(B)'])  # noqa: E731
    b = max(rows, key=fit)
    write_json(run / 'completed.json', dict(
        arch=a.arch, recipe=a.recipe, seed=a.seed, stage=a.stage, chain_seed=a.chain_seed, settings=cfg,
        start=str(start), start_sha256=sha(start), data_build_sha256=sha(BENCH_DATA / 'build.json'),
        train_list_sha256=sha(stage_lists(a.stage)[0]), val_list_sha256=sha(stage_lists(a.stage)[1]),
        actual_epochs=len(rows), best_epoch=int(float(b['epoch'])), best_val_select=dict(mAP50=float(b['metrics/mAP50(B)']),
                                                                                         mAP50_95=float(b['metrics/mAP50-95(B)'])),
        logged_train_hours=float(rows[-1]['time']) / 3600, wall_hours_this_process=(time.time() - t0) / 3600,
        best_sha256=sha(best), peak_train_vram_gb=torch.cuda.max_memory_reserved() / 1024 ** 3,
        torch=torch.__version__, completed_utc=datetime.now(timezone.utc).isoformat()))


def pilot(a, cls, cfg):
    import torch
    out = RUNS / 'pilot'
    out.mkdir(parents=True, exist_ok=True)
    train_list = stage_lists('C')[0].read_text(encoding='utf-8').split()
    sub = out / f'pilot_train_{a.pilot}.txt'
    step = max(1, len(train_list) // a.pilot)
    sub.write_text('\n'.join(train_list[::step][:a.pilot]) + '\n', encoding='utf-8')
    yaml_ = out / f'pilot_{a.pilot}.yaml'
    yaml_.write_text(f'path: "{out.as_posix()}"\ntrain: {sub.name}\nval: {sub.name}\nnames:\n  0: acne\n', encoding='utf-8')
    model = cls(str(start_weights(a.arch, a.recipe, a.seed, 'A')))
    stamps = []
    model.add_callback('on_train_batch_end', lambda t: stamps.append(time.perf_counter()))
    t0 = time.time()
    model.train(data=str(yaml_), device='0', project=str(out), name=f'{a.arch}', exist_ok=True,
                **dict(cfg, epochs=1, val=False, plots=False, warmup_epochs=0))
    sec = time.time() - t0
    import numpy as np
    per_batch = float(np.median(np.diff(stamps[5:]))) if len(stamps) > 8 else float('nan')
    res = dict(arch=a.arch, photos=a.pilot, batch=cfg['batch'], seconds_total=sec, seconds_per_batch=per_batch,
               seconds_per_photo=per_batch / cfg['batch'], peak_reserved_gb=torch.cuda.max_memory_reserved() / 1024 ** 3)
    write_json(out / f'{a.arch}.json', res)
    print(res)


if __name__ == '__main__':
    main()
