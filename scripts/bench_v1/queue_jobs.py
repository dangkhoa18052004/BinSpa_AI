"""Ordered job list of the benchmark (plan section 8). run_queue.py reloads this file before every job, so jobs can
be appended while the queue runs. A job is done when its `done` file exists.

Milestones (each one leaves a reportable result if time runs out):
  M1  seed 42, recipe R1: YOLO26s, RT-DETR-L, Faster R-CNN, stages A -> B -> C
  M2  shared crop pool from the M1 detectors; EfficientNet-B0 and ConvNeXt-Tiny, R1 and R2 seed 42, recipe choice
      (locked), chosen recipe seeds 43 and 44
  M3  seed 42, recipe R2 detector chains
  M4  detector recipe choice on val_select (locked), then seeds 43 and 44: stage C only, from the seed-42 B checkpoint
      of the chosen recipe
  M5  pipelines (pipe_cache.py GPU, pipe_policy.py CPU, pipe_report.py): 3 detectors x 2 classifiers x 3 seeds
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common_bench import ARCHS, ROOT, RUNS, SEEDS_EXTRA, read_json, run_dir  # noqa: E402

PY = str(ROOT / 'venv/Scripts/python.exe')
S = ROOT / 'scripts/bench_v1'
CLS = ('effnet', 'convnext')


def det_job(arch, recipe, seed, stage, chain_seed=None):
    script = 'train_frcnn.py' if arch == 'frcnn' else 'train_ultra.py'
    cmd = [PY, '-u', str(S / script)] + ([] if arch == 'frcnn' else ['--arch', arch])
    cmd += ['--recipe', recipe, '--seed', str(seed), '--stage', stage]
    if chain_seed:
        cmd += ['--chain-seed', str(chain_seed)]
    return dict(name=f'{arch}_{recipe}_s{seed}_{stage}', cmd=cmd, done=run_dir(arch, recipe, seed, stage) / 'completed.json')


def cls_job(arch, recipe, seed):
    name = f'bench_v1_cls_{arch}_{recipe}_s{seed}'
    return dict(name=name, cmd=[PY, '-u', str(ROOT / 'scripts/train_v2/train_classifier.py'), '--config',
                                f'configs/bench_v1/cls_{arch}_{recipe}_s{seed}.yaml'],
                done=ROOT / 'runs/selfie_v1' / name / 'completed.json')


def jobs():
    out = [det_job(arch, 'R1', 42, stage) for arch in ARCHS for stage in ('A', 'B', 'C')]
    # M2 classifiers
    out.append(dict(name='build_crop_pool', cmd=[PY, '-u', str(S / 'build_crop_pool.py')],
                    done=ROOT / 'datasets/selfie_v1/crops_bench_v1/build.json'))
    out += [cls_job(arch, recipe, 42) for recipe in ('R1', 'R2') for arch in CLS]
    csel = RUNS / 'cls_recipe_selection.json'
    out.append(dict(name='select_cls_recipe', cmd=[PY, '-u', str(S / 'select_cls_recipe.py')], done=csel))
    if csel.exists():
        chosen = read_json(csel)['chosen']
        out += [cls_job(arch, chosen[arch], seed) for seed in SEEDS_EXTRA for arch in CLS]
    # M3 detector R2 chains
    out += [det_job(arch, 'R2', 42, stage) for arch in ARCHS for stage in ('A', 'B', 'C')]
    # M4 detector recipe choice and extra seeds
    sel = RUNS / 'recipe_selection.json'
    out.append(dict(name='select_recipe', cmd=[PY, '-u', str(S / 'select_recipe.py')], done=sel))
    if sel.exists():
        chosen = read_json(sel)['chosen']
        out += [det_job(arch, chosen[arch], seed, 'C', chain_seed=42) for seed in SEEDS_EXTRA for arch in ARCHS]
    # M5 pipelines: 3 detectors x 2 classifiers x 3 seeds (detector seed s with classifier seed s)
    if sel.exists() and csel.exists():
        pipe = RUNS / 'pipe'
        seeds = (42,) + tuple(SEEDS_EXTRA)
        out += [dict(name=f'pipe_cache_{arch}_s{seed}', cmd=[PY, '-u', str(S / 'pipe_cache.py'), '--arch', arch, '--seed', str(seed)],
                     done=pipe / f'cache_{arch}_s{seed}.json') for seed in seeds for arch in ARCHS]
        out += [dict(name=f'pipe_policy_{arch}_{c}_s{seed}', cmd=[PY, '-u', str(S / 'pipe_policy.py'), '--tag', f'{arch}_{c}_s{seed}'],
                     done=pipe / f'{arch}_{c}_s{seed}' / 'results.json') for seed in seeds for arch in ARCHS for c in CLS]
        out.append(dict(name='pipe_report', cmd=[PY, '-u', str(S / 'pipe_report.py')], done=ROOT / 'reports/bench_v1/summary.md'))
    return out
