"""PL1 CPU check: the I/O prefetch returns bitwise-identical training samples. Two fresh arm-B datasets (same Ultralytics buffer
state), same sampler seed and per-item RNG seeds; first 120 items of epoch 1 (mixed full/tile/shift) compared tensor by tensor.
  python -m scripts.c2_b0_context_ab_v1.qa_prefetch"""
import random
import time as _t
import numpy as np
import torch
from .qa_cpu import build, same
from .trainer import ManifestTileAwareDataset, RecordingParentSampler, arm_paths
from . import prefetch
from .common import *


def run(use_prefetch, n=120):
    rows = read_jsonl(arm_paths('B')['manifest'])
    cfg, ds = build('B')
    new = ManifestTileAwareDataset(ds, cfg, {r['id']: r['kind'] for r in rows})
    sampler = RecordingParentSampler(ds.im_files, rows, torch.Generator().manual_seed(42))
    if use_prefetch:
        new.prefetcher = prefetch.Prefetcher(ds.im_files, sampler, ds.cv2_flag)
        prefetch.install(new.prefetcher)
    else:
        prefetch.ACTIVE['p'] = None
    order = list(iter(sampler))[:n]
    random.seed(7)
    np.random.seed(7)
    torch.manual_seed(7)
    t = _t.monotonic()
    out = [new[i] for i in order]
    return out, _t.monotonic()-t, (new.prefetcher.stats() if use_prefetch else None), order


def main():
    with session('cpu', 'qa_prefetch'):
        a, ta, _, oa = run(False)
        b, tb, st, ob = run(True)
        eq = sum(same(x, y) for x, y in zip(a, b))
        res = dict(at=now(), items=len(a), identical=eq, same_order=oa == ob, seconds_without=ta, seconds_with=tb, prefetch_stats=st,
                   shift_items=sum(Path(x['im_file']).stem.startswith('shift_') for x in a),
                   status='PASS' if eq == len(a) and oa == ob else 'FAIL')
        write_json(RF/'qa_prefetch.json', res)
        print(res, flush=True)


if __name__ == '__main__':
    main()
