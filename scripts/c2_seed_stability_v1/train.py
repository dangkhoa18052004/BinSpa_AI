"""S-06 dry-run (<=50 updates) and S-07/S-08 main run per training seed. Loop copied from scripts/ft2_shifted_context_v1/train.py; differences:
SeedEngine(seed) (B0 init + RNG reseed; seed-specific checkpoint hashes/run id), seed-specific schedule configs/c2_seed_stability_v1/seed{s}/sample_order.jsonl,
seed-specific folders runs/c2_seed_stability_v1/seed{s}/{dryrun,train} and reports/c2_seed_stability_v1/seed{s}. 60 epochs / 5,700 updates, EMA60 primary.

  python -m scripts.c2_seed_stability_v1.train --seed 43 --dryrun 50
  python -m scripts.c2_seed_stability_v1.train --seed 43 [--resume]
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import gc
import json
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import psutil
import torch
from .common import *
from scripts.nb1_parent_context_v1.data import Inputs
from .engine import SeedEngine, export


def bn_counter(model):
    return int(sum(int(m.num_batches_tracked) for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)))


def run(seed, dry=0, resume=False):
    quiet_ultralytics()
    torch.set_num_threads(6)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    assert seed in SEEDS_NEW
    folder = US(seed)/('dryrun' if dry else 'train')
    folder.mkdir(parents=True, exist_ok=True)
    order = read_jsonl(CS(seed)/'sample_order.jsonl')
    pool = read_jsonl(CF/'pool_manifest.jsonl')
    sl = read_json(RF/'schedule_lock.json')
    assert sl['status'] == 'PASS' and sha(CS(seed)/'sample_order.jsonl') == sl['schedules'][str(seed)]['sha256'] == read_json(RF/'protocol_lock.json')['schedules'][str(seed)]
    assert sha(CF/'pool_manifest.jsonl') == POOL_SHA == read_json(RF/'protocol_lock.json')['pool_sha256']
    assert read_json(RS(seed)/'training_checks.json')['status'] == 'PASS' and read_json(RS(seed)/'step0_reproduction.json')['status'] == 'PASS'
    if not dry:
        assert_locked()
    mp = folder/'run_manifest.json'
    if mp.exists() and not dry:
        old = read_json(mp)
        if old['status'] == 'COMPLETE':
            print('already COMPLETE')
            return
        assert resume and (folder/'last.pt').exists(), 'interrupted run: inspect then use --resume; never restart silently'
    else:
        assert not resume
        if dry:
            assert not (RS(seed)/'dryrun.json').exists(), 'dry-run already done'
    manifest = dict(at=now(), status='RUNNING', kind='dryrun' if dry else 'main', pid=os.getpid(), create_time=psutil.Process().create_time(), seed=seed, run=f'{VERSION}_seed{seed}', init=str(B0),
                    init_sha256=B0_SHA, protocol_sha256=sha(CF/'protocol.json') if (CF/'protocol.json').exists() else None, order_sha256=sha(CS(seed)/'sample_order.jsonl'),
                    pool_sha256=sha(CF/'pool_manifest.jsonl'), resume=resume, target_updates=dry or UPDATES, resumes=(read_json(mp).get('resumes', 0)+1 if resume else 0))
    write_json(mp, manifest)
    tid = 'S-06' if dry else {43: 'S-07', 44: 'S-08'}[seed]
    task(tid, 'IN_PROGRESS', str(folder))
    pool_exec = ThreadPoolExecutor(1)
    try:
        with session('gpu', f"{tid}_seed{seed}_{'dryrun' if dry else 'train'}") as deadline:
            t0 = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            eng = SeedEngine(seed)   # always fresh B0 + RNG reseeded with the training seed
            write_json(folder/'init_report.json', dict(init=eng.init_report, effective=eng.effective()))
            position = 0
            if resume:
                position, _ = eng.restore(folder/'last.pt')
                rows = read_jsonl(folder/'trace.jsonl') if (folder/'trace.jsonl').exists() else []
                extra = [r for r in rows if r['step'] > eng.steps]
                if extra:
                    jsonl(folder/f'uncheckpointed_before_resume_{eng.steps}.jsonl', extra)
                    jsonl(folder/'trace.jsonl', [r for r in rows if r['step'] <= eng.steps])
                assert position == eng.steps*8
            inputs = Inputs(pool, order, limit_GiB=CACHE_GiB)
            tw = time.monotonic()
            inputs.cache.warm([o['view_id'] for o in order])
            warm_s = time.monotonic()-tw
            assert len(inputs.cache.data) == len({o['view_id'] for o in order}), 'cache does not hold every scheduled view'
            target = dry or UPDATES
            if not dry and eng.steps == 0:
                eng.save(folder/'last.pt', 0)

            def prep(k):
                e = order[8*k:8*k+8]
                return e, [inputs.cpu_batch(e[i:i+2]) for i in range(0, 8, 2)]
            fut = pool_exec.submit(prep, eng.steps) if eng.steps < target else None
            data_wait = 0.
            epoch_rows = []
            while eng.steps < target:
                if time.monotonic() > deadline-180:
                    if not dry:
                        eng.save(folder/'last.pt', eng.steps*8)
                    raise TimeoutError('INCOMPLETE_RESOURCE (last.pt saved at optimizer boundary)')
                k = eng.steps
                tw = time.monotonic()
                entries, cpu = fut.result()
                data_wait += time.monotonic()-tw
                fut = pool_exec.submit(prep, k+1) if k+1 < target else None
                batches = [inputs.to_device(c)[0] for c in cpu]
                flags = [f for c in cpu for f in [i['flags'] for i in c]]
                tel = eng.window(batches)
                assert eng.steps == k+1
                row = dict(epoch=entries[0]['epoch'], position=entries[0]['position'], parents=[o['parent_id'] for o in entries], views=[o['view_id'] for o in entries],
                           affine=[f['affine'] for f in flags], flips=sum(f['flip'] for f in flags), BN_counter=bn_counter(eng.model), EMA_updates=eng.ema.updates,
                           o2m=eng.criterion.o2m, wall_s=time.monotonic()-t0, retries_total=eng.retries, **tel)
                with (folder/'trace.jsonl').open('a', encoding='utf8') as f:
                    f.write(json.dumps(row)+'\n')
                epoch_rows.append(row)
                if not dry and eng.steps % PER_EPOCH == 0:
                    eng.end_epoch()
                    e = eng.epoch
                    eng.save(folder/'last.pt', eng.steps*8)
                    if e in (20, 40, 60):
                        eng.save(folder/f'checkpoint_epoch_{e:02}.pt', eng.steps*8)
                    summ = dict(epoch=e, steps=eng.steps, mean_loss_per_image=float(np.mean([r['loss_per_image'] for r in epoch_rows])), max_preclip=float(np.max([r['preclip_grad_norm'] for r in epoch_rows])),
                                retries=eng.retries, scale=eng.scaler.get_scale(), lr_next=eng.optimizer.param_groups[0]['lr'], o2m=eng.criterion.o2m, criterion_updates=eng.criterion.updates,
                                affine_applied=sum(a == 'applied' for r in epoch_rows for a in r['affine']), affine_fallback=sum(a == 'AFFINE_FALLBACK' for r in epoch_rows for a in r['affine']),
                                shift_inputs=sum(v.startswith('shift_') for r in epoch_rows for v in r['views']),
                                GT=sum(r['GT'] for r in epoch_rows), wall_s=time.monotonic()-t0, data_wait_s=data_wait, peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30, at=now())
                    with (folder/'epochs.jsonl').open('a', encoding='utf8') as f:
                        f.write(json.dumps(summ)+'\n')
                    write_json(folder/'progress.json', dict(status='RUNNING', **summ))
                    storage()
                    print('EPOCH', e, '/60', f"loss {summ['mean_loss_per_image']:.3f}", f"retries {eng.retries}", f"{summ['wall_s']:.0f}s", flush=True)
                    epoch_rows = []
                elif not dry and eng.steps % 25 == 0:
                    eng.save(folder/'last.pt', eng.steps*8)
            wall = time.monotonic()-t0
            if dry:
                rows = read_jsonl(folder/'trace.jsonl')
                ws = [rows[i]['wall_s']-rows[i-1]['wall_s'] for i in range(1, len(rows))]
                res = dict(at=now(), status='PASS', updates=eng.steps, inputs=8*eng.steps, attempts=eng.attempted_windows, retries=eng.retries, wall_s=wall, cache_warm_s=warm_s, data_wait_s=data_wait,
                           s_per_update=(wall-warm_s)/eng.steps, median_s_per_update_after_first=float(np.median(ws[1:])) if len(ws) > 1 else None,
                           peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30, RAM_used_GiB=psutil.Process().memory_info().rss/2**30, cache_GiB=inputs.cache.bytes/2**30,
                           cache_views=len(inputs.cache.data), RAM_available_after_GiB=psutil.virtual_memory().available/2**30,
                           losses_finite=all(np.isfinite(r['loss_sum']) for r in rows), grad_finite=all(np.isfinite(r['preclip_grad_norm']) for r in rows), max_GT_window=max(r['GT'] for r in rows),
                           first_loss=rows[0]['loss_per_image'], last10_loss=float(np.mean([r['loss_per_image'] for r in rows[-10:]])), max_preclip=max(r['preclip_grad_norm'] for r in rows),
                           affine=dict(applied=sum(a == 'applied' for r in rows for a in r['affine']), fallback=sum(a == 'AFFINE_FALLBACK' for r in rows for a in r['affine'])),
                           view_kinds=dict(full=sum(v.startswith('full') for r in rows for v in r['views']), old_tile=sum(v.startswith('tile') for r in rows for v in r['views']),
                                           shift=sum(v.startswith('shift_') for r in rows for v in r['views'])),
                           BN_counter=bn_counter(eng.model), state_finite=all(torch.isfinite(p).all().item() for p in eng.model.parameters()),
                           EMA_finite=all(torch.isfinite(p).all().item() for p in eng.ema.ema.parameters()), EMA_updates=eng.ema.updates, steps=eng.steps,
                           gpu_apps=command(['nvidia-smi', '--query-compute-apps=pid,process_name', '--format=csv,noheader'])['stdout'].strip(),
                           note='loss values are not used to choose LR/seed/anything; dry-run weights deleted, never a main initialization')
                res['seed'] = seed
                write_json(RS(seed)/'dryrun.json', res)
                print('DRYRUN', res, flush=True)
            else:
                assert eng.steps == UPDATES and eng.epoch == EPOCHS and eng.criterion.updates == EPOCHS and eng.ema.updates == UPDATES
                export(eng.ema.ema, folder/'final_EMA.pt', EPOCHS)
                export(eng.model, folder/'final_live.pt', EPOCHS)
                manifest.update(status='COMPLETE', updates=eng.steps, epochs=eng.epoch, criterion_updates=eng.criterion.updates, EMA_updates=eng.ema.updates, retries=eng.retries,
                                attempted_windows=eng.attempted_windows, session_seconds=wall, data_wait_s=data_wait, peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
                                checkpoints={p.name: sha(p) for p in folder.glob('*.pt')}, BN_counter=bn_counter(eng.model))
                task(tid, 'DONE', f'seed {seed}: {eng.steps} successful updates, 60 epochs, criterion {eng.criterion.updates}, EMA {eng.ema.updates}, retries {eng.retries}; final_EMA.pt primary')
    except BaseException:
        manifest.update(status='INTERRUPTED', exception=traceback.format_exc()[-3000:])
        raise
    finally:
        pool_exec.shutdown(wait=False, cancel_futures=True)
        if manifest['status'] == 'RUNNING':
            manifest['status'] = 'COMPLETE' if dry else 'INTERRUPTED'
        manifest['updated_at'] = now()
        write_json(mp, manifest)
    if dry:
        for f in folder.glob('*.pt'):
            f.unlink()
        gc.collect()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--dryrun', type=int, default=0)
    ap.add_argument('--resume', action='store_true')
    a = ap.parse_args()
    assert a.dryrun <= 50
    run(a.seed, a.dryrun, a.resume)
