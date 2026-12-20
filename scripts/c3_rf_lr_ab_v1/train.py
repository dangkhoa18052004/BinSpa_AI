"""Exactly one clean main per arm (B always; A only if A reuse fails). Fresh COCO init, final EMA60 only.

Resume only the same run from an atomic full-state checkpoint at calls>=50 (certified boundary). No quality metrics.
"""
import argparse
import os
import subprocess
import traceback
import psutil
import numpy as np
import torch
from .common import *
from .engine import ArmEngine, cpu
from scripts.c3_s1t1_seed_stability_v1.preflight import warm, finite_state


def prerequisites(arm):
    protocol_check()
    assert read_json(RF/'QA_GPU.json')['status'] == 'PASS', 'QA not passed'
    dec = read_json(RF/'A_DECISION.json')
    if arm == 'A':
        assert dec['A'] == 'RERUN', 'A is reused; no A main allowed'
    else:
        assert dec['A'] in ('REUSE', 'RERUN')
        if dec['A'] == 'RERUN': assert read_json(RF/'arm_A/training_summary.json')['status'] == 'COMPLETE'
    return dec


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--arm', choices=['A', 'B'], required=True); ap.add_argument('--resume', action='store_true'); args = ap.parse_args()
    prerequisites(args.arm)
    out = RF/f'arm_{args.arm}'; run = UF/f'arm_{args.arm}/train'; out.mkdir(parents=True, exist_ok=True); run.mkdir(parents=True, exist_ok=True)
    path = out/'training_summary.json'; prior = read_json(path) if path.exists() else None
    if args.resume:
        assert prior and prior['status'] in ('INTERRUPTED', 'RUNNING') and (run/'last.pt').exists()
        try: alive = psutil.pid_exists(prior['pid']) and abs(psutil.Process(prior['pid']).create_time()-prior['process_created']) < .1
        except psutil.NoSuchProcess: alive = False
        assert not alive
    else:
        assert prior is None, 'no second clean main allowed'
    assert not (UF/'gpu_owner.json').exists()
    apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,process_name', '--format=csv,noheader'], text=True).strip()
    assert not apps, f'other GPU compute apps present: {apps}'
    owner = dict(pid=os.getpid(), process_created=psutil.Process().create_time(), arm=args.arm, at=now())
    with (UF/'gpu_owner.json').open('x', encoding='utf8') as f: json.dump(owner, f)
    session_index = 0 if not prior else len(prior['sessions']); steps = run/'steps.jsonl'
    summary = dict(at=now(), status='INITIALIZING', main_started=False, arm=args.arm, seed=2026, pid=os.getpid(), process_created=owner['process_created'],
                   planned_epochs=60, planned_calls=TOTAL_CALLS, clean_main_runs=1, sessions=[] if not prior else prior['sessions'],
                   protocol_sha256=sha(CF/'PROTOCOL.json'), config_sha256=sha(CF/f'arm_{args.arm}/effective_config.json'))
    summary['sessions'].append(dict(at=now(), session=session_index, resume=args.resume))
    write_json(path, summary); last_save = 0
    try:
        with session(f'train_{args.arm}_session{session_index}', 'GPU') as check:
            e = ArmEngine(args.arm, pretrained=not args.resume)
            if args.resume:
                e.restore(run/'last.pt'); assert e.position % 8 == 0 and e.calls >= 50, 'boundary before 50 not certified'
                # Drop log rows beyond the restored boundary (kept in a separate replay file, never deleted).
                rows = [json.loads(l) for l in steps.open(encoding='utf8')] if steps.exists() else []
                keep = [r for r in rows if r['calls'] <= e.calls]; replay = [r for r in rows if r['calls'] > e.calls]
                if replay: jsonl(run/f'steps_replayed_session{session_index:02d}.jsonl', replay)
                jsonl(steps, keep)
                summary['sessions'][-1]['resumed_at_calls'] = e.calls
            else:
                assert e.position == e.calls == e.successful == e.skips == e.ema.updates == 0 and len(e.optimizer.state) == 0
                write_json(out/'initialization_report.json', dict(at=now(), arm=args.arm, clean_COCO_init=True, init_sha256=sha(INIT),
                    load_report=e.adapter.load_report, lr_groups=[g['lr'] for g in e.optimizer.param_groups], no_QA_or_project_weights=True))
            cache = warm(e); summary.update(status='RUNNING', main_started=True, cache=cache); write_json(path, summary)
            t = time.perf_counter(); epoch_rows = []
            while e.position < TOTAL_INPUTS:
                check(margin=1800)
                r = e.window(); epoch_rows.append(r)
                with steps.open('a', encoding='utf8') as f: f.write(json.dumps(r, allow_nan=False)+'\n')
                if e.calls >= 50 and (e.calls % 25 == 0 or e.position % INPUTS_PER_EPOCH == 0):
                    e.save(run/'last.pt'); last_save = e.calls
                if e.calls % 10 == 0:
                    summary.update(calls=e.calls, position=e.position, completed_epochs=e.position//INPUTS_PER_EPOCH, successful_updates=e.successful, AMP_skips=e.skips,
                                   EMA_updates=e.ema.updates, last_loss=r['loss'], last_window_seconds=r['seconds'], session_seconds=time.perf_counter()-t,
                                   peak_reserved_bytes=torch.cuda.max_memory_reserved(), last_atomic_calls=last_save)
                    write_json(path, summary)
                    print('TRAIN', args.arm, 'calls', e.calls, 'epoch', round(e.position/INPUTS_PER_EPOCH, 3), 'loss', round(r['loss'], 4), 'sec', round(r['seconds'], 3), 'skips', e.skips, flush=True)
                if e.position % INPUTS_PER_EPOCH == 0:
                    row = dict(epoch=e.position//INPUTS_PER_EPOCH, position=e.position, calls=e.calls, successful=e.successful, AMP_skips=e.skips, EMA_updates=e.ema.updates,
                               mean_loss=float(np.mean([v['loss'] for v in epoch_rows])), mean_window_seconds=float(np.mean([v['seconds'] for v in epoch_rows])),
                               elapsed_seconds=time.perf_counter()-t, lr=r['lr'], peak_reserved_bytes=torch.cuda.max_memory_reserved(), session=session_index)
                    with (run/'epochs.jsonl').open('a', encoding='utf8') as f: f.write(json.dumps(row, allow_nan=False)+'\n')
                    epoch_rows = []; print('EPOCH', args.arm, row['epoch'], 'COMPLETE', flush=True)
            assert e.calls == TOTAL_CALLS and e.position == TOTAL_INPUTS and e.ema.updates == TOTAL_CALLS and e.successful+e.skips == TOTAL_CALLS
            finite_state(e.model.state_dict()); finite_state(e.ema.module.state_dict()); finite_state(e.optimizer.state_dict())
            final = dict(kind=VERSION, arm=args.arm, model=cpu(e.ema.module.state_dict()), weights_kind='EMA', epoch=60, seed=2026, num_classes=8, canonical_classes=LABELS,
                         protocol_sha256=sha(CF/'PROTOCOL.json'), optimizer_calls=e.calls, successful_updates=e.successful, AMP_skips=e.skips, EMA_updates=e.ema.updates,
                         lr_groups=[g['lr'] for g in e.optimizer.param_groups])
            torch.save(final, run/'final_EMA.tmp'); (run/'final_EMA.tmp').replace(run/'final_EMA.pt')
            ck = torch.load(run/'final_EMA.pt', map_location='cpu', weights_only=False)
            assert all(torch.equal(v.cpu(), ck['model'][k]) for k, v in e.ema.module.state_dict().items())
            e.save(run/'last.pt')
            summary.update(status='COMPLETE', completed_epochs=60, position=e.position, calls=e.calls, successful_updates=e.successful, AMP_skips=e.skips,
                           EMA_updates=e.ema.updates, checkpoint=(run/'final_EMA.pt').relative_to(ROOT).as_posix(), checkpoint_sha256=sha(run/'final_EMA.pt'),
                           checkpoint_reload='EXACT_STATE', finite_live_EMA_AdamW=True, quality_metrics_used=False)
    except BaseException as ex:
        summary.update(status='RESOURCE_STOP' if 'RESOURCE' in str(ex) else 'INTERRUPTED', error=repr(ex), traceback=traceback.format_exc(), last_atomic_calls=last_save)
        raise
    finally:
        s = summary['sessions'][-1]; s.update(status=summary['status'], finished_at=now())
        summary.update(finished_at=now(), disk=storage())
        write_json(path, summary)
        (UF/'gpu_owner.json').rename(UF/f'gpu_owner_completed_train{args.arm}_s{session_index}_{os.getpid()}.json')
        print('TRAIN_RESULT', args.arm, summary['status'], flush=True)


if __name__ == '__main__':
    main()
