"""--stage stage1 | arm_B. --qa: short GPU checks only (no reusable weights). Resume continues the same run from last.pt."""
import argparse
import subprocess
import traceback
import numpy as np
import torch
from .common import *
from .engine import StageEngine, cpu, tensor_hash
from scripts.c3_s1t1_seed_stability_v1.preflight import warm, finite_state


def gpu_free():
    apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,process_name', '--format=csv,noheader'], text=True).strip()
    assert not apps, f'other GPU compute apps present: {apps}'


def qa():
    out = {}
    with session('qa', 'GPU'):
        hist = [json.loads(l) for _, l in zip(range(3), A_STEPS.open(encoding='utf8'))]
        e = StageEngine('arm_B')                       # COCO init: must replay C3's own first calls
        rows = [e.window() for _ in range(3)]
        out['C3_replay'] = dict(loss_abs_diff=[abs(a['loss']-b['loss']) for a, b in zip(rows, hist)], same_order=all(a['order'] == b['order'] for a, b in zip(rows, hist)),
                                same_exposure=all(a['exposure'] == b['exposure'] for a, b in zip(rows, hist)), same_lr=all(a['lr'] == b['lr'] for a, b in zip(rows, hist)))
        c = out['C3_replay']; assert c['loss_abs_diff'][0] <= 1e-5 and c['same_order'] and c['same_exposure'] and c['same_lr'], c
        del e, rows; torch.cuda.empty_cache()
        e = StageEngine('stage1'); rows = [e.window() for _ in range(60)]; sec = float(np.median([r['seconds'] for r in rows[10:]]))
        assert all(set(x['classes']) <= {0} for r in rows for x in r['exposure'])
        p = UF/'qa/stage1_boundary.pt'; e.save(p); a = e.window(); e.restore(p); b = e.window()
        out['stage1'] = dict(median_window_seconds=sec, first_losses=[r['loss'] for r in rows[:5]], last_losses=[r['loss'] for r in rows[-5:]], resume_next_loss_diff=abs(a['loss']-b['loss']),
                             projected_hours=sec*e.config['optimizer_calls']/3600, peak_reserved_GB=torch.cuda.max_memory_reserved()/2**30)
        assert out['stage1']['resume_next_loss_diff'] <= 1e-4
        tmp = UF/'qa/transfer_test.pt'; torch.save(dict(stage='stage1', weights_kind='EMA', model=cpu(e.ema.module.state_dict())), tmp)
        del e; torch.cuda.empty_cache()
        e = StageEngine('arm_B', init_from=tmp); r = e.window(); out['transfer'] = dict(e.transfer, first_loss=r['loss'])
        p.unlink(); tmp.unlink()
    out.update(at=now(), status='PASS'); write_json(RF/'QA_GPU.json', out); print(json.dumps(out, indent=1), flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', choices=['stage1', 'arm_B']); ap.add_argument('--qa', action='store_true'); ap.add_argument('--resume', action='store_true')
    args = ap.parse_args(); protocol_check(); gpu_free()
    if args.qa: return qa()
    assert read_json(RF/'QA_GPU.json')['status'] == 'PASS'
    stage = args.stage; out = RF/stage; run = UF/stage/'train'; run.mkdir(parents=True, exist_ok=True); path = out/'training_summary.json'
    prior = read_json(path) if path.exists() else None
    assert bool(prior) == args.resume, 'existing run: use --resume; new run: do not'
    assert not prior or prior['status'] != 'COMPLETE'
    init = None
    if stage == 'arm_B':
        s1 = read_json(RF/'stage1/training_summary.json'); assert s1['status'] == 'COMPLETE'; init = ROOT/s1['checkpoint']; assert sha(init) == s1['checkpoint_sha256']
    n = 0 if not prior else len(prior['sessions']); steps = run/'steps.jsonl'
    summ = prior or dict(at=now(), arm='B' if stage == 'arm_B' else 'stage1', sessions=[], protocol_sha256=sha(CF/'PROTOCOL.json'))
    summ.update(status='RUNNING', pid=os.getpid()); summ.pop('error', None); summ['sessions'].append(dict(at=now(), resume=args.resume)); write_json(path, summ)
    try:
        with session(f'train_{stage}_{n}', 'GPU') as check:
            e = StageEngine(stage, init_from=None if args.resume else init, pretrained=not args.resume)
            if args.resume:
                e.restore(run/'last.pt'); rows = [json.loads(l) for l in steps.open(encoding='utf8')]; jsonl(steps, [r for r in rows if r['calls'] <= e.calls])
            else: summ.update(init=e.transfer or 'COCO init identical to C3')
            total, per = len(e.order), e.config['inputs_per_epoch']; write_json(path, summ)
            if stage == 'arm_B': summ['cache'] = warm(e)
            ep = []; t = time.perf_counter()
            while e.position < total:
                check(margin=600); r = e.window(); ep.append(r)
                with steps.open('a', encoding='utf8') as f: f.write(json.dumps(r, allow_nan=False)+'\n')
                end = e.position % per == 0
                if e.calls >= 50 and (e.calls % 100 == 0 or end): e.save(run/'last.pt'); summ['last_saved_call'] = e.calls
                if e.calls % 20 == 0 or end:
                    summ.update(calls=e.calls, total_calls=total//8, epoch=round(e.position/per, 2), loss=r['loss'], AMP_skips=e.skips, updated=now(),
                                eta_hours=(total//8-e.calls)*float(np.median([x['seconds'] for x in ep[-50:]]))/3600); write_json(path, summ)
                if end:
                    print('EPOCH', stage, e.position//per, 'loss', round(float(np.mean([x['loss'] for x in ep])), 3), 'sec/call', round(float(np.mean([x['seconds'] for x in ep])), 2), flush=True); ep = []
            assert e.calls == total//8 == e.ema.updates == e.successful+e.skips
            finite_state(e.model.state_dict()); finite_state(e.ema.module.state_dict())
            ck = run/'final_EMA.pt'
            torch.save(dict(kind=VERSION, stage=stage, arm=summ['arm'], model=cpu(e.ema.module.state_dict()), weights_kind='EMA', epoch=e.config['epochs'], seed=SEED, num_classes=8,
                            canonical_classes=LABELS if stage == 'arm_B' else ['acne (ACNE04, untyped) at index 0'], optimizer_calls=e.calls), run/'final_EMA.tmp'); (run/'final_EMA.tmp').replace(ck)
            summ.update(status='COMPLETE', calls=e.calls, successful=e.successful, AMP_skips=e.skips, checkpoint=ck.relative_to(ROOT).as_posix(), checkpoint_sha256=sha(ck))
            if stage == 'arm_B':
                hist = [json.loads(l) for l in A_STEPS.open(encoding='utf8')]; mine = [json.loads(l) for l in steps.open(encoding='utf8')]
                ok = len(hist) == len(mine) and all(a[k] == b[k] for a, b in zip(mine, hist) for k in ('order', 'exposure', 'augmentation', 'lr'))
                summ['same_inputs_and_lr_as_C3_all_calls'] = ok; assert ok, 'stage 2 schedule differs from C3'
    except BaseException as ex:
        summ.update(status='INTERRUPTED', error=repr(ex), traceback=traceback.format_exc()); raise
    finally:
        summ['sessions'][-1].update(finished_at=now(), status=summ['status']); write_json(path, summ); print('TRAIN_RESULT', stage, summ['status'], flush=True)


if __name__ == '__main__':
    main()
