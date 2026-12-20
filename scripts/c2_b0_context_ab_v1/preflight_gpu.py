"""GPU preflight (technical only; no val metric is computed or read):
  P1 dry run D1 = B42 uninterrupted, stop after epoch 2 (fp32 snapshots at 1, 2), step0 export
  P2 step0: step0 live weights == B0 EMA for every tensor; P0 inference of the step0 model == B0 raw cache on val 6/7/8
  P3 dry run D2 = B42 stop after epoch 1 -> resume -> stop after epoch 2 (snapshots at 1, 2)
  P4 [only if D1 vs D2 at epoch 1 is not bitwise equal] D3 = B42 uninterrupted to epoch 2 (nondeterminism scale at epoch 2)
  P5 checks: counts (microbatches, inputs, steps, EMA updates, LR, o2m), sample order/digests D1 vs D2, resume weights,
     checkpoint reload (last.pt EMA == in-memory EMA fp16) + inference after reload (repeat identical), timing/VRAM/disk.
Each dry run is a separate process (python -m ...trainer --mode dry). Dry weights are never used by main.
  python -m scripts.c2_b0_context_ab_v1.preflight_gpu [--stage all|checks]"""
import argparse
import subprocess
import sys
import numpy as np
import torch
from .common import *

DRY = UF/'dryrun'
PY = sys.executable


def run(args):
    t = time.monotonic()
    r = subprocess.run([PY, '-m', 'scripts.c2_b0_context_ab_v1.trainer']+args, cwd=ROOT, capture_output=True, text=True, encoding='utf-8', errors='replace')
    (DRY/'logs').mkdir(parents=True, exist_ok=True)
    tag = '_'.join(a.strip('-') for a in args if not a.startswith('--mode'))[:80]
    (DRY/'logs'/f'{tag}.log').write_text(r.stdout+'\n----STDERR----\n'+r.stderr, encoding='utf-8')
    assert 'RUN STATE' in r.stdout, f'dry run crashed: {args}\n{r.stderr[-3000:]}'
    return dict(args=args, exit=r.returncode, seconds=time.monotonic()-t, state=r.stdout.split('RUN STATE')[-1].strip()[:80])


def sd(path, key):
    return {k: v.float() for k, v in torch.load(path, map_location='cpu', weights_only=False)[key].state_dict().items() if v.is_floating_point()}


def maxdiff(a, b):
    assert a.keys() == b.keys()
    return max(float((a[k]-b[k]).abs().max()) for k in a)


def step0_check(d1):
    from scripts.post_pilot_inference_audit_v1.engine import PassPredictor, flatten, unpack, load_image
    s0 = sd(d1/'step0_model.pt', 'model')
    b0 = sd(B0, 'ema')
    weights = dict(tensors=len(s0), b0_tensors=len(b0), max_abs_diff=maxdiff(s0, b0), equal=all(torch.equal(s0[k], b0[k]) for k in s0))
    coco = read_json(VAL)
    ims = {i['id']: i for i in coco['images']}
    out = {}
    t = time.monotonic()
    with gpu_lock('preflight_step0'), session('gpu', 'preflight_step0_inference'):
        pred = PassPredictor(d1/'step0_model.pt')
        for iid in (6, 7, 8):
            ps = flatten(pred.predict_image(load_image(ims[iid]), iid, include_detail=False)[0])
            z = np.load(B0_RAW/f'{iid}.npz')
            ref = unpack(z)[:int(z['n0_pred'])]
            key = lambda p: (p['class_id'], p['detector_score'], tuple(p['bbox_xyxy']), p['tile_id'])
            out[iid] = dict(n=len(ps), n_ref=len(ref), exact=[key(p) for p in ps] == [key(p) for p in ref])
    sec = time.monotonic()-t
    return dict(weights=weights, inference_val_6_7_8=out, seconds_3_images=sec,
                status='PASS' if weights['equal'] and all(v['exact'] for v in out.values()) else 'FAIL')


def reload_check(d1):
    from scripts.post_pilot_inference_audit_v1.engine import PassPredictor, flatten, load_image
    last = torch.load(d1/'weights/last.pt', map_location='cpu', weights_only=False)
    res = torch.load(d1/'weights/resume.pt', map_location='cpu', weights_only=False)
    a = {k: v for k, v in last['ema'].state_dict().items() if v.is_floating_point()}
    b = {k: v.half() for k, v in res['ema'].state_dict().items() if v.is_floating_point()}
    ema_equal = all(torch.equal(a[k], b[k]) for k in a)
    coco = read_json(VAL)
    im = sorted(coco['images'], key=lambda i: i['id'])[0]
    with gpu_lock('preflight_reload'), session('gpu', 'preflight_reload_inference'):
        p = PassPredictor(d1/'weights/last.pt')
        r1 = flatten(p.predict_image(load_image(im), im['id'], include_detail=False)[0])
        r2 = flatten(p.predict_image(load_image(im), im['id'], include_detail=False)[0])
        del p
        torch.cuda.empty_cache()
        p2 = PassPredictor(d1/'weights/last.pt')
        r3 = flatten(p2.predict_image(load_image(im), im['id'], include_detail=False)[0])
    finite = all(bool(torch.isfinite(v).all()) for v in a.values())
    return dict(last_pt_ema_equals_resume_ema_fp16=ema_equal, last_pt_epoch=last['epoch'], last_pt_updates=last['updates'], last_pt_ema_finite=finite,
                last_pt_model_is_none=last['model'] is None, inference_after_reload=dict(image=im['id'], preds=len(r1), repeat_identical=r1 == r2, fresh_reload_identical=r1 == r3),
                status='PASS' if ema_equal and finite and r1 == r2 == r3 and len(r1) > 0 else 'FAIL')


def compare(da, db, epochs=(1, 2)):
    la, lb = read_jsonl(da/'epoch_log.jsonl'), read_jsonl(db/'epoch_log.jsonl')
    oa, ob = read_jsonl(da/'sample_order.jsonl'), read_jsonl(db/'sample_order.jsonl')
    keys = ['microbatches', 'inputs', 'optimizer_steps', 'amp_skipped_steps', 'cumulative_micro', 'pending_microbatches_at_epoch_end', 'ema_updates', 'lr',
            'e2e_o2m_after_update', 'e2e_updates']
    out = {}
    for e in epochs:
        ra = [r for r in la if r['epoch'] == e][-1]
        rb = [r for r in lb if r['epoch'] == e][-1]
        sa = [r for r in oa if r['epoch'] == e][-1]
        sb = [r for r in ob if r['epoch'] == e][-1]
        fa, fb = da/f'weights/dry_epoch{e}_fp32.pt', db/f'weights/dry_epoch{e}_fp32.pt'
        out[e] = dict(log_equal={k: ra[k] == rb[k] for k in keys}, stems_equal=sa['stems'] == sb['stems'], digests_equal=sa['batch_digests'] == sb['batch_digests'],
                      loss_mean=[ra['loss_mean'], rb['loss_mean']],
                      live_max_abs_diff=maxdiff(sd(fa, 'model'), sd(fb, 'model')), ema_max_abs_diff=maxdiff(sd(fa, 'ema'), sd(fb, 'ema')))
    return out


def sub_stage(stage):
    r = subprocess.run([PY, '-m', 'scripts.c2_b0_context_ab_v1.preflight_gpu', '--stage', stage], cwd=ROOT, capture_output=True, text=True, encoding='utf-8', errors='replace')
    (DRY/'logs').mkdir(parents=True, exist_ok=True)
    (DRY/'logs'/f'stage_{stage}.log').write_text(r.stdout+'\n----STDERR----\n'+r.stderr, encoding='utf-8')
    assert r.returncode == 0, r.stderr[-3000:]


def main(stage):
    """Orchestrator ('all') never touches CUDA itself: every GPU step is a child process (one GPU process at a time).
    History: the first orchestration ran step0 inference in-process; the idle CUDA context of the parent made the second dry run
    refuse to start (gpu_lock). That failed attempt (dryrun/dry_B42_resume, FAILED at lock, 0 epochs) is kept as evidence."""
    DRY.mkdir(parents=True, exist_ok=True)
    rep = RF/'preflight_gpu.json'
    out = read_json(rep) if rep.exists() else dict(at=now(), runs=[])
    d1 = DRY/'dry_B42_uninterrupted'            # first code version, no prefetch
    d1p = DRY/'dry_B42_uninterrupted_prefetch'   # final code
    d2 = DRY/'dry_B42_resume_b'                  # final code, stop at 1 -> resume -> stop at 2
    if stage == 'step0':
        out['step0'] = step0_check(d1)
        write_json(rep, out)
        return
    if stage == 'reload':
        out['reload'] = reload_check(d1p)
        write_json(rep, out)
        return
    assert stage == 'all'
    if not (d1/'epoch_log.jsonl').exists():
        out['runs'].append(run(['--cell', 'B42', '--mode', 'dry', '--name', d1.name, '--stop-after', '2', '--snap', '1', '2', '--no-prefetch']))
        write_json(rep, out)
    if out.get('step0', {}).get('status') != 'PASS':
        sub_stage('step0')
        out = read_json(rep)
    if not (d1p/'epoch_log.jsonl').exists():
        out['runs'].append(run(['--cell', 'B42', '--mode', 'dry', '--name', d1p.name, '--stop-after', '2', '--snap', '1', '2']))
        write_json(rep, out)
    if not (d2/'epoch_log.jsonl').exists():
        out['runs'].append(run(['--cell', 'B42', '--mode', 'dry', '--name', d2.name, '--stop-after', '1', '--snap', '1', '2']))
        write_json(rep, out)
    if len(read_jsonl(d2/'epoch_log.jsonl')) < 2:
        out['runs'].append(run(['--cell', 'B42', '--mode', 'dry', '--name', d2.name, '--stop-after', '2', '--snap', '1', '2', '--resume']))
        write_json(rep, out)
    sub_stage('reload')
    out = read_json(rep)
    # prefetch identity + nondeterminism scale: D1 (no prefetch) vs D1p (prefetch), both uninterrupted
    c11 = compare(d1, d1p)
    out['prefetch_compare_D1_vs_D1p'] = c11
    same_inputs = all(c11[e]['stems_equal'] and c11[e]['digests_equal'] for e in (1, 2))
    bitwise = all(c11[e]['live_max_abs_diff'] == 0 and c11[e]['ema_max_abs_diff'] == 0 for e in (1, 2))
    out['prefetch_verdict'] = dict(identical_consumed_inputs=same_inputs, training_bitwise_deterministic=bitwise, status='PASS' if same_inputs else 'FAIL')
    c12 = compare(d1p, d2)
    out['resume_compare_D1p_vs_D2'] = c12
    same_traj = all(c12[e]['stems_equal'] and c12[e]['digests_equal'] and all(c12[e]['log_equal'].values()) for e in (1, 2))
    if bitwise:
        w_ok = c12[2]['live_max_abs_diff'] == 0 and c12[2]['ema_max_abs_diff'] == 0
        ref = dict(rule='training bitwise deterministic -> resumed epoch-2 weights must be bitwise equal')
    else:
        w_ok = c12[2]['live_max_abs_diff'] <= c11[2]['live_max_abs_diff'] and c12[2]['ema_max_abs_diff'] <= c11[2]['ema_max_abs_diff']
        ref = dict(rule='resumed-vs-uninterrupted diff at epoch 2 <= uninterrupted-vs-uninterrupted diff at epoch 2 (D1 vs D1p, identical inputs)',
                   uninterrupted_pair_epoch2=dict(live=c11[2]['live_max_abs_diff'], ema=c11[2]['ema_max_abs_diff']))
    out['resume_verdict'] = dict(same_sample_order_digests_and_trajectory=same_traj, weights_within_rule=w_ok, **ref,
                                 resumed_vs_uninterrupted_epoch2=dict(live=c12[2]['live_max_abs_diff'], ema=c12[2]['ema_max_abs_diff']),
                                 resume_allowed=bool(same_traj and w_ok),
                                 claim='exact resume (bitwise)' if same_traj and w_ok and bitwise else
                                       ('resume equivalent up to GPU nondeterminism; NOT bitwise exact' if same_traj and w_ok else 'resume NOT verified -> restart-from-B0 policy'))
    la = read_jsonl(d1p/'epoch_log.jsonl')
    exp = {1: dict(microbatches=190, inputs={'full': 190, 'tile': 190}, optimizer_steps=47, ema_updates=47, pending=2, lr=5e-5, o2m=(1-1/29)*.7+.1),
           2: dict(microbatches=190, inputs={'full': 190, 'tile': 190}, optimizer_steps=48, ema_updates=95, pending=0, lr=5e-5*((1-1/30)*.99+.01), o2m=(1-2/29)*.7+.1)}
    cnt = {}
    for r in la:
        e = exp[r['epoch']]
        cnt[r['epoch']] = dict(microbatches=r['microbatches'] == e['microbatches'], inputs=r['inputs'] == e['inputs'], steps=r['optimizer_steps'] == e['optimizer_steps'],
                               ema=r['ema_updates'] == e['ema_updates'], pending=r['pending_microbatches_at_epoch_end'] == e['pending'],
                               lr=all(abs(v-e['lr']) < 1e-12 for v in r['lr'].values()), o2m=abs(r['e2e_o2m_after_update']-e['o2m']) < 1e-12,
                               finite=r['ema_finite'] and r['live_finite'] and r['loss_nonfinite'] == 0, amp_skipped=r['amp_skipped_steps'],
                               epoch_seconds=r['epoch_seconds'], peak_reserved_GiB=r['peak_reserved_GiB'])
    out['counts_D1p'] = cnt
    orders = read_jsonl(d1p/'sample_order.jsonl')
    out['realised_sampler_D1p'] = dict(shift_views_drawn=[sum(s.startswith('shift_') for s in o['stems']) for o in orders],
                                       tile_views_drawn=[sum(s.startswith('tile_') for s in o['stems']) for o in orders],
                                       full_views_drawn=[sum(s.startswith('full_') for s in o['stems']) for o in orders],
                                       note='arm B realised order contains shift_* views -> the arm-B manifest (not the fixed RR manifest) drives the sampler')
    ep = [r['epoch_seconds'] for r in la]
    run_p = [r for r in out['runs'] if r['args'][5] == d1p.name][0]
    startup = run_p['seconds']-sum(ep)
    out['estimate'] = dict(epoch_seconds=ep, process_overhead_seconds=startup, per_run_seconds=30*max(ep)+startup,
                           six_runs_hours=6*(30*max(ep)+startup)/3600, inference_seconds_per_model_est=out['step0']['seconds_3_images']/3*40+60,
                           note='per-run estimate uses the slower of the two measured epochs')
    out['storage'] = storage()
    out['gpu_used_hours'] = used('gpu')/3600
    write_json(rep, out)
    print(json.dumps({k: out[k] for k in ['step0', 'reload', 'counts_D1p', 'estimate', 'prefetch_verdict', 'resume_verdict']}, indent=1, default=str)[:7000])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='all')
    main(ap.parse_args().stage)
