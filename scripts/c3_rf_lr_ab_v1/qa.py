"""Single GPU QA session before main (no validation images, no quality metrics).

1 init hash A==B==historical; 2 per-group LR B==0.5*A; 3 A replay 50 calls vs historical log;
4 B 50 calls (call1 loss == A, order/aug/exposure == A log); 5 B boundary50 resume contract + EMA export/reload;
6 timing projection. QA weights are never used as a main init.
"""
import os
import gc
import traceback
import psutil
import numpy as np
import torch
from .common import *
from .engine import ArmEngine, tensor_hash, cpu
from scripts.c3_s1t1_seed_stability_v1.preflight import warm, finite_state
from scripts.nb2_rfdetr_context_v1.qa import same
from scripts.nb2_rfdetr_context_v1.resume_diagnostic import tensor_diffs

N = 50


def rt(x):
    return json.loads(json.dumps(x, allow_nan=False))


def a_log(n):
    rows = []
    with A_STEPS.open(encoding='utf8') as f:
        for line in f:
            rows.append(json.loads(line))
            if len(rows) >= n: break
    return rows


def compare_inputs(rows, ref):
    bad = [i for i, (r, q) in enumerate(zip(rows, ref)) if rt(r['order']) != q['order'] or rt(r['exposure']) != q['exposure'] or rt(r['augmentation']) != q['augmentation']]
    return dict(calls=len(rows), identical_order_aug_exposure=not bad, mismatched_calls=bad[:10])


def main():
    protocol_check()
    assert not (RF/'QA_GPU.json').exists(), 'QA already run'
    apps = subprocess_apps()
    assert not apps, f'other GPU compute apps present: {apps}'
    UF.mkdir(parents=True, exist_ok=True); owner = UF/'gpu_owner.json'
    with owner.open('x', encoding='utf8') as f: json.dump(dict(pid=os.getpid(), at=now(), task='QA'), f)
    qa = dict(at=now(), status='RUNNING', main_started=False, checks={})
    try:
        with session('QA_before_main', 'GPU') as check:
            ref = a_log(N)
            # ---- arm A: init, groups, replay
            ea = ArmEngine('A')
            ha = tensor_hash(ea.model.state_dict()); ga = ea.group_table()
            qa['checks']['init_A'] = dict(sha256=ha, equals_historical=ha == INIT_STATE_SHA, load_report=ea.adapter.load_report)
            lr_log = ref[0]['lr']
            qa['checks']['A_groups'] = dict(groups=len(ga), lr_equals_historical_log_call1=[g['lr'] for g in ga] == lr_log, table=ga)
            rows = []
            for j in range(N):
                rows.append(ea.window()); check()
                if (j+1) % 10 == 0: print('QA_A', j+1, 'loss', rows[-1]['loss'], flush=True)
            jsonl(UF/'qa/A_replay_steps.jsonl', rows)
            dl = [abs(r['loss']-q['loss']) for r, q in zip(rows, ref)]
            qa['checks']['A_replay'] = dict(**compare_inputs(rows, ref), call1_loss=rows[0]['loss'], call1_loss_hist=ref[0]['loss'], call1_loss_abs_diff=dl[0],
                call1_within_1e5=dl[0] <= 1e-5, max_loss_abs_diff_calls_2_50=max(dl[1:]), skips_replay=ea.skips, skips_hist=sum(r['skipped'] for r in ref),
                skipped_pattern_equal=[r['skipped'] for r in rows] == [r['skipped'] for r in ref],
                lr_logged_equal_every_call=all(r['lr'] == q['lr'] for r, q in zip(rows, ref)),
                note='calls>=2 differ only through non-bitwise CUDA attention backward; descriptive')
            a_call1 = rows[0]['loss']
            del ea, rows; gc.collect(); torch.cuda.empty_cache()
            # ---- arm B
            eb = ArmEngine('B')
            hb = tensor_hash(eb.model.state_dict()); gb = eb.group_table()
            qa['checks']['init_B'] = dict(sha256=hb, equals_A=hb == ha, equals_historical=hb == INIT_STATE_SHA)
            ratio_ok = len(ga) == len(gb) and all(b['lr'] == 0.5*a['lr'] and b['weight_decay'] == a['weight_decay'] and b['params_digest'] == a['params_digest'] and b['n_params'] == a['n_params'] for a, b in zip(ga, gb))
            qa['checks']['B_groups'] = dict(groups=len(gb), lr_exactly_half_every_group=ratio_ok, same_params_and_weight_decay=ratio_ok,
                ratios=[b['lr']/a['lr'] for a, b in zip(ga, gb)], table=gb)
            cache = warm(eb); rows = []
            for j in range(N):
                rows.append(eb.window()); check()
                if (j+1) % 10 == 0: print('QA_B', j+1, 'loss', rows[-1]['loss'], 'sec', round(rows[-1]['seconds'], 3), flush=True)
            jsonl(UF/'qa/B_first50_steps.jsonl', rows)
            qa['checks']['B_first50'] = dict(**compare_inputs(rows, ref), call1_loss=rows[0]['loss'], call1_loss_A_replay=a_call1, call1_loss_A_hist=ref[0]['loss'],
                call1_equal_A_within_1e5=abs(rows[0]['loss']-a_call1) <= 1e-5 and abs(rows[0]['loss']-ref[0]['loss']) <= 1e-5,
                logged_lr_half_every_call=all(all(x == 0.5*y for x, y in zip(r['lr'], q['lr'])) for r, q in zip(rows, ref)),
                loss_B_minus_A_hist_calls=[r['loss']-q['loss'] for r, q in zip(rows, ref)], skips=eb.skips, cache=cache)
            median = float(np.median([r['seconds'] for r in rows[5:]]))
            # ---- resume contract at boundary 50 (historical NB2 QA boundary)
            path = UF/'qa/B_boundary50.pt'; eb.save(path)
            ck = eb.restore(path); same(ck, eb.state()); del ck; gc.collect()
            first = eb.window(); expected = eb.state()
            eb.restore(path); second = eb.window(); actual = eb.state()
            same(expected['rng'], actual['rng'])
            for k in ['position', 'calls', 'successful', 'skips', 'ema_updates', 'scheduler', 'scaler']: same(expected[k], actual[k], k)
            diffs = tensor_diffs(expected, actual)
            finite_state(actual['model']); finite_state(actual['ema']); finite_state(actual['optimizer'])
            passed = all(x['allclose_1e6_1e5'] and not x['nonfinite'] for x in diffs) and abs(first['loss']-second['loss']) <= 1e-5 and first['order'] == second['order']
            qa['checks']['B_resume_boundary50'] = dict(status='PASS' if passed else 'FAIL_EXISTING_CONTRACT', exact_serialization=True, exact_RNG_counters_sampler=True,
                loss_abs_difference=abs(first['loss']-second['loss']), max_abs_floating_difference=max([x['max_abs'] for x in diffs], default=0),
                tensors_not_bitwise=len(diffs), failed_tensors=[x for x in diffs if not x['allclose_1e6_1e5']][:20],
                contract=read_json(A_REP/'numerical_QA_contract.json'), EMA_equals_calls=eb.ema.updates == eb.calls == eb.successful+eb.skips)
            del expected, actual, diffs; gc.collect()
            images, _, _ = eb.batch(eb.order[:2]); eb.ema.module.eval()
            export = UF/'qa/B_EMA_export.pt'; torch.save(dict(model=cpu(eb.ema.module.state_dict())), export)
            with torch.no_grad(): a = eb.adapter.predict(eb.ema.module, images[0])
            ck = torch.load(export, map_location='cpu', weights_only=False); eb.ema.module.load_state_dict(ck['model'], strict=True); del ck
            with torch.no_grad(): b = eb.adapter.predict(eb.ema.module, images[0])
            ok = bool(np.allclose(a[0], b[0], atol=1e-4, rtol=0) and np.allclose(a[1], b[1], atol=1e-6, rtol=0) and a[2] == b[2] and len(a[1]) == 500)
            qa['checks']['B_EMA_export_reload'] = dict(status='PASS' if ok else 'FAIL', box_atol=1e-4, score_atol=1e-6, classes_exact=a[2] == b[2])
            peak = torch.cuda.max_memory_reserved()
            del eb, images; gc.collect(); torch.cuda.empty_cache()
            # ---- reused QA (unchanged code paths)
            qa['checks']['reused_NB2_QA'] = dict(file='reports/nb2_rfdetr_context_v1/continuation_01/training_checks_verified.json',
                sha256=sha(A_REP/'training_checks_verified.json'), scope=['geometry', 'labels', 'class mapping', 'official criterion', 'native postprocess', 'accumulation'],
                justification='Engine.window/batch, Inputs and criterion unchanged; only lr/lr_encoder of the recipe differ (ARM_DIFF.json)')
            # ---- projection
            used = ledger_used('GPU')
            elapsed = time.perf_counter()-T0
            proj_B = median*TOTAL_CALLS*1.15
            projection = dict(median_window_seconds=median, projected_B_main_seconds=proj_B, projected_A_rerun_seconds=proj_B,
                GPU_used_prior_sessions=used, this_session_elapsed=elapsed, inference_reserve_seconds=1800,
                total_if_A_reused=used+elapsed+proj_B+1800, total_if_A_rerun=used+elapsed+2*proj_B+1800, limit=LIMITS['GPU_wall_seconds'],
                peak_reserved_bytes=peak, RAM=psutil.virtual_memory()._asdict(), disk=check())
            qa['projection'] = projection
            c = qa['checks']
            a_reuse_gpu = c['init_A']['equals_historical'] and c['A_groups']['lr_equals_historical_log_call1'] and c['A_replay']['identical_order_aug_exposure'] and c['A_replay']['call1_within_1e5']
            b_ok = (c['init_B']['equals_A'] and c['B_groups']['lr_exactly_half_every_group'] and c['B_first50']['identical_order_aug_exposure']
                    and c['B_first50']['call1_equal_A_within_1e5'] and c['B_first50']['logged_lr_half_every_call'] and c['B_resume_boundary50']['status'] == 'PASS'
                    and c['B_EMA_export_reload']['status'] == 'PASS')
            qa.update(A_reuse_GPU_checks='PASS' if a_reuse_gpu else 'FAIL', B_checks='PASS' if b_ok else 'FAIL',
                budget_ok_if_A_reused=projection['total_if_A_reused'] <= LIMITS['GPU_wall_seconds'],
                budget_ok_if_A_rerun=projection['total_if_A_rerun'] <= LIMITS['GPU_wall_seconds'],
                A_reuse_pending='CPU reference reproduction of records/thresholds (REFERENCE_REPRODUCTION.json)')
            qa['status'] = 'PASS' if (b_ok and (qa['budget_ok_if_A_reused'] if a_reuse_gpu else qa['budget_ok_if_A_rerun'])) else 'FAIL'
    except BaseException as ex:
        qa.update(status='TECHNICAL_FAILURE', error=repr(ex), traceback=traceback.format_exc()); raise
    finally:
        qa.update(finished_at=now(), QA_weights_used_for_main=False)
        write_json(RF/'QA_GPU.json', qa)
        owner.rename(UF/f'gpu_owner_completed_QA_{os.getpid()}.json')
        print('QA_RESULT', qa['status'], qa.get('A_reuse_GPU_checks'), qa.get('B_checks'), flush=True)


def subprocess_apps():
    import subprocess
    return subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,process_name', '--format=csv,noheader'], text=True).strip()


T0 = time.perf_counter()
if __name__ == '__main__':
    main()
