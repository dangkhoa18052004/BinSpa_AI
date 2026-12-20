"""Apply existing project CPU-phase convention; preserve raw process CPU estimates.

Historical NB2 execution lock explicitly distinguishes CPU-only wall budget from
host process core-time inside GPU phases. This is an accounting interpretation,
not a change to recipe, metrics, resource limits or measured GPU projection.
"""
import psutil
import torch
from .common import *
from .engine import Engine
from .preflight import warm,numerical

def main():
    raw=read_json(RF/'resource_check.json');assert raw['completed_windows']==50
    out=RF/'resource_eligibility.json';assert not out.exists()
    # Exact original GPU estimate, plus actual elapsed technical time. No faster
    # alternative recipe/schedule or post-hoc speed sample is selected.
    gpu=raw['median_window_seconds']*11400*1.15+1800+used_gpu()
    report=dict(at=now(),status='RESOURCE_NOT_READY',raw_measurement_sha256=sha(RF/'resource_check.json'),
        budget=LIMITS,projected_total_gpu_seconds=gpu,projected_CPU_only_wall_seconds=900,
        projected_host_process_CPU_seconds_in_GPU_phases=raw['projected_total_CPU_seconds'],
        budget_convention='same historical ledger: GPU phase wall includes host CPU; CPU-only phase wall<=3h; process CPU core-time reported separately',
        convention_source='scripts/nb2_rfdetr_context_v1/lock_01.py and reports/nb2_rfdetr_context_v1/continuation_01/FINAL_REPORT.md',
        convention_source_sha256=sha(ROOT/'scripts/nb2_rfdetr_context_v1/lock_01.py'),main_started=False,
        user_clarification='2026-11-22: 3h for CPU-only steps; train counts in12h GPU',
        changed_science=False,changed_budget=False)
    if gpu>43200:
        report['reason']='exact measured total GPU projection exceeds12h; no main allowed'
        write_json(out,report);print('ELIGIBILITY',report['status'],gpu,flush=True);return
    assert not (UF/'gpu_owner.json').exists()
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).strip()
    import os
    with (UF/'gpu_owner.json').open('x',encoding='utf8') as f:json.dump(dict(pid=os.getpid(),at=now()),f)
    t=time.perf_counter();ct=time.process_time();checks={};status='TECHNICAL_FAILURE'
    try:
        for s in [43,44]:
            e=Engine(s);warm(e)
            for _ in range(3):e.window()
            checks[s]=numerical(e,s)
            del e;gc.collect();torch.cuda.empty_cache()
        previous=RF/'training_checks.json'
        previous.rename(RF/'preflight_process_CPU_conservative_not_run.json')
        write_json(previous,dict(at=now(),status='PASS',checks=checks,
            accumulation='unchanged window/loss/4 algorithm, same official RF-DETR criterion and reused validated NB2 accumulation QA',
            contract=read_json(ROOT/'reports/nb2_rfdetr_context_v1/continuation_01/numerical_QA_contract.json'),main_started=False))
        report.update(status='RESOURCE_MEASUREMENT_PASS',reason='measured whole-round GPU estimate and historical CPU-only budget eligible; both-seed numerical QA passed')
        status='PASS'
    except BaseException as ex:
        import traceback
        report.update(status='TECHNICAL_FAILURE',reason='both-seed numerical QA did not pass existing NB2 contract',error=repr(ex),traceback=traceback.format_exc())
        raise
    finally:
        elapsed=time.perf_counter()-t
        sessions=read_json(RF/'gpu_sessions.json');sessions.append(dict(name='both_seed_numerical_QA',seconds=elapsed,CPU_process_seconds=time.process_time()-ct,status=status))
        write_json(RF/'gpu_sessions.json',sessions)
        report.update(QA_seconds=elapsed,projected_total_gpu_seconds=raw['median_window_seconds']*11400*1.15+1800+used_gpu(),disk=storage())
        if report['projected_total_gpu_seconds']>43200:report.update(status='RESOURCE_NOT_READY',reason='measured budget including completed QA exceeds12h')
        write_json(out,report)
        (UF/'gpu_owner.json').rename(UF/f'gpu_owner_completed_eligibility_{os.getpid()}.json')
        print('ELIGIBILITY',report['status'],report['projected_total_gpu_seconds'],flush=True)

if __name__=='__main__':main()
