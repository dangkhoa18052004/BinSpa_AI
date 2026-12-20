"""Durable single-GPU queue, bounded pilots/search/confirmation, then frozen reporting."""
import os
import argparse
import subprocess
import time
import psutil
from .common import *

PY=ROOT/'venv/Scripts/python.exe'
PILOT='skin_multicondition_v2_S_s42_pilot_20261113_01'


def state(rid):
    p=RUNS/rid/'run_manifest.json';return read_json(p) if p.exists() else None


def call(module,args,tag,allow_interrupted=False):
    write_json(REPORT/'chain_status.json',dict(at=now(),status='RUNNING',stage=tag,pid=os.getpid(),command=[module,*args]))
    path=REPORT/f'{tag}_{now()[:19].replace(":","")}.log';print(now(),'START',tag,flush=True)
    with path.open('w',encoding='utf-8') as out:code=subprocess.run([str(PY),'-u','-m',module,*args],cwd=ROOT,stdout=out,stderr=subprocess.STDOUT).returncode
    print(now(),'END',tag,code,flush=True)
    if code and not allow_interrupted:raise RuntimeError(f'{tag} exit{code}; see {path}')
    return code


def train(rid,recipe,mode='full',seed=42,data_recipe='S'):
    m=state(rid)
    if m and m['status']=='COMPLETE':return
    args=['--run-id',rid,'--recipe',recipe,'--mode',mode,'--seed',str(seed),'--data-recipe',data_recipe]
    if m:args+=['--resume']
    call('scripts.skin_multicondition_v2.train',args,rid)
    assert state(rid)['status']=='COMPLETE'


def score(rid):
    call('scripts.skin_multicondition_v2.evaluate_run',['--run-id',rid],'eval_'+rid)
    return read_json(REPORT/'runs'/rid/'metrics.json')


def pick(options,require_keep=True):
    good=[(rid,m) for rid,m in options if m.get('point') and (m['keep'] or not require_keep)]
    if not good:return None
    best=max(m['point']['micro_recall'] for _,m in good)
    return min([(rid,m) for rid,m in good if m['point']['micro_recall']>=best-.01],key=lambda rm:(rm[1]['latency_ms']['p95'],rm[1]['mean_passes'],rm[1]['parameters']))


def main(wait_for_pilot=False):
    storage_gate();protected_check()
    assert sha(PLAN)==read_json(CONFIG/'protocol.yaml')['plan_sha256']
    policy=REPORT/'execution_policy.json'
    if not policy.exists():write_json(policy,dict(at=now(),locked_before_full_search=True,
        capacity_data_recipe='Choose among completed S/M by recall with <=0.01 p95 tie rule, even if neither passes keep rule; no new data formula',
        capacity_skip='Any S/M meets aspiration, or pilot/resource failure; no fourth recipe',
        confirmation='Selected seed42 weights never replaced by best confirmation seed; both43/44 must pass original v1-final comparison',
        uncertainty='If paired group-bootstrap lower bound <=0, retain v1 and report INCONCLUSIVE',
        no_auto_serving_promotion=True))
    if wait_for_pilot:
        while state(PILOT) and state(PILOT)['status']=='RUNNING':
            pid=state(PILOT)['pid'];alive=psutil.pid_exists(pid)
            if not alive:raise RuntimeError('Pilot disappeared; inspect full-state checkpoint before resume')
            write_json(REPORT/'chain_status.json',dict(at=now(),status='WAITING',stage='pilot epoch1',pid=os.getpid()))
            time.sleep(20)
    m=state(PILOT)
    if not m:
        call('scripts.skin_multicondition_v2.train',['--run-id',PILOT,'--recipe','S','--mode','pilot','--pause-after-one'],'pilot_epoch1',True)
        m=state(PILOT)
    if m['status']!='COMPLETE':
        assert m['status']=='INTERRUPTED' and (RUNS/PILOT/'weights/last.pt').exists(),'Pilot failed before planned resume; fix before continuing'
        train(PILOT,'S','pilot')
    if not (REPORT/'pilot.json').exists():call('scripts.skin_multicondition_v2.gate_pilot',['--run-id',PILOT],'pilot_gate')
    assert read_json(REPORT/'pilot.json')['status']=='PASS'
    options=[]
    for recipe,tid in [('S','V07'),('M','V08')]:
        task(tid,'IN_PROGRESS','runs/','Train fixed recipe, no pixel caches')
        rid=f'skin_multicondition_v2_{recipe}_s42_full_20261113_01';train(rid,recipe);options.append((rid,score(rid)))
        task(tid,'DONE',f'runs/{rid}/metrics.json','Capacity condition then selection')
    # Capacity trial is conditional and does not isolate architecture due to different initial pretraining.
    if not any(m.get('aspiration_met') for _,m in options):
        chosen=pick(options,False);data_recipe=state(chosen[0])['data_recipe'] if chosen else 'S'
        trial=REPORT/'capacity_trial.json'
        if not trial.exists():
            call('scripts.skin_multicondition_v2.capacity', ['--data-recipe',data_recipe],'capacity_preflight')
        capacity=read_json(trial)
        if capacity['status']=='READY':
            rid='skin_multicondition_v2_CAP_s42_pilot_20261113_01'
            try:
                train(rid,'CAP','pilot',data_recipe=data_recipe)
                if not (REPORT/'capacity_pilot.json').exists():call('scripts.skin_multicondition_v2.gate_pilot',['--run-id',rid],'capacity_gate')
            except Exception as exc:
                capacity.update(status='SKIPPED_WITH_REASON',reason='Local capacity pilot failed; no extra recipe or GPU rental',error=str(exc));write_json(trial,capacity)
                task('V09','SKIPPED_WITH_REASON','capacity_trial.json','Select completed S/M',str(exc))
            else:
                rid='skin_multicondition_v2_CAP_s42_full_20261113_01';train(rid,'CAP',data_recipe=data_recipe);options.append((rid,score(rid)))
                task('V09','DONE',f'runs/{rid}/metrics.json','Select one recipe')
        else:task('V09','SKIPPED_WITH_REASON','capacity_trial.json','Select completed S/M',capacity.get('reason',''))
    else:
        write_json(REPORT/'capacity_trial.json',dict(at=now(),status='SKIPPED_WITH_REASON',reason='S/M already reached locked aspiration'))
        task('V09','SKIPPED_WITH_REASON','capacity_trial.json','Confirm selected recipe')
    selection_file=REPORT/'finalist_lock.json'
    if not selection_file.exists():
        winner=pick(options)
        write_json(selection_file,dict(at=now(),selected_run_id=winner[0] if winner else None,
            search_runs=[r for r,_ in options],selected_before_confirmation=True,rule_sha256=sha(CONFIG/'inference_protocol.json')))
    winner_id=read_json(selection_file)['selected_run_id'];confirm=[]
    if winner_id:
        recipe=state(winner_id)['recipe'];data_recipe=state(winner_id)['data_recipe']
        for seed in [43,44]:
            rid=f'skin_multicondition_v2_{recipe}_s{seed}_full_20261113_01';train(rid,recipe,seed=seed,data_recipe=data_recipe);result=score(rid)
            confirm.append(dict(run_id=rid,seed=seed,passes=result['keep']))
    write_json(REPORT/'confirmation.json',dict(at=now(),status='COMPLETE',selected_run_id=winner_id,checks=confirm))
    call('scripts.skin_multicondition_v2.finalize',[],'V10_V13_finalize')
    write_json(REPORT/'chain_status.json',dict(at=now(),status='COMPLETE',stage='V13',pid=os.getpid()))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wait-for-pilot',action='store_true');args=p.parse_args()
    try:main(args.wait_for_pilot)
    except Exception as exc:
        write_json(REPORT/'chain_status.json',dict(at=now(),status='FAILED',error=str(exc),pid=os.getpid()));raise
