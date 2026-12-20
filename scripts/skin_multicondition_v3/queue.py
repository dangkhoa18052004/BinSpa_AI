"""Durable single-worker V3 queue. Wait for existing GPU applications; never terminate them."""
import argparse
import subprocess
import sys
import traceback
import psutil
import numpy as np
from .common import *

STATE=REPORT/'queue_state.json'

def state(status,step,**extra):
    write_json(STATE,dict(at=now(),pid=os.getpid(),pid_create_time=psutil.Process().create_time(),status=status,step=step,GPU_hours=budget_used()/3600,**extra))

def wait_gpu(step):
    while True:
        result=command(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'])
        text=result.get('stdout','').strip()
        if result['exit_code']!=0:raise RuntimeError('nvidia-smi failed: '+str(result))
        if not text:return
        state('WAITING_FOR_GPU',step,existing_gpu_processes=text,policy='Do not terminate user applications; wait for exclusive GPU ownership. Waiting time is not GPU budget.')
        time.sleep(30)

def call(module,args,step,gpu=False,allow_interrupted=False):
    if gpu:wait_gpu(step)
    state('RUNNING',step);stamp=str(int(time.time()));log=REPORT/f'{step}_{stamp}.log'
    with log.open('w',encoding='utf8') as f:
        code=subprocess.call([sys.executable,'-u','-m',module,*args],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
    if code and not allow_interrupted:raise RuntimeError(f'{step} failed exit{code}; see {log}')
    return code

def run_train(arm,stage,seed=42,mode='full',previous=None,pause=False):
    rid=f'skin_multicondition_v3_{arm}_s{seed}_{stage}_{mode}';run=RUNS/rid;p=run/'run_manifest.json'
    m=read_json(p) if p.exists() else None
    if m and m['status']=='COMPLETE':return run
    args=['--arm',arm,'--stage',stage,'--seed',str(seed),'--mode',mode]
    if previous:args+=['--previous',str(previous)]
    if m:args+=['--resume']
    if pause:args+=['--pause-after-one']
    call('scripts.skin_multicondition_v3.train',args,rid,gpu=True,allow_interrupted=pause)
    m=read_json(p)
    if pause:assert m['status']=='INTERRUPTED' and (run/'weights/last.pt').exists(),'Pilot did not reach intended checkpoint boundary'
    else:assert m['status']=='COMPLETE',m['status']
    return run

def pilot():
    if (REPORT/'pilot.json').exists() and read_json(REPORT/'pilot.json')['status']=='PASS':return
    task(10,'IN_PROGRESS','Pilot queued; wait for GPU if occupied','Two epochs per stage; resume and finite-loss checks')
    arun=RUNS/'skin_multicondition_v3_C0_s42_A_pilot'
    if not (arun/'weights/last.pt').exists():run_train('C0','A',mode='pilot',pause=True)
    run_train('C0','A',mode='pilot')
    brun=run_train('C0','B',mode='pilot',previous=arun/'weights/last.pt')
    evidence=read_json(arun/'resume_evidence.json');assert evidence['live_model_restored'] and evidence['start_epoch_zero_based']==1
    allstats=[];durations={}
    for stage,run in [('A',arun),('B',brun)]:
        stats=[read_json(p) for p in sorted(run.glob('epoch_stats_*.json'))];assert len(stats)==2
        assert all(np.isfinite(x) for s in stats for x in s['loss'].values())
        assert all(s['amp'] and s['effective_batch']==8 for s in stats)
        allstats+=stats;durations[stage]=max(s['epoch_seconds'] for s in stats)
    projected_pair=2*(15*durations['A']+30*durations['B'])*1.25+900
    projected_all=3*projected_pair+900
    report=dict(at=now(),status='PASS',epochs_per_stage=2,micro_batch=read_json(CONFIG/'protocol.json')['micro_batch'],effective_batch=8,finite_loss=True,resume=evidence,stage_epoch_seconds_conservative=durations,estimated_seed42_hours=projected_pair/3600,estimated_main_plus_confirmation_hours=projected_all/3600,peak_reserved_GiB=max(s['peak_reserved_gb'] for s in allstats),storage=storage_gate(),protocol_sha256=sha(CONFIG/'protocol.json'),remaining_GPU_hours=(86400-budget_used())/3600,training_code_hashes={str(ROOT/p):sha(ROOT/p) for p in ['scripts/skin_multicondition_v3/train.py','scripts/skin_multicondition_v3/common.py','scripts/skin_multicondition_v2/inference.py']},label_integrity_policy_sha256=sha(REPORT/'adapter_label_policy.json'))
    write_json(REPORT/'pilot.json',report)
    transfer=read_json(REPORT/'transfer_audit.json');transfer.update(status='PASS',resume_integration_verified=True,pilot_sha256=sha(REPORT/'pilot.json'),initialization_audits=[str(p) for p in RUNS.glob('*/transfer_audit.json')]);write_json(REPORT/'transfer_audit.json',transfer)
    task(9,'DONE','adapter_tests.json; pilot.json; actual A epoch-boundary full-state resume PASS')
    task(10,'DONE','pilot.json: measured epoch time, VRAM, finite AMP losses, effective batch8, storage and budget estimates')

def paired(seed):
    p=read_json(REPORT/'pilot.json');per_arm=(15*p['stage_epoch_seconds_conservative']['A']+30*p['stage_epoch_seconds_conservative']['B'])*1.25+300
    # Admission based on conservative projection; no shortened comparison to fit a budget.
    remaining=86400-budget_used()
    unfinished=sum(not (RUNS/f'skin_multicondition_v3_{arm}_s{seed}_B_full'/'run_manifest.json').exists() or read_json(RUNS/f'skin_multicondition_v3_{arm}_s{seed}_B_full'/'run_manifest.json')['status']!='COMPLETE' for arm in ['C0','A1'])
    if remaining<unfinished*per_arm+600:return False
    for arm in ['C0','A1']:
        if seed==42:task(11 if arm=='C0' else 12,'IN_PROGRESS',f'{arm} seed42 paired training','A15 epochs then B<=30/patience8; original eight-class head restored')
        arun=run_train(arm,'A',seed=seed);brun=run_train(arm,'B',seed=seed,previous=arun/'weights/last.pt')
        if not (REPORT/'evaluations'/brun.name/'metrics.json').exists():call('scripts.skin_multicondition_v3.evaluate',['--run',brun.name],f'evaluate_{arm}_s{seed}',gpu=True)
        if seed==42:task(11 if arm=='C0' else 12,'DONE',str(brun/'run_manifest.json')+'; evaluations/'+brun.name+'/metrics.json')
    return True

def main():
    p=argparse.ArgumentParser();p.add_argument('--check-only',action='store_true');a=p.parse_args()
    if a.check_only:
        assert read_json(REPORT/'adapter_tests.json')['status']=='PASS'
        assert sha(CONFIG/'protocol.json')==read_json(REPORT/'protocol_lock.json')['sha256']
        print('Queue import/plan checks PASS; no GPU, no train');return
    if STATE.exists():
        old=read_json(STATE)
        try:active=psutil.Process(old['pid']);alive=abs(active.create_time()-old['pid_create_time'])<1
        except psutil.NoSuchProcess:alive=False
        assert not alive or old['pid']==os.getpid(),'Another V3 queue owns this work'
    try:
        state('STARTING','preflight');protected_check();storage_gate();pilot()
        if not paired(42):
            state('DEFERRED_BUDGET','main_pair',reason='Conservative pilot estimate exceeds remaining24h; no unpaired/shortened recipe')
            task(11,'DEFERRED','Pilot estimate cannot fit complete main pair in remaining V3 budget');task(12,'DEFERRED','Preserve paired protocol');return
        from .decision import compare42,finalize_selection
        d=compare42()
        if d['confirmation_enabled']:
            task(14,'IN_PROGRESS','Seed42 qualifying signal; both arms43/44 required')
            for seed in [43,44]:
                if not paired(seed):break
        finalize_selection()
        call('scripts.skin_multicondition_v3.finalize',[],'finalize',gpu=True)
        state('COMPLETE','V3-17',quality_outcome=read_json(REPORT/'selection.json')['quality_outcome'])
    except Exception:
        state('STOPPED_TECHNICAL','inspect_failure',traceback=traceback.format_exc(),next_action='Fix recorded technical cause then rerun this queue; existing completed runs skipped; no automatic parameter search')
        raise

if __name__=='__main__':main()
