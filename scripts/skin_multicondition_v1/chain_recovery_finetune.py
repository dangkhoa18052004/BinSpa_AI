"""Serialized RR04 pilot/resume/gate and two authorized seed42 recipes; durable logs."""
import subprocess
import sys
from .common import ROOT, RUNS, now, read_json, write_json, write_csv
from .recall_recovery import RR

PY=ROOT/'venv/Scripts/python.exe'
PILOT='skin_multicondition_v1_rr_ft_A_s42_pilot_20261112_01'
FULL=[f'skin_multicondition_v1_rr_ft_{recipe}_s42_full_20261112_01' for recipe in ['A','B']]


def call(module,args,tag):
    path=RR/f'{tag}_{now()[:19].replace(":","")}.log'
    print(now(),'START',module,*args,flush=True)
    with path.open('w',encoding='utf-8') as f:
        code=subprocess.run([str(PY),'-u','-m',module,*args],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT).returncode
    print(now(),'END',tag,'exit',code,'log',str(path),flush=True)
    return code


def state(rid):
    p=RUNS/rid/'run_manifest.json'
    return read_json(p) if p.exists() else None


def summary():
    rows=[]
    for rid in [PILOT,*FULL]:
        m=state(rid) or {}
        rows.append(dict(run_id=rid,status=m.get('status','NOT_STARTED'),recipe=m.get('recipe'),mode=m.get('mode'),
                         actual_epochs=m.get('actual_epochs'),best_epoch=m.get('best_epoch'),AP500=m.get('best_AP500'),
                         peak_reserved_gb=m.get('peak_reserved_gb'),updated_at=m.get('updated_at')))
    write_csv(RR/'finetune_runs.csv',rows,list(rows[0]))


def main():
    assert read_json(RR/'finetune_eligibility.json')['status']=='ACTIVATED'
    args=['--recipe','A','--seed','42','--mode','pilot','--run-id',PILOT]
    if state(PILOT) is None:
        call('scripts.skin_multicondition_v1.train_recovery',args+['--pause-after-one'],'pilot_first')
        summary()
        m=state(PILOT)
        if not m or m['status']!='INTERRUPTED' or not (RUNS/PILOT/'weights/resume.pt').exists():
            raise RuntimeError('Pilot did not reach intended save/resume boundary; fix before spending more budget')
    if state(PILOT)['status']!='COMPLETE':
        if call('scripts.skin_multicondition_v1.train_recovery',args+['--resume'],'pilot_resume'):
            summary(); raise RuntimeError('Pilot resume failed')
    if call('scripts.skin_multicondition_v1.gate_recovery',['--run-id',PILOT],'pilot_gate'):
        summary(); raise RuntimeError('Pilot gate failed; full runs not started')
    for recipe,rid in zip(['A','B'],FULL):
        m=state(rid)
        if m and m['status']=='COMPLETE': continue
        args=['--recipe',recipe,'--seed','42','--mode','full','--run-id',rid]+(['--resume'] if m else [])
        code=call('scripts.skin_multicondition_v1.train_recovery',args,f'full_{recipe}')
        summary()
        if code or state(rid)['status']!='COMPLETE': raise RuntimeError(f'{rid} failed; queue stopped')
    write_json(RR/'finetune_search_training_complete.json',dict(at=now(),status='COMPLETE',runs=FULL,
               next='Evaluate each best checkpoint using locked RR rule; only activate seed43/44 if recipe passes. RR04 not yet complete.'))
    print('RR04 search training finished; evaluation/conditional seed confirmation pending',flush=True)


if __name__=='__main__':
    try: main()
    finally: summary()
