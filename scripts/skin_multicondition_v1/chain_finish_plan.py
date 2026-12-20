"""Continue RR05-P24 after the already-running confirmation queue, with gates and durable failure state."""
import subprocess
import argparse
import time
import psutil
from .common import ROOT, REPORT, now, sha, read_json, write_json
from .recall_recovery import RR, CFG

PY=ROOT/'venv/Scripts/python.exe'


def main(start_at='RR05'):
    if start_at=='RR06':
        while not (RR/'aux_selection.json').exists():
            alive=False
            for p in psutil.process_iter(['cmdline']):
                try:
                    if 'scripts.skin_multicondition_v1.recovery_aux' in (p.info['cmdline'] or []): alive=True
                except psutil.Error: pass
            if not alive: raise RuntimeError('RR05 process exited without completed auxiliary selection')
            write_json(RR/'completion_chain_status.json',dict(at=now(),status='WAITING',stage='RR05',next='RR06'))
            time.sleep(30)
    while not (RR/'detector_selection.json').exists():
        alive=False
        for p in psutil.process_iter(['cmdline']):
            try:
                if 'scripts.skin_multicondition_v1.select_recovery_finetune' in (p.info['cmdline'] or []): alive=True
            except psutil.Error: pass
        if not alive: raise RuntimeError('Confirmation queue is absent and RR04 selection is unfinished')
        write_json(RR/'completion_chain_status.json',dict(at=now(),status='WAITING',stage='RR04 confirmation',next='RR05'))
        time.sleep(30)
    assert read_json(RR/'detector_selection.json')['status']=='COMPLETE'
    assert sha(ROOT/'docs/AGENT_EXECUTION_PLAN_SKIN_MULTICONDITION_V1.md')==read_json(CFG)['plan_sha256'], 'Plan changed during training; reread it before further execution'
    stages=[('RR05','scripts.skin_multicondition_v1.recovery_aux',[],RR/'aux_selection.json'),
            ('RR06','scripts.skin_multicondition_v1.finish_recovery',[],RR/'gate.json'),
            ('P20','scripts.skin_multicondition_v1.final_evaluation',['--stage','test'],REPORT/'final_evaluation/test_metrics.json'),
            ('P21','scripts.skin_multicondition_v1.final_evaluation',['--stage','robustness'],REPORT/'robustness/summary.json'),
            ('P22_P24','scripts.skin_multicondition_v1.finish_delivery',[],REPORT/'final_handoff.json')]
    index=[s[0] for s in stages].index(start_at)
    for name,_,_,artifact in stages[:index]:
        assert artifact.exists(), f'Cannot resume after missing {name}'
    if index:
        aux=read_json(RR/'aux_selection.json')
        assert aux['status']=='COMPLETE' and aux['detector_selection_sha256']==sha(RR/'detector_selection.json')
    for name,module,args,artifact in stages[index:]:
        if artifact.exists():
            print(now(),name,'artifact already exists; inspect before restarting rather than silently overwriting',flush=True)
            raise RuntimeError(f'Existing stage artifact {artifact}; resume requires verification')
        write_json(RR/'completion_chain_status.json',dict(at=now(),status='RUNNING',stage=name))
        print(now(),'START',name,module,flush=True)
        path=REPORT/f'completion_{name}_{now()[:19].replace(":","")}.log'
        with path.open('w',encoding='utf-8') as log:
            code=subprocess.run([str(PY),'-u','-m',module,*args],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT).returncode
        if code or not artifact.exists(): raise RuntimeError(f'{name} failed exit={code}; see {path}')
        print(now(),'END',name,'exit',code,flush=True)
    write_json(RR/'completion_chain_status.json',dict(at=now(),status='COMPLETE',stage='P24'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--start-at',choices=['RR05','RR06','P20','P21','P22_P24'],default='RR05')
    args=parser.parse_args()
    try: main(args.start_at)
    except Exception as exc:
        write_json(RR/'completion_chain_status.json',dict(at=now(),status='FAILED',error=str(exc)))
        raise
