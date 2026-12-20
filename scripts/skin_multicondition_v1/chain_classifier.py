"""P17->P18 unattended chain: wait for OOF runs, build OOF crops + QA, classifier pilots, gate, then the 8 search runs.

python -m scripts.skin_multicondition_v1.chain_classifier
Stops (never improvises) if an OOF run or a pilot fails, or a pilot exceeds the 7.5 GB VRAM limit.
"""
import subprocess
import sys
import time

from .common import ROOT, CONFIG, REPORT, RUNS, now, read_json, write_json

PY=str(ROOT/'venv/Scripts/python.exe')


def log(*a):
    print(now(),*a,flush=True)


def run(args):
    log('RUN',' '.join(args))
    code=subprocess.run([PY,'-m',*args],cwd=ROOT).returncode
    log('EXIT',code)
    if code:
        raise SystemExit(f'step failed: {args}')


def queue_items(name):
    return read_json(CONFIG/name)['runs']


def status(run_id):
    m=RUNS/run_id/'run_manifest.json'
    return read_json(m)['status'] if m.exists() else None


def main():
    oof=queue_items('queue_stage_oof.json')
    while True:
        st=[status(i['run_id']) for i in oof]
        if all(s=='COMPLETE' for s in st):
            break
        log('waiting OOF',st)
        time.sleep(120)
        st2=[status(i['run_id']) for i in oof]
        done=(REPORT/'queue_stage_oof.log').read_text(encoding='utf-8')
        if 'queue finished' in done and not all(s=='COMPLETE' for s in st2):
            raise SystemExit(f'OOF queue finished with incomplete runs {st2}')
    run(['scripts.skin_multicondition_v1.build_crops','--part','oof'])
    run(['scripts.skin_multicondition_v1.build_crops','--part','qa'])
    run(['scripts.skin_multicondition_v1.run_queue','--queue','configs/skin_multicondition_v1/queue_stage_clf_pilot.json','--summary','classifier_pilot_runs.csv'])
    gate=dict(at=now(),limit_gb=7.5,runs=[])
    for i in queue_items('queue_stage_clf_pilot.json'):
        m=read_json(RUNS/i['run_id']/'run_manifest.json')
        ok=m['status']=='COMPLETE' and m.get('peak_reserved_gb',99)<=7.5 and all(h['loss']==h['loss'] for h in m['history'])
        gate['runs'].append(dict(clf=i['clf'],run_id=i['run_id'],status=m['status'],peak_reserved_gb=m.get('peak_reserved_gb'),
                                 epoch_minutes=(m['history'][0]['train_seconds']+m['history'][0]['val_seconds'])/60 if m.get('history') else None,
                                 eta_hours_full=m.get('eta_hours_full'),val_macro_F1_epoch1=m.get('val_macro_F1'),PASS=ok))
    gate['status']='PASS' if all(r['PASS'] for r in gate['runs']) else 'NEEDS_FIX'
    write_json(REPORT/'gates/G2_classifiers.json',gate)
    log('G2 classifiers',gate['status'])
    if gate['status']!='PASS':
        raise SystemExit('classifier pilot gate failed')
    run(['scripts.skin_multicondition_v1.run_queue','--queue','configs/skin_multicondition_v1/queue_stage_clf_search.json','--summary','classifier_runs.csv'])
    log('chain finished')


if __name__=='__main__':
    sys.exit(main())
