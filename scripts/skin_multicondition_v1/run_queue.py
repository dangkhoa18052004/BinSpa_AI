"""Sequential GPU queue for locked benchmark runs (P12/P13 and later finalist seeds).

python -m scripts.skin_multicondition_v1.run_queue --queue configs/skin_multicondition_v1/queue_stage_c.json
Safe to re-launch after an interruption: COMPLETE runs are skipped, interrupted/failed runs with a
checkpoint are resumed once, failures are recorded (never hidden) and the queue moves on.
Every run re-checks gates/benchmark_lock.json so no recipe can change mid-benchmark.
"""
import argparse
import subprocess
import sys

from .common import ROOT, CONFIG, REPORT, RUNS, now, sha, read_json, write_json, write_csv

INTERPRETER={'main':ROOT/'venv/Scripts/python.exe',
             'rfdetr':ROOT/'.cache/skin_multicondition_v1/envs/rfdetr/Scripts/python.exe',
             'dsdh':ROOT/'.cache/skin_multicondition_v1/envs/dsdh/Scripts/python.exe'}
ENV_OF={'yolo26s':'main','frcnn_v2':'main','rtdetrv2_s':'main','rfdetr_s':'rfdetr','dsdh':'dsdh'}
FIELDS=['run_id','model','recipe','seed','status','best_epoch','actual_epochs','AP_primary','AP50','convergence_warning',
        'stopped','peak_reserved_gb','wall_or_train_seconds','updated_at','note']


def check_lock():
    lock=read_json(REPORT/'gates/benchmark_lock.json')
    if lock['status']!='LOCKED':
        raise RuntimeError('benchmark not locked')
    for path,digest in lock['files'].items():
        if sha(ROOT/path)!=digest:
            raise RuntimeError(f'locked file changed: {path}')
    return lock


def command(item, run_id, phase):
    py=str(INTERPRETER[ENV_OF.get(item['model'],'main')])
    if item.get('clf'):
        return [py,'-m','scripts.skin_multicondition_v1.train_classifier','--clf',item['clf'],'--recipe',item['recipe'],
                '--seed',str(item['seed']),'--mode',item.get('mode','full'),'--phase',phase,'--run-id',run_id]
    if item.get('fold') is not None:
        return [py,'-m','scripts.skin_multicondition_v1.train_yolo_oof','--fold',str(item['fold']),'--phase',phase,'--run-id',run_id]
    if item['model']=='yolo26s':
        return [py,'-m','scripts.skin_multicondition_v1.train_yolo','--recipe',item['recipe'],'--seed',str(item['seed']),
                '--phase',phase,'--run-id',run_id]
    return [py,'-m','scripts.skin_multicondition_v1.train_detector','--model',item['model'],'--recipe',item['recipe'],
            '--seed',str(item['seed']),'--mode','full','--phase',phase,'--run-id',run_id]


def summarize(item, run_id):
    m=RUNS/run_id/'run_manifest.json'
    row=dict(run_id=run_id,model=item['model'],recipe=item['recipe'],seed=item['seed'],updated_at=now())
    if not m.exists():
        return dict(row,status='NOT_STARTED')
    m=read_json(m)
    row.update(status=m['status'],best_epoch=m.get('best_epoch'),actual_epochs=m.get('actual_epochs'),
               convergence_warning=m.get('convergence_warning'),stopped=m.get('stopped'),
               note=(m.get('exceptions') or [{}])[-1].get('traceback','').strip().splitlines()[-1:] if m.get('exceptions') else '')
    if item.get('clf'):
        hist=m.get('history',[])
        row.update(AP_primary=m.get('val_macro_F1'),note='AP_primary column = val-crop macro-F1',
                   peak_reserved_gb=m.get('peak_reserved_gb'),wall_or_train_seconds=sum(h['train_seconds']+h['val_seconds'] for h in hist))
    elif item['model']=='yolo26s':
        row.update(AP_primary=m.get('AP_primary_native_val'),AP50=m.get('AP50_native_val'),
                   peak_reserved_gb=m.get('peak_reserved_gb'),wall_or_train_seconds=m.get('wall_seconds'))
    else:
        v=m.get('val_metrics',{})
        hist=m.get('history',[])
        row.update(AP_primary=v.get('AP_primary'),AP50=v.get('AP50'),
                   peak_reserved_gb=max((t['peak_reserved_gb'] for t in m.get('timings',[])),default=None),
                   wall_or_train_seconds=sum(h.get('train_seconds',0)+h.get('validation_seconds',0) for h in hist),
                   stopped=m.get('stopped') or ('patience' if hist and len(hist)<100 else 'epoch_ceiling' if hist else None))
    return row


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--queue',required=True)
    p.add_argument('--summary',default='detector_runs.csv',help='CSV name under reports/skin_multicondition_v1')
    a=p.parse_args()
    summary=REPORT/a.summary
    queue=read_json(ROOT/a.queue)
    log_dir=REPORT/'queue_logs'
    log_dir.mkdir(parents=True,exist_ok=True)
    rows=[]
    for item in queue['runs']:
        check_lock()
        run_id=item['run_id']
        mpath=RUNS/run_id/'run_manifest.json'
        status=read_json(mpath)['status'] if mpath.exists() else None
        if status=='COMPLETE':
            rows.append(summarize(item,run_id)); continue
        attempts=[('first' if status is None else 'resume')]
        if status is None:
            attempts.append('resume')  # one resume if the first attempt dies after writing a checkpoint
        for phase in attempts:
            log=log_dir/f'{run_id}_{phase}_{now()[:19].replace(":","")}.log'
            print(now(),'START',run_id,phase,flush=True)
            with log.open('w',encoding='utf-8') as f:
                code=subprocess.run(command(item,run_id,phase),cwd=ROOT,stdout=f,stderr=subprocess.STDOUT).returncode
            status=read_json(mpath)['status'] if mpath.exists() else None
            print(now(),'END',run_id,phase,'exit',code,'status',status,flush=True)
            if status=='COMPLETE':
                break
            ckpt=(RUNS/run_id/'weights/last.pt').exists() or (RUNS/run_id/'weights/resume.pt').exists()
            if not ckpt:
                break
        rows.append(summarize(item,run_id))
        write_csv(summary,rows+[summarize(i,i['run_id']) for i in queue['runs'][len(rows):]],FIELDS)
    write_csv(summary,rows,FIELDS)
    print('queue finished',flush=True)


if __name__=='__main__':
    sys.exit(main())
