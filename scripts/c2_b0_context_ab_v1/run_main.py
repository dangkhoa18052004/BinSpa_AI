"""Sequential main runner (locked order A42, B42, B43, A43, A44, B44): per cell -> train (separate process) -> P0 inference
(separate process). One GPU process at a time. Computes NO metric. Budget pre-check before each run (AMENDMENT A9).
Interrupted run: resume only if the preflight resume check passed (lock['resume_allowed']); otherwise restart from B0 with a
new attempt name (A8). State: runs/c2_b0_context_ab_v1/runner_state.json.
  python -m scripts.c2_b0_context_ab_v1.run_main"""
import subprocess
import sys
from .common import *

PY = sys.executable
STATE = UF/'runner_state.json'


def call(mod, args, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, 'a', encoding='utf-8') as f:
        f.write(f'\n===== {now()} {mod} {args}\n')
        f.flush()
        r = subprocess.run([PY, '-m', f'scripts.c2_b0_context_ab_v1.{mod}']+args, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    return r.returncode


def main():
    lock = assert_locked()
    close_stale_sessions()
    st = read_json(STATE) if STATE.exists() else dict(at=now(), order=ORDER, cells={}, events=[])
    est = lock['estimates']
    for i, cell in enumerate(ORDER):
        c = st['cells'].setdefault(cell, dict(attempt=1, run=run_id(cell), train='PENDING', infer='PENDING'))
        if c['train'] == 'COMPLETE' and c['infer'] == 'PASS':
            continue
        rdir = UF/'train'/c['run']
        if c['train'] != 'COMPLETE':
            remaining_runs = sum(1 for x in ORDER[i:] if st['cells'].get(x, {}).get('train') != 'COMPLETE')
            remaining_inf = sum(1 for x in ORDER if st['cells'].get(x, {}).get('infer') != 'PASS')
            need = est['per_run_seconds']*1.10*remaining_runs+est['inference_seconds']*remaining_inf
            left = LIMITS['GPU_seconds']-used('gpu')
            disk = storage()
            if need > left or not disk['ok']:
                st['status'] = 'INCOMPLETE_RESOURCE'
                st['events'].append(dict(at=now(), cell=cell, event='budget_stop', need_seconds=need, left_seconds=left, storage=disk))
                write_json(STATE, st)
                print('INCOMPLETE_RESOURCE', cell, need, left, disk, flush=True)
                return
            args = ['--cell', cell, '--mode', 'main', '--attempt', str(c['attempt'])]
            if rdir.exists():
                m = read_json(rdir/'run_manifest.json')
                if m['status'] == 'COMPLETE':
                    c['train'] = 'COMPLETE'
                elif lock.get('resume_allowed') and (UF/'resume_slot'/'resume_owner.json').exists() and read_json(UF/'resume_slot'/'resume_owner.json')['run'] == c['run']:
                    args.append('--resume')
                    st['events'].append(dict(at=now(), cell=cell, event='resume', from_status=m['status']))
                else:
                    st['events'].append(dict(at=now(), cell=cell, event='restart_from_B0', archived_run=c['run'], from_status=m['status']))
                    c['attempt'] += 1
                    c['run'] = run_id(cell)+f"_attempt{c['attempt']}"
                    args = ['--cell', cell, '--mode', 'main', '--attempt', str(c['attempt'])]
            if c['train'] != 'COMPLETE':
                c['train'] = 'RUNNING'
                write_json(STATE, st)
                t = time.monotonic()
                rc = call('trainer', args, UF/'logs'/f'{cell}.log')
                m = read_json(UF/'train'/c['run']/'run_manifest.json')
                c['train'] = 'COMPLETE' if rc == 0 and m['status'] == 'COMPLETE' else m['status']
                c['train_seconds'] = time.monotonic()-t
                st['events'].append(dict(at=now(), cell=cell, event='train_end', rc=rc, status=c['train'], seconds=c['train_seconds']))
                write_json(STATE, st)
                if c['train'] != 'COMPLETE':
                    st['status'] = 'STOPPED_TRAIN_FAILURE'
                    write_json(STATE, st)
                    print('TRAIN FAILED', cell, c, flush=True)
                    return
        if c['infer'] != 'PASS':
            rc = call('infer', ['--cell', cell], UF/'logs'/f'{cell}_infer.log')
            qa = UF/'predictions'/cell/'inference_qa.json'
            c['infer'] = read_json(qa)['status'] if rc == 0 and qa.exists() else 'FAIL'
            st['events'].append(dict(at=now(), cell=cell, event='infer_end', rc=rc, status=c['infer']))
            write_json(STATE, st)
            if c['infer'] != 'PASS':
                st['status'] = 'STOPPED_INFER_FAILURE'
                write_json(STATE, st)
                print('INFER FAILED', cell, flush=True)
                return
        print(now(), 'CELL DONE', cell, c, flush=True)
    st['status'] = 'ALL_COMPLETE'
    st['finished_at'] = now()
    write_json(STATE, st)
    print('ALL_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
