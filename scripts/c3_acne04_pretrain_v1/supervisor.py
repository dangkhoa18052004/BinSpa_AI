"""Keeps the chain going until DECISION.json exists. Only ever touches processes whose command line names this experiment.

Every minute: chain or a step alive -> leave it (kill a training step only after 30 minutes with no new log line, seen while awake).
Nothing alive and not finished -> tidy half-written files (moved aside, never deleted) and start the chain, which resumes from last.pt.
Gives up after 6 restarts in a row without progress, so a real bug cannot loop forever. Asks Windows not to idle-sleep while it runs.
"""
import ctypes
import subprocess
import psutil
from .common import *

MOD = f'scripts.{VERSION}.'
LOG = UF/'supervisor.log'
DETACHED = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP


def log(*a):
    with LOG.open('a', encoding='utf8') as f: print(now(), *a, file=f, flush=True)


def procs(*names):
    out = []
    for p in psutil.process_iter(['pid', 'cmdline']):
        c = p.info['cmdline'] or []
        if any(MOD+n in c for n in names): out.append(p)
    return out


def progress():
    """Anything that grows as work completes."""
    files = [p for s in ('stage1', 'arm_B') for p in [UF/s/'train/last.pt', RF/s/'inference_val.json']]+[RF/'STAGE1_ACNE04_VAL.json', RF/'DECISION.json']
    done = [read_json(RF/s/'training_summary.json').get('last_saved_call', 0) for s in ('stage1', 'arm_B') if (RF/s/'training_summary.json').exists()]
    return (sum(p.exists() for p in files), tuple(done))


def aside(p):
    if p.exists():
        q = p.with_name(f'{p.name}.aborted_{int(time.time())}'); p.rename(q); log('moved aside', p.name, '->', q.name)


def tidy():
    for s in ('stage1', 'arm_B'):
        summ, run = RF/s/'training_summary.json', UF/s/'train'
        if not summ.exists() or read_json(summ)['status'] == 'COMPLETE': continue
        if not (run/'last.pt').exists():                       # stopped before the first save: start this stage again
            aside(summ); aside(run/'steps.jsonl'); continue
        f = run/'steps.jsonl'; lines = f.read_text(encoding='utf8').split('\n'); good = []
        for l in lines:
            if not l.strip(): continue
            try: json.loads(l)
            except ValueError: log('dropped a half-written log line'); break
            good.append(l)
        if len(good) != sum(bool(l.strip()) for l in lines): f.write_text('\n'.join(good)+'\n', encoding='utf8')
    if not (RF/'arm_B/inference_val.json').exists():
        aside(UF/'arm_B/raw'); aside(UF/'qa/infer_A_repro'); aside(UF/'gpu_owner.json')


def main():
    me = os.getpid(); parent = os.getppid()
    others = [p.pid for p in procs('supervisor') if p.pid not in (me, parent)]; assert not others, f'supervisor already running: {others}'
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)   # no idle sleep while this process lives
    log('supervisor started', me); fails = 0; last = progress(); size, still = None, 0
    while not (RF/'DECISION.json').exists():
        if procs('chain', 'train', 'stage1_check', 'infer', 'evaluate'):
            tr = procs('train'); cur = tuple((UF/s/'train/steps.jsonl').stat().st_size if (UF/s/'train/steps.jsonl').exists() else 0 for s in ('stage1', 'arm_B'))
            still = still+1 if tr and cur == size else 0; size = cur
            if still >= 30:
                log('training produced nothing for 30 minutes; stopping it so it can resume', [p.pid for p in tr]); still = 0
                for p in tr:
                    try: p.kill()
                    except psutil.NoSuchProcess: pass
            time.sleep(60); continue
        cur = progress(); fails = fails+1 if cur == last else 1; last = cur
        if fails > 6: log('GIVING UP: 6 restarts without progress; see chain_steps.log'); raise SystemExit(1)
        time.sleep(20 if fails == 1 else 120)
        if (RF/'DECISION.json').exists() or procs('chain', 'train', 'stage1_check', 'infer', 'evaluate'): continue
        tidy(); log('restarting chain, attempt', fails, 'progress', cur)
        with (UF/'chain.log').open('a', encoding='utf8') as f:
            subprocess.Popen([str(PY), '-u', '-m', MOD+'chain'], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, creationflags=DETACHED)
        time.sleep(60)
    log('FINISHED', read_json(RF/'DECISION.json')['status'])


if __name__ == '__main__':
    main()
