"""Both seeds to the end (train resumes after a crash, at most 6 tries without a new epoch), then the summary. Safe to start again."""
import ctypes
import os
import subprocess
import time
from .bind import *
from scripts.c3_classifier_b_v1.common import PY, now


def step(*args):
    print('STEP', *args, now(), flush=True); r = subprocess.run([str(PY), '-u', '-m', f'scripts.{VERSION}.{args[0]}', *map(str, args[1:])], cwd=ROOT).returncode
    print('EXIT', *args, r, now(), flush=True); return r


if __name__ == '__main__':
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)  # no sleep while this process lives
    for s in SEEDS:
        rf, last, fails = REP/f'seed_{s}', RUN/f'seed_{s}/train/last.pt', 0
        while not (rf/'TRAINING.json').exists():
            before = last.stat().st_mtime if last.exists() else 0
            if step('step', s, 'train'):
                fails = fails+1 if (last.stat().st_mtime if last.exists() else 0) == before else 1
                if fails > 6: raise SystemExit(f'GIVING UP {s}')
                time.sleep(60)
        for name, done in [('classify', 'PROBS_B9.json'), ('evaluate', 'DECISION_B9.json')]:
            if not (rf/done).exists() and step('step', s, name): raise SystemExit(f'FAILED {s} {name}')
    if not (REP/'summary/DECISION.json').exists() and step('summary'): raise SystemExit('FAILED summary')
    print('ALL_DONE', now(), flush=True)
