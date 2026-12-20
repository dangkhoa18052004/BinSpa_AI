"""Train (resuming after a crash, at most 6 tries without a newly finished epoch), then classify and evaluate. Safe to start again."""
import subprocess
from .common import *


def step(name, *args, env=None):
    print('STEP', name, now(), flush=True); r = subprocess.run([str(PY), '-u', '-m', f'scripts.{VERSION}.{name}', *args], cwd=ROOT, env={**os.environ, **(env or {})}).returncode
    print('EXIT', name, r, now(), flush=True); return r


if __name__ == '__main__':
    last = UF/'train/last.pt'; fails = 0
    while not (RF/'TRAINING.json').exists():
        before = last.stat().st_mtime if last.exists() else 0
        if step('train'):
            fails = fails+1 if (last.stat().st_mtime if last.exists() else 0) == before else 1
            if fails > 6: raise SystemExit('GIVING UP')
            time.sleep(60)
    for name, done, args in [('classify', 'PROBS_B9.json', ['B9']), ('evaluate', 'DECISION_B9.json', ['B9'])]:
        if not (RF/done).exists() and step(name, *args): raise SystemExit(f'FAILED {name}')
    print('ALL_DONE', now(), flush=True)
