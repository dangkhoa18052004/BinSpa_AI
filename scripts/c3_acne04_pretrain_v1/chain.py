"""Runs the remaining steps in order, each in its own process; stops at the first failure. Safe to start again: finished steps are skipped."""
import subprocess
from .common import *

def done(p): return (RF/p).exists()
def state(s): return read_json(RF/s/'training_summary.json')['status'] if done(f'{s}/training_summary.json') else None

def step(name, *args):
    print('STEP', name, now(), flush=True)
    with (UF/'chain_steps.log').open('a', encoding='utf8') as f:
        r = subprocess.run([str(PY), '-u', '-m', f'scripts.{VERSION}.{name}', *args], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    print('EXIT', name, args, r.returncode, now(), flush=True)
    if r.returncode: raise SystemExit(f'FAILED {name} {args}')

def wait_gpu():
    """infer refuses to start while another GPU app (a game, the demo) is open; wait instead of failing."""
    import time
    said = False
    while True:
        apps = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,process_name', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()
        if not apps: return
        if not said: print('WAITING for other GPU apps to close:', apps.replace('\n', ' | '), now(), flush=True); said = True
        time.sleep(30)

if __name__ == '__main__':
    ref = read_json(RF/'REFERENCE_REPRODUCTION.json'); assert ref['status'] == 'PASS'
    if not done('A_DECISION.json'): write_json(RF/'A_DECISION.json', dict(at=now(), A='REUSE', A_is_R=True, A_checkpoint_sha256=A_CKPT_SHA, evidence='REFERENCE_REPRODUCTION.json; QA_GPU.json C3_replay'))
    for s in ('stage1', 'arm_B'):
        if state(s) != 'COMPLETE': step('train', '--stage', s, *(['--resume'] if state(s) else []))
        # 2026-12-16: stage1_check (sanity only, gates nothing) moved out of the chain: its import of the historical backend replaces torch.load.
        # It runs after DECISION.json as stage1_epochs.py, which imports merge_trace from its original module.
    if not done('arm_B/inference_val.json'): wait_gpu(); step('infer', '--arm', 'B')
    if not done('DECISION.json'): step('evaluate', '--mode', 'final')
    print('CHAIN_COMPLETE', read_json(RF/'DECISION.json')['status'], flush=True)
