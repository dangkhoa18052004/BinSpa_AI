"""Shared paths, canonical labels, immutable writes and local GPU ownership."""
import csv
import hashlib
import json
import os
import subprocess
import sys
from contextlib import contextmanager
from datetime import datetime, timezone, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'datasets/skin_multicondition_v1'
REPORT = ROOT / 'reports/skin_multicondition_v1'
CONFIG = ROOT / 'configs/skin_multicondition_v1'
RUNS = ROOT / 'runs/skin_multicondition_v1'
LABELS = ['closed_comedo', 'open_comedo', 'papule', 'pustule', 'nodule',
          'melasma', 'atrophic_scar', 'hypertrophic_scar']
GROUPS = {'acne': list(range(5)), 'melasma': [5], 'scar': [6, 7]}
VERSION = 'skin_multicondition_v1'
sys.path.insert(0, str(ROOT / '.cache/skin_multicondition_v1/python'))


def now():
    return datetime.now(timezone(timedelta(hours=7))).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(''.join(json.dumps(r, ensure_ascii=False, allow_nan=False) + '\n' for r in rows), encoding='utf-8')


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def write_csv(path, rows, fields):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def command(args):
    r = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, encoding='utf-8', errors='replace')
    return {'command': args, 'exit_code': r.returncode, 'stdout': r.stdout, 'stderr': r.stderr}


def code_snapshot():
    files = sorted(p for base in ('scripts/skin_multicondition_v1', 'configs/skin_multicondition_v1',
                                  'tests/skin_multicondition_v1') for p in (ROOT / base).rglob('*')
                   if p.is_file() and '__pycache__' not in p.parts)
    hashes = {p.relative_to(ROOT).as_posix(): sha(p) for p in files}
    return {'files': hashes, 'sha256': hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()}


@contextmanager
def gpu_lock(run_id):
    """Exclusive atomic lock; detect stale PID reuse and existing external compute jobs."""
    import psutil
    RUNS.mkdir(parents=True, exist_ok=True)
    path = RUNS / 'gpu.lock'
    if path.exists():
        old = read_json(path)
        try:
            p = psutil.Process(old['pid'])
            live = abs(p.create_time() - old['process_created']) < 0.1
        except psutil.NoSuchProcess:
            live = False
        if live:
            raise RuntimeError(f'GPU lock is live: {old}')
        path.rename(RUNS / f"gpu.stale.{datetime.now().strftime('%Y%m%dT%H%M%S%f')}.json")
    query = command(['nvidia-smi', '--query-compute-apps=pid,process_name', '--format=csv,noheader'])
    if query['exit_code'] != 0:
        raise RuntimeError('Cannot inspect GPU processes: ' + query['stderr'])
    if query['stdout'].strip():
        raise RuntimeError('GPU already has compute processes: ' + query['stdout'])
    owner = {'pid': os.getpid(), 'process_created': psutil.Process().create_time(), 'run_id': run_id, 'at': now()}
    with path.open('x', encoding='utf-8') as f:
        json.dump(owner, f)
    try:
        yield owner
    finally:
        if path.exists() and read_json(path) == owner:
            path.unlink()
