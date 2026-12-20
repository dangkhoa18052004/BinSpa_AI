"""Reproducible offline QA receipt. No model or real provider calls."""
import hashlib
import io
import json
import subprocess
import sys
import time
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    start = time.perf_counter()
    output = io.StringIO()
    suite = unittest.defaultTestLoader.discover(str(Path(__file__).parent), pattern='test_gateway.py')
    result = unittest.TextTestRunner(stream=output, verbosity=2).run(suite)
    report = ROOT/'reports/c3_perfect_skin_v1'
    report.mkdir(parents=True, exist_ok=True)
    (report/'offline_tests.txt').write_text(output.getvalue(), encoding='utf-8')
    node = subprocess.run(['node', 'tests/c3_perfect_skin_v1/test_frontend.cjs'], cwd=ROOT, capture_output=True, text=True, encoding='utf-8')
    print(node.stdout)
    if node.returncode:
        print(node.stderr)
    protected = json.loads((ROOT/'reports/c3_s1t1_local_demo_v1/protected_files.json').read_text(encoding='utf-8'))['hashes']
    mismatches = [p for p, expected in protected.items() if digest(ROOT/p) != expected]
    # The existing demo implementation and bundle are inventoried, not modified.
    existing = {}
    for folder in ('api/candidates/c3_s1t1_local_demo_v1', 'scripts/c3_s1t1_local_demo_v1', 'configs/c3_s1t1_local_demo_v1'):
        for p in (ROOT/folder).rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts:
                existing[p.relative_to(ROOT).as_posix()] = digest(p)
    receipt = dict(at=datetime.now(timezone(timedelta(hours=7))).isoformat(),
                   status='PASS' if result.wasSuccessful() and not node.returncode and not mismatches else 'FAIL',
                   offline_tests=result.testsRun, errors=len(result.errors), failures=len(result.failures),
                   actual_provider_requests=0, gpu_used_by_offline_tests=False,
                   elapsed_s=round(time.perf_counter()-start, 3),
                   historical_protected_files=len(protected), protected_mismatches=mismatches,
                   existing_demo_hashes=existing, browser_visual_qa='PENDING: native pipe and browser host unavailable')
    (report/'offline_qa.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in receipt.items() if k != 'existing_demo_hashes'}, indent=2))
    raise SystemExit(0 if receipt['status'] == 'PASS' else 1)


if __name__ == '__main__':
    main()
