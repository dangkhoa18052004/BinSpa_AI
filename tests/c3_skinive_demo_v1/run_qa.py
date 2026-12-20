"""Reproducible offline QA receipt. No model, no GPU, no real provider calls."""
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


# The user asked (2026-11-27) to add the Skinive second opinion to the demo UI; these two protected files now change on purpose.
INTENDED_CHANGES = {'api/demo.html', 'api/server.py'}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def tree(folder):
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted((ROOT / folder).rglob('*'))
            if p.is_file() and '__pycache__' not in p.parts}


def main():
    start = time.perf_counter()
    report = ROOT / 'reports/c3_skinive_demo_v1'
    report.mkdir(parents=True, exist_ok=True)
    before = {f: tree(f) for f in ('api/candidates/c3_perfect_skin_v1', 'api/candidates/c3_s1t1_local_demo_v1',
                                   'scripts/c3_s1t1_local_demo_v1', 'configs/c3_s1t1_local_demo_v1')}
    ledger_before = (ROOT / 'runs/c3_perfect_skin_v1/smoke_budget.json')
    ledger_before = digest(ledger_before) if ledger_before.exists() else None
    output = io.StringIO()
    suite = unittest.defaultTestLoader.loadTestsFromNames(['tests.c3_skinive_demo_v1.test_gateway', 'tests.c3_skinive_demo_v1.test_derm_probe',
                                                       'tests.c3_skinive_demo_v1.test_derm_ui'])
    result = unittest.TextTestRunner(stream=output, verbosity=2).run(suite)
    (report / 'offline_tests.txt').write_text(output.getvalue(), encoding='utf-8')
    node = subprocess.run(['node', 'tests/c3_skinive_demo_v1/test_frontend.cjs'], cwd=ROOT, capture_output=True,
                          text=True, encoding='utf-8')
    frontend = json.loads(node.stdout.strip().splitlines()[-1]) if node.returncode == 0 else {'status': 'FAIL', 'stderr': node.stderr[-800:]}
    protected = json.loads((ROOT / 'reports/c3_s1t1_local_demo_v1/protected_files.json').read_text(encoding='utf-8'))['hashes']
    changed_files = [p for p, expected in protected.items() if digest(ROOT / p) != expected]
    mismatches = [p for p in changed_files if p not in INTENDED_CHANGES]
    after = {f: tree(f) for f in before}
    changed = [f for f in before if before[f] != after[f]]
    ledger_after = ROOT / 'runs/c3_perfect_skin_v1/smoke_budget.json'
    ledger_after = digest(ledger_after) if ledger_after.exists() else None
    skinive_ledger = ROOT / 'runs/c3_skinive_demo_v1/scan_ledger.json'
    ok = result.wasSuccessful() and frontend.get('status') == 'PASS' and not mismatches and not changed and ledger_before == ledger_after
    receipt = dict(at=datetime.now(timezone(timedelta(hours=7))).isoformat(timespec='seconds'),
                   status='PASS' if ok else 'FAIL', offline_tests=result.testsRun, errors=len(result.errors),
                   failures=len(result.failures), frontend_checks=len(frontend.get('checks', [])), frontend_status=frontend.get('status'),
                   actual_provider_requests=0, network='requests.Session.request patched to fail; injected transport; fixture host *.invalid',
                   gpu_used=False, real_skinive_ledger_exists=skinive_ledger.exists(),
                   perfect_ledger_unchanged=ledger_before == ledger_after,
                   historical_protected_files=len(protected), protected_mismatches=mismatches,
                   protected_intentionally_changed=sorted(set(changed_files) & INTENDED_CHANGES),
                   reused_trees_unchanged=not changed, reused_tree_file_counts={k: len(v) for k, v in after.items()},
                   elapsed_s=round(time.perf_counter() - start, 3),
                   browser_visual_qa='PENDING (NodeVM DOM contract only)')
    (report / 'offline_qa.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    print(json.dumps(receipt, indent=2))
    raise SystemExit(0 if ok else 1)


if __name__ == '__main__':
    main()
