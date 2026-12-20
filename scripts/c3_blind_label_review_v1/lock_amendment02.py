"""Create a new, exclusive Amendment 02 lock after synthetic tests; no answer discovery/read.

python scripts/c3_blind_label_review_v1/lock_amendment02.py --test-results <scratch>/TEST_RESULTS.json
Only explicit historical protocol/build inputs are hashed. No GPU, model or network imports.
"""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RF = ROOT/'reports/c3_blind_label_review_v1'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def write_new(path, data):
    with path.open('x', encoding='utf8', newline='\n') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write('\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--test-results', required=True)
    args = ap.parse_args()
    targets = [RF/name for name in ('AMENDMENT_02_TEST_RESULTS.json', 'AMENDMENT_02_VERIFICATION.json', 'ANALYSIS_LOCK_AMENDMENT_02.json')]
    if any(p.exists() for p in targets):
        raise RuntimeError('REFUSED: Amendment 02 output already exists; never overwrite a lock or evidence')
    if any((RF/name).exists() for name in ('analysis', 'analysis_amendment02')):
        raise RuntimeError('REFUSED: real analysis output already exists')
    tests_path = Path(args.test_results).resolve()
    if ROOT/'reports' in tests_path.parents:
        raise RuntimeError('REFUSED: tests must come from separate scratch data')
    tests = read(tests_path)
    if tests['data'] != 'SYNTHETIC_ONLY' or tests['n'] != 19 or tests['failed'] != 0:
        raise RuntimeError('REFUSED: expected all 19 synthetic tests to pass')
    for name, expected in tests['tested_files'].items():
        if sha(ROOT/name) != expected:
            raise RuntimeError(f'REFUSED: source changed since tests: {name}')
    old_lock = read(RF/'ANALYSIS_LOCK.json')
    build = read(RF/'BUILD_MANIFEST.json')
    protocol = read(RF/'PROTOCOL_LOCK.json')
    expected = dict(old_lock['files'])
    def merge(entries):
        for name, digest in entries.items():
            if name in expected and expected[name] != digest:
                raise RuntimeError(f'REFUSED: conflicting historical hashes: {name}')
            expected[name] = digest
    merge({f'reports/c3_blind_label_review_v1/{name}': h for name, h in build['files'].items()})
    merge(build['code_and_configs'])
    merge(protocol['protocol'])
    merge(protocol['inputs'])
    bad = [name for name, h in expected.items() if not (ROOT/name).is_file() or sha(ROOT/name) != h]
    if bad:
        raise RuntimeError(f'REFUSED: historical artifacts differ: {bad}')
    now = datetime.now(timezone.utc).astimezone(timezone(timedelta(hours=7))).isoformat()
    verification = dict(verified_at=now, status='VERIFIED_UNCHANGED', historical_files_checked=len(expected),
        review_package_files_checked=sum('/goi_review_mu/' in name for name in expected),
        real_answers_read=False, real_analysis_run=False, gpu=False, training=False, cloud=False,
        note='Only explicit prior build/protocol artifacts were hashed. No answer files were discovered, read or filled.',
        prior_analysis_lock=dict(path='reports/c3_blind_label_review_v1/ANALYSIS_LOCK.json', sha256=sha(RF/'ANALYSIS_LOCK.json')),
        prior_build_manifest=dict(path='reports/c3_blind_label_review_v1/BUILD_MANIFEST.json', sha256=sha(RF/'BUILD_MANIFEST.json')))
    new_files = [
        'scripts/c3_blind_label_review_v1/analyze_amendment02.py',
        'scripts/c3_blind_label_review_v1/test_amendment02.py',
        'scripts/c3_blind_label_review_v1/lock_amendment02.py',
        'configs/c3_blind_label_review_v1/AMENDMENT_02.json',
        'reports/c3_blind_label_review_v1/AMENDMENT_02.md',
        'reports/c3_blind_label_review_v1/HANDOVER_AMENDMENT_02.md',
        'reports/c3_blind_label_review_v1/ANALYSIS_LOCK.json',
        'reports/c3_blind_label_review_v1/BUILD_MANIFEST.json',
    ]
    # Resolve/verify all source paths before creating any new evidence.
    expected.update({name: sha(ROOT/name) for name in new_files})
    write_new(targets[0], tests)
    write_new(targets[1], verification)
    for p in targets[:2]:
        expected[p.relative_to(ROOT).as_posix()] = sha(p)
    lock = dict(version='AMENDMENT_02', locked_at=now,
        statement='Locked before any real answers were received/read in this task; only synthetic tests were analysed. This lock supplements, never overwrites, the historical lock.',
        supersedes_analysis_entrypoint='scripts/c3_blind_label_review_v1/analyze.py',
        active_analysis_entrypoint='scripts/c3_blind_label_review_v1/analyze_amendment02.py',
        parents={name: sha(ROOT/name) for name in [
            'reports/c3_blind_label_review_v1/ANALYSIS_LOCK.json',
            'reports/c3_blind_label_review_v1/PROTOCOL_LOCK.json',
            'configs/c3_blind_label_review_v1/PROTOCOL.json',
            'configs/c3_blind_label_review_v1/AMENDMENT_01.json']},
        tests=dict(command='python scripts/c3_blind_label_review_v1/test_amendment02.py --workdir <new scratch directory>',
                   results='reports/c3_blind_label_review_v1/AMENDMENT_02_TEST_RESULTS.json', passed=19, failed=0, data='SYNTHETIC_ONLY'),
        state='READY_TO_RECEIVE_ANSWERS', files=dict(sorted(expected.items())))
    write_new(targets[2], lock)
    print(json.dumps(dict(status=lock['state'], locked_files=len(expected), verification=verification), ensure_ascii=True, indent=2))


if __name__ == '__main__':
    main()
