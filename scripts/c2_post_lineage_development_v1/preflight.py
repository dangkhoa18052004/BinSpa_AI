"""Step 0: lock the protocol and hash every input before any new result.
python -m scripts.c2_post_lineage_development_v1.preflight
First run writes protocol_lock.json + preflight.json; later runs only verify."""
import shutil
import subprocess
from .common import *


def main():
    lock_path = RF/'protocol_lock.json'
    snap = protected_snapshot()
    missing = [p for p in input_files() if not p.exists()]
    assert not missing, f'missing inputs: {missing}'
    if not lock_path.exists():
        write_json(lock_path, dict(status='LOCKED', locked_at=now(), protocol=rel(PROTOCOL), protocol_sha256=sha(PROTOCOL),
                                   input_sha256=snap['inputs'], checkpoint_sha256=snap['checkpoints'],
                                   user_modified_sha256=snap['user_modified'], amendments=[],
                                   note='Locked before any E1/E2/E3 computation of this round.'))
        print('LOCKED', sha(PROTOCOL)[:12], len(snap['inputs']), 'inputs')
    lock = assert_locked()
    bad = [p for p, h in snap['inputs'].items() if lock['input_sha256'].get(p) != h]
    assert not bad, f'inputs changed since lock: {bad[:5]}'
    git = subprocess.run(['git', 'status', '--porcelain'], cwd=ROOT, capture_output=True, text=True).stdout.splitlines()
    write_json(RF/'preflight.json', dict(at=now(), protocol_sha256=lock['protocol_sha256'], inputs=len(snap['inputs']),
                                         checkpoints=snap['checkpoints'], user_modified=snap['user_modified'],
                                         git_status_lines=len(git), git_modified_tracked=[l for l in git if l.startswith(' M')],
                                         disk_free_GiB=shutil.disk_usage(ROOT).free/2**30, storage=storage()))
    print('PREFLIGHT OK', len(snap['inputs']), 'inputs')


if __name__ == '__main__':
    main()
