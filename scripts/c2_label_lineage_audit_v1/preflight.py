"""Step 0: lock protocol sha, hash every protected input and checkpoint before any new result.
python -m scripts.c2_label_lineage_audit_v1.preflight"""
import subprocess
from .common import *


def main():
    RF.mkdir(parents=True, exist_ok=True)
    lockp = RF/'protocol_lock.json'
    if lockp.exists():
        lock = assert_protocol_locked()
        print('protocol already locked', lock['protocol_sha256'][:12])
    else:
        write_json(lockp, dict(status='LOCKED', at=now(), protocol=str(PROTOCOL.relative_to(ROOT)), protocol_sha256=sha(PROTOCOL), addenda=[],
                               note='locked before any new result of this round was computed; pre-lock structural observations are disclosed inside the protocol'))
    pf = RF/'protected_files.json'
    if not pf.exists():
        with cpu_session('preflight_hash'):
            hashes = {p.relative_to(ROOT).as_posix(): sha(p) for p in protected_list()}
            ck = {}
            for k, (p, v) in CKPT.items():
                got = sha(p)
                assert got == v, f'checkpoint hash mismatch {k}'
                ck[p.relative_to(ROOT).as_posix()] = got
            user = {p: sha(ROOT/p) for p in USER_MODIFIED if (ROOT/p).exists()}
            write_json(pf, dict(at=now(), hashes=hashes, checkpoints=ck, user_modified_worktree_files=user,
                                note='hashed before any new result; re-checked at the end; checkpoints hashed only, never loaded'))
    st = protected_check()
    assert sha(POOL) == POOL_SHA
    git = subprocess.run(['git', 'status', '--porcelain'], cwd=ROOT, capture_output=True, text=True).stdout.splitlines()
    write_json(RF/'preflight.json', dict(at=now(), protocol_sha256=sha(PROTOCOL), protected=st, pool_sha256_ok=True,
                                         checkpoints={k: dict(path=str(p.relative_to(ROOT)), sha256=v, verified=True, loaded=False) for k, (p, v) in CKPT.items()},
                                         git_status_lines=len(git), storage=storage()))
    print('PREFLIGHT OK', st, flush=True)


if __name__ == '__main__':
    main()
