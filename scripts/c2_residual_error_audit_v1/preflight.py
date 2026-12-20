"""Step 0: lock the protocol (sha), hash every protected input before any new result, verify checkpoints/prediction caches.
python -m scripts.c2_residual_error_audit_v1.preflight"""
import subprocess
from .common import *


def main():
    RF.mkdir(parents=True, exist_ok=True)
    lockp = RF/'protocol_lock.json'
    if lockp.exists():
        lock = assert_protocol_locked()
        print('protocol already locked', lock['protocol_sha256'][:12])
    else:
        write_json(lockp, dict(status='LOCKED', at=now(), protocol=str(PROTOCOL.relative_to(ROOT)), protocol_sha256=sha(PROTOCOL),
                               note='locked before any new result of this round was computed'))
    pf = RF/'protected_files.json'
    if not pf.exists():
        hashes = {p.relative_to(ROOT).as_posix(): sha(p) for p in protected_list()}
        ck = {}
        for k, (p, v) in CKPT.items():
            got = sha(p)
            assert got == v, f'checkpoint hash mismatch {k}'
            ck[p.relative_to(ROOT).as_posix()] = got
        user = {p: sha(ROOT/p) for p in USER_MODIFIED if (ROOT/p).exists()}
        write_json(pf, dict(at=now(), hashes=hashes, checkpoints=ck, user_modified_worktree_files=user,
                            note='hashed before any new result; re-checked at the end; user-modified files are recorded and never touched'))
    st = protected_check()
    preds = {str(k): dict(path=str(p.relative_to(ROOT)), sha256=sha(p), expected=PRED_SHA[k], ok=sha(p) == PRED_SHA[k]) for k, p in PRED.items()}
    assert all(v['ok'] for v in preds.values())
    git = subprocess.run(['git', 'status', '--porcelain'], cwd=ROOT, capture_output=True, text=True).stdout.splitlines()
    write_json(RF/'preflight.json', dict(at=now(), protocol_sha256=sha(PROTOCOL), protected=st, prediction_files=preds,
                                         checkpoints={k: dict(path=str(p.relative_to(ROOT)), sha256=v, verified=True, loaded=False) for k, (p, v) in CKPT.items()},
                                         git_status_lines=len(git), storage=storage()))
    print('PREFLIGHT OK', st, flush=True)


if __name__ == '__main__':
    main()
