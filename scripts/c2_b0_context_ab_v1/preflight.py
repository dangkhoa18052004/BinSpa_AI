"""CPU preflight: protected baseline (before any write), environment, source/init hashes, git status snapshot.
  python -m scripts.c2_b0_context_ab_v1.preflight"""
import subprocess
import sys
from .common import *


def main():
    for d in (RF, CF, UF):
        d.mkdir(parents=True, exist_ok=True)
    if not (RF/'protected_baseline.json').exists():
        write_json(RF/'protected_baseline.json', dict(at=now(), **protected_snapshot()))
    with session('cpu', 'preflight'):
        import torch
        import ultralytics
        uf = Path(ultralytics.__file__).parent
        git = subprocess.run(['git', 'status', '--porcelain'], cwd=ROOT, capture_output=True, text=True).stdout.splitlines()
        out = dict(at=now(), python=sys.version, torch=torch.__version__, cuda=torch.version.cuda, ultralytics=ultralytics.__version__,
                   gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                   ultralytics_sources={f: sha(uf/f) for f in ['engine/trainer.py', 'models/yolo/detect/train.py', 'data/dataset.py', 'data/augment.py',
                                                               'data/build.py', 'data/base.py', 'utils/loss.py', 'utils/torch_utils.py', 'data/utils.py']},
                   init=dict(path=rel(B0), sha256=sha(B0), expected=B0_SHA, ok=sha(B0) == B0_SHA),
                   design_lock=dict(path=rel(DESIGN), sha256=sha(DESIGN)),
                   rr_pool=dict(sha256=sha(RR_POOL), expected=RR_POOL_SHA, ok=sha(RR_POOL) == RR_POOL_SHA),
                   ft2_pool=dict(sha256=sha(FT2_POOL)),
                   trainer_source=dict(path='scripts/skin_multicondition_v1/train_recovery.py', sha256=sha(ROOT/'scripts/skin_multicondition_v1/train_recovery.py')),
                   git_status_lines=len(git), git_modified=[l for l in git if l.startswith(' M')],
                   storage=storage())
        assert out['init']['ok'] and out['rr_pool']['ok']
        write_json(RF/'preflight.json', out)
        print(json.dumps({k: out[k] for k in ['torch', 'ultralytics', 'gpu', 'init', 'storage']}, indent=1))


if __name__ == '__main__':
    main()
