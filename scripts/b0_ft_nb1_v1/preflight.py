"""FT-00 preflight: repo, environment (must equal NB1's), GPU, disk, protected files, user in-progress files."""
import platform
import sys
from .common import *


def main():
    import psutil
    import torch
    import ultralytics
    for p in [RF, CF, UF]:
        p.mkdir(parents=True, exist_ok=True)
    assert not (RF/'preflight.json').exists(), 'preflight already done'
    task('FT-00', 'IN_PROGRESS', 'preflight')
    with session('cpu', 'FT-00_preflight'):
        bad = {p: sha(ROOT/p) for p, h in EXPECTED.items() if sha(ROOT/p) != h}
        assert not bad, f'input hash drift (investigate provenance): {bad}'
        old = read_json(C1V/'protected_files.json')
        hashes = {p: h for p, h in old['hashes'].items() if Path(p).exists() and sha(p) == h}
        drift = [p for p in old['hashes'] if p not in hashes]
        sm = {p: st for p, st in old['size_mtime'].items() if Path(p).exists() and [Path(p).stat().st_size, Path(p).stat().st_mtime_ns] == st}
        user = {str(ROOT/f): sha(ROOT/f) for f in USER_MODIFIED}
        for root in [C1V, ROOT/'configs/c1_verification_v1', ROOT/'scripts/c1_verification_v1', ROOT/'runs/c1_verification_v1', NB1R, NB1C, NB1S, NB1U/'train',
                     ROOT/'scripts/full_train_lr_pilot_v1', PILOT_R/'validation', PP/'threshold_search']:
            for p in root.rglob('*'):
                if p.is_file() and '__pycache__' not in p.parts and p.suffix not in ('.tmp', '.lock', '.pyc') and str(p) not in user:
                    hashes[str(p)] = sha(p)
        for p in [B0, NB1, PRETRAINED, GATES, FOLDS]:
            hashes[str(p)] = sha(p)
        write_json(RF/'protected_files.json', dict(at=now(), hashes=hashes, size_mtime=sm, inherited_from=str(C1V/'protected_files.json'), inherited_drift_excluded=drift,
                                                    user_in_progress_not_asserted=user, note='user files hashed for the record only; never written'))
        nb1env = read_json(NB1R/'preflight.json')
        env = dict(python=sys.version, platform=platform.platform(), torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                   ultralytics=ultralytics.__version__, numpy=__import__('numpy').__version__, cv2=__import__('cv2').__version__, device=torch.cuda.get_device_name(0))
        nb1_run = read_json(NB1U/'train/run_manifest.json')
        git = command(['git', 'status', '--porcelain'])
        gpu = command(['nvidia-smi', '--query-gpu=name,memory.total,memory.used,utilization.gpu,driver_version', '--format=csv,noheader'])
        apps = command(['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory', '--format=csv,noheader'])
        write_json(RF/'preflight.json', dict(
            at=now(), plan_sha256=sha(PLAN), git_head=command(['git', 'rev-parse', 'HEAD'])['stdout'].strip(), git_status_initial=git['stdout'].splitlines(),
            user_modified_files=USER_MODIFIED, environment=env, NB1_preflight_environment={k: nb1env[k] for k in ['python', 'torch', 'cuda', 'ultralytics']},
            environment_equal_NB1={k: env[k] == nb1env[k] for k in ['python', 'torch', 'cuda', 'ultralytics']},
            gpu=gpu['stdout'].strip(), gpu_compute_apps=apps['stdout'].strip(), RAM_available_GiB=psutil.virtual_memory().available/2**30, storage=storage(), limits=LIMITS,
            input_hashes_verified=EXPECTED, protected=dict(hashed=len(hashes), size_mtime=len(sm), inherited_drift=len(drift)),
            budget_feasible=dict(NB1_train_session_h=nb1_run['session_seconds']/3600, estimate_note='final estimate from FT-05 dry-run'),
            serving_change=False, test_rerun=False, commit=False))
    task('FT-00', 'DONE', f'preflight.json; protected_files.json ({len(hashes)} hashes); input hashes match plan 4.1; Ultralytics {ultralytics.__version__}')
    print('PREFLIGHT', len(hashes), drift[:3], env, flush=True)


if __name__ == '__main__':
    main()
