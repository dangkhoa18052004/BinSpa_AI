"""PIA-00: read-only preflight. GPU/jobs/disk/version, protected file hashes, task board."""
import platform
import sys
from .common import *


def protected_inventory():
    old = read_json(PILOT_R/'protected_files.json')['hashes']
    hashes = dict(old)
    size_mtime = {}
    roots = [PILOT_R, PILOT_C, ROOT/'scripts/full_train_lr_pilot_v1', PILOT_U, ROOT/'models/candidates', ROOT/'api',
             ROOT/'reports/skin_multicondition_v4', ROOT/'reports/skin_multicondition_v3_1', ROOT/'scripts/skin_multicondition_v1',
             ROOT/'scripts/skin_multicondition_v2', ROOT/'scripts/skin_multicondition_v4', ROOT/'scripts/optimization_stability_diagnostic',
             ROOT/'scripts/context_detail_diagnostic']
    for root in roots:
        for p in root.rglob('*'):
            if not p.is_file() or '__pycache__' in p.parts or p.suffix == '.tmp':
                continue
            if PILOT_U/'tensors' in p.parents or p.suffix == '.lock':
                st = p.stat()
                size_mtime[str(p)] = [st.st_size, st.st_mtime_ns]
            else:
                hashes[str(p)] = sha(p)
    for p in (DATA/'coco').glob('*.json'):
        hashes[str(p)] = sha(p)
    for p in (DATA/'yolo/images').rglob('*'):
        if p.is_file():
            st = p.stat()
            size_mtime[str(p)] = [st.st_size, st.st_mtime_ns]
    return hashes, size_mtime


def main():
    import psutil
    import torch
    import ultralytics
    import torchvision
    for p in [RP, CP, UP]:
        p.mkdir(parents=True, exist_ok=True)
    assert not (RP/'preflight.json').exists(), 'preflight already done; protected inventory must not be reset'
    task('PIA-00', 'IN_PROGRESS', 'Read plan/pilot report; inventory')
    with session('cpu', 'PIA-00_preflight'):
        agents = [str(p) for p in ROOT.glob('AGENTS*')]+[str(p) for p in ROOT.glob('CLAUDE*')]
        jobs = []
        own = {os.getpid()}|{p.pid for p in psutil.Process().parents()}|{p.pid for p in psutil.Process().children(recursive=True)}
        for pr in psutil.process_iter(['pid', 'name', 'cmdline', 'create_time']):
            if pr.pid in own:
                continue
            try:
                cmd = ' '.join(pr.info['cmdline'] or [])
            except Exception:
                continue
            if 'python' in (pr.info['name'] or '').lower() and ('scripts.' in cmd or 'train' in cmd) and pr.pid != os.getpid():
                jobs.append(dict(pid=pr.pid, cmdline=cmd[:300], create_time=pr.info['create_time']))
        gpu = command(['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory', '--format=csv,noheader'])
        lock = ROOT/'runs/skin_multicondition_v1/gpu.lock'
        hashes, size_mtime = protected_inventory()
        write_json(RP/'protected_files.json', dict(at=now(), note='Pilot protected list extended with pilot artifacts, candidates/serving, evaluators, val/train source; tensor caches and images by size+mtime', hashes=hashes, size_mtime=size_mtime))
        b0 = sha(B0)
        assert b0 == B0_SHA, 'B0 hash changed'
        manifest = read_json(PILOT_U/'candidate/run_manifest.json')
        c = sha(C)
        assert manifest['status'] == 'COMPLETE' and manifest['checkpoints']['final_live.pt'] == c
        assert read_json(PILOT_R/'validation/candidate/metrics.json')['weights_sha256'] == c
        pf = dict(at=now(), plan=str(ROOT/'docs/AGENT_EXECUTION_PLAN_POST_PILOT_INFERENCE_AUDIT.md'), plan_sha256=sha(ROOT/'docs/AGENT_EXECUTION_PLAN_POST_PILOT_INFERENCE_AUDIT.md'),
                  agents_files=agents or 'none found (no AGENTS.md/CLAUDE.md in repo root)',
                  pilot_report_read=[str(PILOT_R/'FINAL_REPORT.md'), str(PILOT_R/'RUNBOOK.md'), str(PILOT_C/'protocol.json')],
                  python=sys.version, platform=platform.platform(), torch=torch.__version__, cuda=torch.version.cuda, torchvision=torchvision.__version__,
                  ultralytics=ultralytics.__version__, gpu_name=torch.cuda.get_device_name(0), gpu_total_GiB=torch.cuda.get_device_properties(0).total_memory/2**30,
                  nvidia_smi=command(['nvidia-smi'])['stdout'], gpu_compute_apps=gpu['stdout'].strip(), gpu_lock_present=lock.exists(),
                  other_python_jobs=jobs, duplicate_job=bool(jobs) or bool(gpu['stdout'].strip()) or lock.exists(),
                  storage=storage(), disk_free_GiB={d: shutil.disk_usage(d).free/2**30 for d in ['E:\\', 'C:\\']}, limits=LIMITS,
                  B0=dict(path=str(B0), sha256=b0), C=dict(path=str(C), sha256=c, run_manifest_status=manifest['status'], run_manifest_checkpoint_sha256=manifest['checkpoints']['final_live.pt']),
                  serving_unchanged_check='api/ and models/candidates/ hashed into protected_files.json', protected_hashed=len(hashes), protected_size_mtime=len(size_mtime),
                  packages_upgraded=False, new_weights_downloaded=False, training=False, test_used=False)
        assert not pf['duplicate_job'], 'Duplicate GPU job/lock present: '+str(jobs)+gpu['stdout']
        write_json(RP/'preflight.json', pf)
    task('PIA-00', 'DONE', f'No duplicate job; GPU idle; B0/C hashes verified; {len(hashes)} hashed + {len(size_mtime)} size/mtime protected')
    print('PREFLIGHT OK', len(hashes), len(size_mtime), flush=True)


if __name__ == '__main__':
    main()
