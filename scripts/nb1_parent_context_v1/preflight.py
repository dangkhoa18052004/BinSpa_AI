"""NB1-00: preflight (GPU/jobs/disk/RAM/versions), protected inventory, task board."""
import platform
import sys
from .common import *


def inventory():
    hashes = dict(read_json(PP/'protected_files.json')['hashes'])
    size_mtime = dict(read_json(PP/'protected_files.json')['size_mtime'])
    roots = [PP, ROOT/'configs/post_pilot_inference_audit_v1', ROOT/'scripts/post_pilot_inference_audit_v1', ROOT/'tests/post_pilot_inference_audit_v1',
             ROOT/'runs/post_pilot_inference_audit_v1', ROOT/'models/candidates', ROOT/'api', ROOT/'models/phase1/pretrained', ROOT/'configs/skin_multicondition_v1']
    for root in roots:
        for p in root.rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts and p.suffix not in ('.tmp', '.lock'):
                hashes[str(p)] = sha(p)
    return hashes, size_mtime


def main():
    import psutil
    import torch
    import ultralytics
    for p in [RN, CN, UN]:
        p.mkdir(parents=True, exist_ok=True)
    assert not (RN/'preflight.json').exists(), 'preflight already done; never reset protected inventory'
    task('NB1-00', 'IN_PROGRESS', 'preflight')
    with session('cpu', 'NB1-00_preflight'):
        own = {os.getpid()}|{p.pid for p in psutil.Process().parents()}
        jobs = []
        for pr in psutil.process_iter(['pid', 'name', 'cmdline']):
            if pr.pid in own:
                continue
            try:
                cmd = ' '.join(pr.info['cmdline'] or [])
            except Exception:
                continue
            if 'python' in (pr.info['name'] or '').lower() and ('scripts.' in cmd or 'train' in cmd):
                jobs.append(dict(pid=pr.pid, cmdline=cmd[:300]))
        gpu = command(['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory', '--format=csv,noheader'])
        lock = ROOT/'runs/skin_multicondition_v1/gpu.lock'
        hashes, size_mtime = inventory()
        write_json(RN/'protected_files.json', dict(at=now(), note='post-pilot protected set + post-pilot artifacts + candidates/serving + pretrained + V1 configs', hashes=hashes, size_mtime=size_mtime))
        assert sha(PRETRAINED) == PRETRAINED_SHA and sha(B0) == B0_SHA
        vm = psutil.virtual_memory()
        pf = dict(at=now(), plan=str(ROOT/'docs/AGENT_EXECUTION_PLAN_NB1.md'), plan_sha256=sha(ROOT/'docs/AGENT_EXECUTION_PLAN_NB1.md'),
                  agents_files=[str(p) for p in ROOT.glob('AGENTS*')] or 'none in repo root', read=['docs/AGENT_EXECUTION_PLAN_NB1.md', 'reports/post_pilot_inference_audit_v1/{FINAL_REPORT,TARGETED_AUDIT,NEW_BASELINE_DESIGN}.md', 'configs/skin_multicondition_v1/benchmark.yaml', 'scripts/skin_multicondition_v4/engine.py', 'scripts/skin_multicondition_v2/virtual_data.py'],
                  python=sys.version, platform=platform.platform(), torch=torch.__version__, cuda=torch.version.cuda, ultralytics=ultralytics.__version__,
                  gpu=torch.cuda.get_device_name(0), gpu_GiB=torch.cuda.get_device_properties(0).total_memory/2**30, gpu_compute_apps=gpu['stdout'].strip(),
                  gpu_lock_present=lock.exists(), other_jobs=jobs, RAM_total_GiB=vm.total/2**30, RAM_available_GiB=vm.available/2**30, cpu_count=os.cpu_count(),
                  storage=storage(), limits=LIMITS, pretrained=dict(path=str(PRETRAINED), sha256=PRETRAINED_SHA), B0=dict(path=str(B0), sha256=B0_SHA),
                  protected_hashed=len(hashes), protected_size_mtime=len(size_mtime), packages_upgraded=False, test_used=False)
        pf['duplicate_job'] = bool(jobs) or bool(gpu['stdout'].strip()) or lock.exists()
        write_json(RN/'preflight.json', pf)
        assert not pf['duplicate_job'], jobs
    task('NB1-00', 'DONE', f'No duplicate job; GPU idle; pretrained/B0 hashes OK; {len(hashes)} hashed + {len(size_mtime)} size/mtime protected')
    print('PREFLIGHT OK', flush=True)


if __name__ == '__main__':
    main()
