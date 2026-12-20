"""C1-00 preflight: repo/env/GPU/disk, protected files (old rounds, checkpoints, data, serving), user in-progress files."""
import platform
import sys
from .common import *

READ = ['docs/AGENT_EXECUTION_PLAN_C1_VERIFICATION.md',
        'reports/b0_nb1_class_routing_v1/FINAL_REPORT.md', 'reports/b0_nb1_class_routing_v1/handoff.json', 'reports/b0_nb1_class_routing_v1/gates.json',
        'configs/b0_nb1_class_routing_v1/protocol.json', 'reports/b0_nb1_class_routing_v1/threshold_search/summary.json',
        'reports/b0_nb1_class_routing_v1/threshold_search/SYS_full/result.json', 'reports/post_pilot_inference_audit_v1/threshold_search/B0_P0_full/result.json',
        'scripts/b0_nb1_class_routing_v1/{common,route,evaluate,combine,raw_nb1,prepare}.py', 'scripts/skin_multicondition_v4/{gates,cache}.py',
        'scripts/post_pilot_inference_audit_v1/engine.py', 'models/candidates/skin_multicondition_v1_rr1/thresholds.json',
        'datasets/skin_multicondition_v1/{build.json,manifest.jsonl,coco/*.json}', 'reports/skin_multicondition_v1/{FINAL_REPORT.md,data_audit.json,final_evaluation/test_metrics.json}',
        'reports/skin_multicondition_v2/final_evaluation.md', 'reports/skin_multicondition_v3/{NEXT_STEPS.md,data_inventory.json,deferred_sources.md,*_audit.json}',
        'datasets/selfie_v1/{source_registry.json,split_manifest.json}', 'reports/selfie_v1/overlap_audit.json',
        'runs/skin_multicondition_v1/skin_multicondition_v1_rr_ft_B_s42_full_20261112_01/run_manifest.json',
        'runs/skin_multicondition_v1/skin_multicondition_v1_yolo26s_A_s44_full_20261111_01/run_manifest.json',
        'reports/skin_multicondition_v1/recall_recovery_v1/finetune_pool_qa.json', 'runs/nb1_parent_context_v1/train/run_manifest.json',
        'configs/nb1_parent_context_v1/pool_manifest.jsonl']


def main():
    import psutil
    import torch
    for p in [RR, CR, UR]:
        p.mkdir(parents=True, exist_ok=True)
    assert not (RR/'preflight.json').exists(), 'preflight already done'
    task('C1-00', 'IN_PROGRESS', 'preflight')
    with session('cpu', 'C1-00_preflight'):
        old = read_json(OLD/'protected_files.json')
        hashes, sm, drift = {}, dict(old['size_mtime']), []
        for p, h in old['hashes'].items():
            if Path(p).exists() and sha(p) == h:
                hashes[p] = h
            else:
                drift.append(p)
        sm_drift = [p for p, st in list(sm.items()) if not Path(p).exists() or [Path(p).stat().st_size, Path(p).stat().st_mtime_ns] != st]
        for p in sm_drift:
            sm.pop(p)
        roots = [OLD, OLD_CFG.parent, OLD_CODE, ROOT/'runs/b0_nb1_class_routing_v1', PPU/'P1/B0', ROOT/'api', ROOT/'models/candidates',
                 ROOT/'scripts/skin_multicondition_v4', ROOT/'scripts/post_pilot_inference_audit_v1', ROOT/'scripts/full_train_lr_pilot_v1',
                 ROOT/'scripts/skin_multicondition_v1/evaluation', DATA/'coco', ROOT/'reports/skin_multicondition_v1/final_evaluation']
        user = {}
        for f in USER_MODIFIED:
            user[str(ROOT/f)] = sha(ROOT/f)
        for root in roots:
            for p in root.rglob('*'):
                if p.is_file() and '__pycache__' not in p.parts and p.suffix not in ('.tmp', '.lock', '.pyc') and str(p) not in user:
                    hashes[str(p)] = sha(p)
        for p in [DATA/'manifest.jsonl', DATA/'build.json', B0, NB1, GATES]:
            hashes[str(p)] = sha(p)
        write_json(RR/'protected_files.json', dict(at=now(), hashes=hashes, size_mtime=sm, inherited_from=str(OLD/'protected_files.json'),
                                                    inherited_drift_excluded=drift, inherited_size_mtime_drift_excluded=sm_drift,
                                                    user_in_progress_not_asserted=user,
                                                    note='User in-progress files (git modified at start) are hashed for the record only; never written by this round.'))
        assert sha(B0) == B0_SHA and sha(NB1) == NB1_SHA
        git = command(['git', 'status', '--porcelain'])
        head = command(['git', 'rev-parse', 'HEAD'])
        gpu = command(['nvidia-smi', '--query-gpu=name,memory.total,memory.used,utilization.gpu,driver_version', '--format=csv,noheader'])
        apps = command(['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory', '--format=csv,noheader'])
        import ultralytics
        write_json(RR/'preflight.json', dict(
            at=now(), plan=str(PLAN), plan_sha256=sha(PLAN), project_root=str(ROOT), git_head=head['stdout'].strip(), git_status=git['stdout'].splitlines(),
            user_modified_files_at_start=USER_MODIFIED, read=READ,
            environment=dict(python=sys.version, platform=platform.platform(), torch=torch.__version__, cuda=torch.version.cuda, cuda_available=torch.cuda.is_available(),
                             ultralytics=ultralytics.__version__, device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None),
            gpu=gpu['stdout'].strip(), gpu_compute_apps=apps['stdout'].strip(), RAM_available_GiB=psutil.virtual_memory().available/2**30,
            storage=storage(), limits=LIMITS, protected=dict(hashed=len(hashes), size_mtime=len(sm), inherited_drift=len(drift), size_mtime_drift=len(sm_drift)),
            checkpoints=dict(B0=dict(path=str(B0), sha256=B0_SHA), NB1=dict(path=str(NB1), sha256=NB1_SHA)),
            training=False, serving_change=False, commit=False))
    task('C1-00', 'DONE', f'preflight.json; protected_files.json ({len(hashes)} hashes, {len(drift)} inherited drift excluded); B0/NB1 hashes verified')
    print('PREFLIGHT', len(hashes), 'drift', len(drift), drift[:5], 'sm_drift', len(sm_drift), flush=True)


if __name__ == '__main__':
    main()
