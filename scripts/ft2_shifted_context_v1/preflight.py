"""F2-00 preflight: sources read, input hashes (incl. FT2 pool/schedule vs design_lock/schedule_summary), environment (= FT1/NB1),
GPU, disk, protected files (inherits FT1 list + FT1 and FT2-design artifacts), user in-progress files recorded only."""
import platform
import sys
from .common import *

READ = ['docs/AGENT_EXECUTION_PLAN_B0_FT_NB1.md', 'reports/b0_ft_nb1_v1/FINAL_REPORT.md', 'reports/b0_ft_nb1_v1/coverage_audit.json', 'reports/b0_ft_nb1_v1/training_lock.json',
        'reports/b0_ft_nb1_v1/evaluation_lock.json', 'configs/b0_ft_nb1_v1/protocol.json', 'runs/b0_ft_nb1_v1/train/run_manifest.json',
        'reports/ft2_coverage_design_v1/DATA_DESIGN.md', 'reports/ft2_coverage_design_v1/FINAL_REPORT.md', 'reports/ft2_coverage_design_v1/FT2_TRAIN_DESIGN.md',
        'reports/ft2_coverage_design_v1/design_lock.json', 'reports/ft2_coverage_design_v1/schedule_summary.json', 'reports/ft2_coverage_design_v1/comparison.json',
        'configs/ft2_coverage_design_v1/design_rules.json', 'configs/ft2_coverage_design_v1/pool_manifest.jsonl', 'configs/ft2_coverage_design_v1/sample_order.jsonl',
        'scripts/b0_ft_nb1_v1/*.py', 'scripts/nb1_parent_context_v1/{data,engine,schedule,checks,common}.py', 'scripts/full_train_lr_pilot_v1/search.py',
        'scripts/skin_multicondition_v4/{cache,objective,gates}.py', 'scripts/post_pilot_inference_audit_v1/engine.py']


def main():
    import psutil
    import torch
    import ultralytics
    for p in [RF, CF, UF]:
        p.mkdir(parents=True, exist_ok=True)
    assert not (RF/'preflight.json').exists(), 'preflight already done'
    task('F2-00', 'IN_PROGRESS', 'preflight')
    with session('cpu', 'F2-00_preflight'):
        bad = {p: sha(ROOT/p) for p, h in EXPECTED.items() if sha(ROOT/p) != h}
        assert not bad, f'input hash drift (investigate provenance): {bad}'
        dl, ss = read_json(DR/'design_lock.json'), read_json(DR/'schedule_summary.json')
        design_match = dict(pool_vs_design_lock=dl['pool_sha256'] == POOL_SHA == sha(DC/'pool_manifest.jsonl'), order_vs_schedule_summary=ss['order_sha256'] == ORDER_SHA == sha(DC/'sample_order.jsonl'),
                            schedule_summary_pool=ss['pool_sha256'] == POOL_SHA, rules_vs_design_lock=dl['rules_sha256'] == sha(DC/'design_rules.json'))
        assert all(design_match.values()), design_match
        ft1h = read_json(FT1R/'handoff.json')['hashes']
        ft1_match = dict(final_EMA=ft1h['FT1_final_EMA'] == FT1_SHA, protocol=ft1h['protocol'] == FT1_PROTOCOL_SHA, predictions=ft1h['FT1_predictions'] == FT1_PRED_SHA)
        assert all(ft1_match.values()), ft1_match
        old = read_json(FT1R/'protected_files.json')
        hashes = {p: h for p, h in old['hashes'].items() if Path(p).exists() and sha(p) == h}
        drift = [p for p in old['hashes'] if p not in hashes]
        sm = {p: st for p, st in old.get('size_mtime', {}).items() if Path(p).exists() and [Path(p).stat().st_size, Path(p).stat().st_mtime_ns] == st}
        user = {str(ROOT/f): sha(ROOT/f) for f in USER_MODIFIED}
        for root in [FT1R, FT1C, FT1S, FT1U, DR, DC, DS, C1R, ROOT/'configs/b0_nb1_class_routing_v1', ROOT/'models/candidates', ROOT/'api']:
            for p in root.rglob('*'):
                if p.is_file() and '__pycache__' not in p.parts and p.suffix not in ('.tmp', '.lock', '.pyc') and str(p) not in user:
                    hashes[str(p)] = sha(p)
        for p in [B0, NB1, FT1, PRETRAINED, GATES, FOLDS, DATA/'coco/train.json', DATA/'coco/val.json', DATA/'coco/test.json']:
            hashes[str(p)] = sha(p)
        write_json(RF/'protected_files.json', dict(at=now(), hashes=hashes, size_mtime=sm, inherited_from=str(FT1R/'protected_files.json'), inherited_drift_excluded=drift,
                                                    user_in_progress_not_asserted=user, note='user files hashed for the record only; never written'))
        ft1env = read_json(FT1R/'preflight.json')['environment']
        env = dict(python=sys.version, platform=platform.platform(), torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                   ultralytics=ultralytics.__version__, numpy=__import__('numpy').__version__, cv2=__import__('cv2').__version__, device=torch.cuda.get_device_name(0))
        git = command(['git', 'status', '--porcelain'])
        gpu = command(['nvidia-smi', '--query-gpu=name,memory.total,memory.used,utilization.gpu,driver_version', '--format=csv,noheader'])
        apps = command(['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory', '--format=csv,noheader'])
        power = command(['powercfg', '/getactivescheme'])
        write_json(RF/'preflight.json', dict(
            at=now(), request='user prompt (FT2 full experiment with shifted_context_v1 pool); FT1 plan docs/AGENT_EXECUTION_PLAN_B0_FT_NB1.md as recipe/evaluation reference',
            sources_read=READ, git_head=command(['git', 'rev-parse', 'HEAD'])['stdout'].strip(), git_status_initial=git['stdout'].splitlines(), user_modified_files=USER_MODIFIED,
            environment=env, FT1_environment={k: ft1env[k] for k in ['python', 'torch', 'cuda', 'ultralytics', 'numpy', 'cv2']},
            environment_equal_FT1={k: env[k] == ft1env[k] for k in ['python', 'torch', 'cuda', 'ultralytics', 'numpy', 'cv2']},
            gpu=gpu['stdout'].strip(), gpu_compute_apps=apps['stdout'].strip(), power_scheme=power['stdout'].strip(), RAM_total_GiB=psutil.virtual_memory().total/2**30,
            RAM_available_GiB=psutil.virtual_memory().available/2**30, storage=storage(), limits=LIMITS,
            input_hashes_verified=EXPECTED, design_hash_match=design_match, FT1_handoff_match=ft1_match,
            FT1_run=dict((k, read_json(FT1U/'train/run_manifest.json')[k]) for k in ['status', 'updates', 'epochs', 'EMA_updates', 'criterion_updates', 'retries', 'session_seconds']),
            protected=dict(hashed=len(hashes), size_mtime=len(sm), inherited_drift=len(drift)), serving_change=False, test_rerun=False, commit=False))
    assert all(read_json(RF/'preflight.json')['environment_equal_FT1'].values()), 'environment differs from FT1'
    task('F2-00', 'DONE', f'preflight.json; protected_files.json ({len(hashes)} hashes); pool/order = design_lock/schedule_summary; env = FT1; Ultralytics {ultralytics.__version__}')
    print('PREFLIGHT', len(hashes), drift[:3], env, flush=True)


if __name__ == '__main__':
    main()
