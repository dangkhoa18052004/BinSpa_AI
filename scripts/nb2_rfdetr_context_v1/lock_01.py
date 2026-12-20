"""Append a new execution lock; never overwrite the original resource-stop lock."""
import ast
import subprocess
import importlib.metadata as md
from .common import *
from .main_01 import used_before_main

OUT=RF/'continuation_01'

def main():
    assert not (OUT/'protocol_lock.json').exists()
    assert read_json(OUT/'training_checks_verified.json')['status']=='PASS'
    assert read_json(OUT/'search_QA/checks.json')['status']=='PASS'
    measured=read_json(RF/'recheck_01/resource_check.json')
    assert measured['status']=='RESOURCE_MEASUREMENT_PASS'
    protected_check()
    for p in CODE.glob('*.py'):ast.parse(p.read_text('utf8'))
    env=read_json(RF/'environment.json');import rfdetr
    pkg=Path(rfdetr.__file__).parent
    assert all(sha(pkg/p)==h for p,h in env['package_files'].items())
    assert all(md.version(k)==v for k,v in env['packages'].items())
    request=(Path.home()/'.codex'/'attachments'/'3d6bc1d9-e290-4292-a335-bb3660978b95'/'Pasted text.txt')
    assert sha(request)==sha(CF/'user_request.txt')
    base=read_json(CF/'effective_config.json')
    addendum=dict(at=now(),status='LOCKED',reason='renewed user request and measured changed machine resources',
        request_sha256=sha(request),original_request_unchanged=True,original_protocol_lock_sha256=sha(RF/'protocol_lock.json'),
        scientific_effective_config_sha256=sha(CF/'effective_config.json'),
        change=dict(RAM_cache_GiB={'before':2,'after':8},affects='I/O only; cached exact pre-augmentation uint8 images and pixel boxes',
            numerical_recipe_changed=False,model_architecture_changed=False,data_order_augmentation_changed=False),
        threshold_rank_correction=dict(reason='original prose summary misstated ties; installed historical source is authoritative',
            exact_rank=['feasible','least normalized violation','largest J','macro_recall','tiny_recall','lowest FP/image','lowest thresholds in canonical order'],
            code_unchanged_relative_to_historical_search=True,held_images_not_used_for_fit=True),
        thresholds=dict(primary='35fit/5held x8; freeze C2 historical4/7 per fold, fit six for both system arms',
            full40='same six-only constraint with historical full40 C2 thresholds4/7; descriptive only',
            detector='unconstrained eight-class historical search; report separately',
            budget='6 starts x6 rounds, <=21000 evaluations per fit, <=70 values/class; fixed classes singleton'),
        resume=dict(exact_serialization_and_discrete_state=True,floating_continuation_contract=read_json(OUT/'numerical_QA_contract.json'),
            original_bitwise_failure_preserved=True,no_numerical_backend_or_recipe_change=True),
        budget=dict(GPU_session_wall_seconds=21600,CPU_only_phase_wall_seconds=7200,artifact_bytes=6*2**30,reserve_bytes=15*2**30,
            convention='same as historical project ledgers: GPU phase wall time includes its host CPU work; CPU phase budget counts separately executed non-GPU phases. Also record process CPU-seconds separately, not equated with wall time.'),
        reserve_evaluation_seconds=1800,scored_checkpoint='runs/nb2_rfdetr_context_v1/continuation_01/train/final_EMA.pt',
        evaluated_models=['NB2_detector','FT2_2026','B0','NB2_system RFDETR+B0','C2_refit FT2+B0','C2_historical'],
        decision=base['decision'],no_early_stop_or_validation_selection=True,no_test45=True,no_third_detector=True,
        no_serving_API_commit_push=True,main_runs=1,seed=2026,epochs=60,planned_inputs=45600,
        main_fresh_COCO=True,no_dryrun_init=True)
    write_json(CF/'execution_addendum_01.json',addendum)
    hashes={p.relative_to(ROOT).as_posix():sha(p) for p in CODE.glob('*.py')}
    for p in CF.glob('*'):
        if p.is_file():hashes[p.relative_to(ROOT).as_posix()]=sha(p)
    for rel in ['reports/nb2_rfdetr_context_v1/protocol_lock.json','reports/nb2_rfdetr_context_v1/geometry_checks.json',
        'reports/nb2_rfdetr_context_v1/recheck_01/resource_check.json','reports/nb2_rfdetr_context_v1/continuation_01/training_checks_verified.json',
        'reports/nb2_rfdetr_context_v1/continuation_01/numerical_QA_contract.json','reports/nb2_rfdetr_context_v1/continuation_01/search_QA/checks.json',
        'scripts/full_train_lr_pilot_v1/search.py','scripts/skin_multicondition_v4/cache.py','scripts/skin_multicondition_v4/objective.py','scripts/skin_multicondition_v4/gates.py',
        'scripts/skin_multicondition_v1/evaluation/evaluator.py']:
        hashes[rel]=sha(ROOT/rel)
    projected=measured['median_window_seconds']*5700*1.15+1800+used_before_main()
    assert projected<21600
    lock=dict(at=now(),status='LOCKED',execution_ready=True,main_started=False,hashes=hashes,
        original_lock_preserved=True,execution_addendum_sha256=sha(CF/'execution_addendum_01.json'),
        measured_projection_gpu_seconds=projected,previous_gpu_session_seconds=used_before_main(),
        fixed_B0_thresholds=read_json(RF/'reference_reproduction.json')['fixed_B0_thresholds'],
        package_source_hashes=env['package_files'],init_sha256=sha(INIT),budget=addendum['budget'])
    lock['content_sha256']=digest(lock)
    write_json(OUT/'protocol_lock.json',lock)
    (RF/'CONTINUATION_01.md').write_text('# Tiếp tục theo yêu cầu ngày22/11/2026\n\nBằng chứng dừng cũ được giữ nguyên. Resource recheck mới với cache8GiB đạt; QA đã đạt và protocol thực thi khóa trước main. Xem `continuation_01/` cho log và kết quả mới; không dùng báo cáo dừng cũ như trạng thái của main mới.\n',encoding='utf8')
    print('EXECUTION_LOCKED',projected/3600,'hours',flush=True)

if __name__=='__main__':main()
