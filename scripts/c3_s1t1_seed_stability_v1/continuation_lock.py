"""Execution addendum retains early failure and certifies historical boundary only."""
import ast
from .continuation_common import *
from .lock import methods

def main():
    assert not (RF/'execution_lock.json').exists()
    qa=read_json(RF/'training_checks.json');assert qa['status']=='PASS'
    assert set(qa['seeds'])=={'43','44'} and all(r['status']=='PASS' and r['export_reload']=='PASS' for r in qa['seeds'].values())
    assert read_json(PARENT_REPORT/'decision.json')['status']=='TECHNICAL_FAILURE'
    assert read_json(PARENT_REPORT/'resume_diagnostic.json')['status']=='FAIL_EXISTING_NUMERICAL_CONTRACT'
    for p,row in read_json(PARENT_REPORT/'evidence_inventory.json')['files'].items():assert sha(ROOT/p)==row['sha256'],p
    a,b=methods(NB/'engine.py'),methods(CODE/'engine.py')
    assert all(a[k]==b[k] for k in ['batch','window','save'])
    for p in CODE.glob('*.py'):compile(p.read_text(encoding='utf8'),str(p),'exec')
    medians=[r['median_window_seconds'] for r in qa['seeds'].values()]
    # Conservative maximum of original measurement and both predetermined QA runs.
    median=max(read_json(PARENT_REPORT/'resource_check.json')['median_window_seconds'],*medians)
    projected=median*11400*1.15+1800+qa['GPU_phase_wall_seconds_prior_plus_this']+30
    resource=dict(at=now(),status='RESOURCE_MEASUREMENT_PASS' if projected<=43200 else 'RESOURCE_NOT_READY',
        median_window_seconds_conservative=median,measured_medians=medians,projected_total_gpu_seconds=projected,
        projected_CPU_only_wall_seconds=900,budget=LIMITS,convention='user clarified3h CPU-only phases; host CPU train included12h GPU')
    write_json(RF/'resource_eligibility.json',resource)
    assert projected<=43200,'RESOURCE_NOT_READY: current exact-config whole-round projection'
    base=read_json(PARENT_REPORT/'protocol_lock.json')
    addendum=dict(at=now(),status='LOCKED',authorization='user asked continue until train after technical-stop report',
        historical_design_sha256=sha(PARENT_REPORT/'protocol_lock.json'),historical_failure_preserved=True,
        diagnosis='gradient differences also occur without restore; SDPA efficient attention backward observed; state serialization exact',
        QA=dict(boundary_calls=50,source='same50-call technical boundary as NB2 historical',seeds=[43,44],attempts_per_seed=1,
            result_sha256=sha(RF/'training_checks.json'),tolerance_changed=False,backend_changed=False,recipe_changed=False,
            limitation='earlier3-call43 failure remains; not a universal exact backward claim; resume before50 prohibited'),
        operational_fix='use historical50-call QA instead of accidental3-call shortcut; only allow recoverable main checkpoints atcalls>=50',
        sampling_augmentation_init_recipe='same already-locked configs, code and all3seeds; clean COCO main starts; technical QA weights never used in main',
        decision_criteria=base['stability_definitions'],aggregate_goals=base['aggregate_goals'],routing=base['routing'],S1=base['S1'],T1=base['T1'],
        budget=LIMITS,all_prior_GPU_sessions_charged=True,resource=resource,seed_order=[43,44],no_newseed_quality_before_both_mains=True,
        scoped_outputs=RF.relative_to(ROOT).as_posix(),previous_statuses_not_overwritten=True)
    write_json(RF/'execution_addendum.json',addendum)
    write_json(RF/'protocol_lock.json',dict(base,execution_addendum=addendum,original_design_sha256=sha(PARENT_REPORT/'protocol_lock.json')))
    write_json(RF/'gpu_sessions.json',[])
    hashes={p.relative_to(ROOT).as_posix():sha(p) for p in CODE.glob('*.py')}
    hashes.update({p.relative_to(ROOT).as_posix():sha(p) for p in CF.rglob('*') if p.is_file()})
    for p in [PARENT_REPORT/'protocol_lock.json',PARENT_REPORT/'protected_files.json',PARENT_REPORT/'seed_wiring_checks.json',
              RF/'protocol_lock.json',RF/'training_checks.json',RF/'qa_plan.json',RF/'resource_eligibility.json',RF/'execution_addendum.json']:
        hashes[p.relative_to(ROOT).as_posix()]=sha(p)
    write_json(RF/'execution_lock.json',dict(at=now(),status='LOCKED',hashes=hashes,protected=protected_check(),storage=storage()))
    print('CONTINUATION_EXECUTION_LOCKED','projected_GPU_hours',projected/3600,flush=True)

if __name__=='__main__':main()
