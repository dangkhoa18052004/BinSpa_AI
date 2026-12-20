"""Final executable lock after resource and both-seed numerical QA, before mains."""
import ast
from .common import *

def methods(path):
    tree=ast.parse(path.read_text(encoding='utf8'))
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Engine')
    return {n.name:ast.dump(n,include_attributes=False) for n in cls.body if isinstance(n,ast.FunctionDef)}

def main():
    assert not (RF/'execution_lock.json').exists()
    assert read_json(RF/'resource_eligibility.json')['status']=='RESOURCE_MEASUREMENT_PASS'
    assert read_json(RF/'training_checks.json')['status']=='PASS'
    a,b=methods(NB/'engine.py'),methods(CODE/'engine.py')
    unchanged=[k for k in ['batch','window','save'] if a[k]==b[k]]
    assert len(unchanged)==3
    for p in CODE.glob('*.py'):compile(p.read_text(encoding='utf8'),str(p),'exec')
    hashes={p.relative_to(ROOT).as_posix():sha(p) for p in CODE.glob('*.py')}
    hashes.update({p.relative_to(ROOT).as_posix():sha(p) for p in CF.rglob('*') if p.is_file()})
    for name in ['protocol_lock.json','seed_wiring_checks.json','schedule_checks.json','resource_check.json','resource_eligibility.json','training_checks.json','protected_files.json']:
        p=RF/name;hashes[p.relative_to(ROOT).as_posix()]=sha(p)
    lock=dict(at=now(),status='LOCKED',hashes=hashes,unchanged_training_method_AST=unchanged,
        CPU_budget_user_clarification='3h CPU-only phases; train counted within12h GPU',
        CPU_convention_matches_historical=True,stop_conditions=read_json(RF/'protocol_lock.json')['stopping'],
        main_seed_order=[43,44],both_mains_before_either_quality_inference=True,
        reused2026_status='INFERENCE_GAIN_BUT_SYSTEM_TRADEOFF',no_science_or_quality_criteria_changes=True,
        protected_check=protected_check(),disk=storage())
    write_json(RF/'execution_lock.json',lock)
    print('EXECUTION_LOCKED',len(hashes),'files',flush=True)

if __name__=='__main__':main()
