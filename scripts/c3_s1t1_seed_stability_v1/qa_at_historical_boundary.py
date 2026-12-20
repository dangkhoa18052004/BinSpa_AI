"""Single preregistered QA at the historical NB2 50-call boundary for BOTH seeds.

The original 3-call failure remains true and preserved. No retry-until-pass,
numeric/backend change, data/quality access or reuse of technical weights in main.
"""
import os
import traceback
import numpy as np
import torch
from .common import *
from .engine import Engine,cpu
from .preflight import warm,finite_state
from scripts.nb2_rfdetr_context_v1.qa import same
from scripts.nb2_rfdetr_context_v1.resume_diagnostic import tensor_diffs

OUT=RF/'continuation_01'
RUN=UF/'continuation_01'

def main():
    assert not OUT.exists() and not RUN.exists()
    assert not (UF/'gpu_owner.json').exists()
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).strip()
    OUT.mkdir();RUN.mkdir()
    prior=read_json(RF/'resume_review_01/diagnostic.json')['total_GPU_phase_wall_seconds_prior_plus_this']+20
    plan=dict(at=now(),status='PREREGISTERED',reason='match actual historical NB2 QA boundary50 instead of new accidental3-call shortcut',
        seeds=[43,44],boundary_calls=50,next_calls=1,independent_trials_per_seed=1,retry_until_pass=False,
        historical_source_hashes={p:sha(ROOT/p) for p in ['scripts/nb2_rfdetr_context_v1/dryrun.py','scripts/nb2_rfdetr_context_v1/resource_recheck.py','scripts/nb2_rfdetr_context_v1/qa_verified.py']},
        contract=read_json(ROOT/'reports/nb2_rfdetr_context_v1/continuation_01/numerical_QA_contract.json'),
        older_3call_failure_preserved=True,backend_recipe_precision_unchanged=True,no_quality_access=True,
        scope='certifies tested boundary50 only, not universal bitwise continuation or earlier failed3; no recovery from main checkpoint beforecall50',
        GPU_seconds_already_charged=prior,limit_seconds=43200,main_started=False)
    write_json(OUT/'qa_plan.json',plan)
    (UF/'gpu_owner.json').write_text(json.dumps(dict(pid=os.getpid(),at=now(),task='historical_boundary_QA')),encoding='utf8')
    t=time.perf_counter();ct=time.process_time();result=dict(at=now(),status='RUNNING',seeds={},main_started=False)
    try:
        for s in [43,44]:
            assert prior+time.perf_counter()-t<43200-1800
            e=Engine(s);cache=warm(e);steps=[]
            for j in range(50):
                row=e.window();steps.append(row)
                with (RUN/f'seed{s}_steps.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
                if (j+1)%10==0:print('HISTORICAL_BOUNDARY_QA',s,'calls',j+1,'loss',row['loss'],'seconds',row['seconds'],flush=True)
                storage()
            path=RUN/f'seed{s}_boundary50.pt';e.save(path)
            ck=e.restore(path);same(ck,e.state());del ck;gc.collect()
            first=e.window();expected=e.state()
            e.restore(path);second=e.window();actual=e.state()
            same(expected['rng'],actual['rng'])
            for k in ['position','calls','successful','skips','ema_updates','scheduler','scaler']:same(expected[k],actual[k],k)
            diffs=tensor_diffs(expected,actual)
            passed=all(x['allclose_1e6_1e5'] and not x['nonfinite'] for x in diffs) and abs(first['loss']-second['loss'])<=1e-5 and first['order']==second['order']
            finite_state(actual['model']);finite_state(actual['ema']);finite_state(actual['optimizer'])
            res=dict(status='PASS' if passed else 'FAIL_EXISTING_CONTRACT',seed=s,boundary=50,exact_serialization=True,exact_RNG_counters_sampler=True,
                loss_abs_difference=abs(first['loss']-second['loss']),max_abs_floating_difference=max([x['max_abs'] for x in diffs],default=0),
                failed_tensors=[x for x in diffs if not x['allclose_1e6_1e5']],differences=diffs,cache=cache,
                median_window_seconds=float(np.median([r['seconds'] for r in steps[5:]])),boundary_sha256=sha(path),
                successful=e.successful,AMP_skips=e.skips,EMA_updates=e.ema.updates,export_reload='NOT_RUN')
            write_json(OUT/f'qa_seed{s}.json',res)
            del expected,actual,diffs;gc.collect()
            if passed:
                images,_,_=e.batch(e.order[:2]);e.ema.module.eval()
                export=RUN/f'seed{s}_EMA.pt';torch.save(dict(model=cpu(e.ema.module.state_dict())),export)
                with torch.no_grad():a=e.adapter.predict(e.ema.module,images[0])
                ck=torch.load(export,map_location='cpu',weights_only=False);e.ema.module.load_state_dict(ck['model'],strict=True);del ck
                with torch.no_grad():b=e.adapter.predict(e.ema.module,images[0])
                assert np.allclose(a[0],b[0],atol=1e-4,rtol=0) and np.allclose(a[1],b[1],atol=1e-6,rtol=0) and a[2]==b[2]
                assert len(a[1])==500 and set(a[2])<=set(range(8))
                res.update(export_reload='PASS',export_sha256=sha(export))
                write_json(OUT/f'qa_seed{s}.json',res)
                del images
            result['seeds'][s]=res;write_json(OUT/'training_checks.json',result)
            print('BOUNDARY50_RESULT',s,res['status'],'maxabs',res['max_abs_floating_difference'],'failed',len(res['failed_tensors']),flush=True)
            del e,steps;gc.collect();torch.cuda.empty_cache()
        result['status']='PASS' if all(r['status']=='PASS' and r['export_reload']=='PASS' for r in result['seeds'].values()) else 'FAIL_EXISTING_CONTRACT'
    except BaseException as ex:
        result.update(status='TECHNICAL_FAILURE',error=repr(ex),traceback=traceback.format_exc());raise
    finally:
        elapsed=time.perf_counter()-t
        result.update(seconds=elapsed,CPU_process_seconds=time.process_time()-ct,finished_at=now(),
            GPU_phase_wall_seconds_prior_plus_this=prior+elapsed,storage=storage(),old3call_failure_unchanged=True,contract_backend_recipe_changed=False)
        write_json(OUT/'training_checks.json',result)
        (UF/'gpu_owner.json').rename(RUN/'completed_gpu_owner.json')
        print('HISTORICAL_QA_FINAL',result['status'],flush=True)

if __name__=='__main__':main()
