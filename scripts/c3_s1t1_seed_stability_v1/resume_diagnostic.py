"""Diagnose failed early-boundary seed43 resume under the unchanged NB2 contract."""
import torch
import numpy as np
from .common import *
from .engine import Engine
from .preflight import tensor_hash,finite_state
from scripts.nb2_rfdetr_context_v1.qa import same
from scripts.nb2_rfdetr_context_v1.resume_diagnostic import tensor_diffs

def main():
    assert not (RF/'resume_diagnostic.json').exists()
    assert not (UF/'gpu_owner.json').exists()
    t=time.perf_counter();ct=time.process_time()
    e=Engine(43,False);path=UF/'qa/seed43_boundary.pt'
    ck=e.restore(path);same(ck,e.state());del ck
    def inputhash():
        h=hashlib.sha256();flags=[]
        for it in e.inputs.cpu_batch(e.order[e.position:e.position+8]):
            for k in ['img','boxes','ids','cls']:
                v=it[k];v=v.cpu().numpy() if torch.is_tensor(v) else np.asarray(v);h.update(v.tobytes())
            flags.append(it['flags'])
        return h.hexdigest(),flags
    firstinput=inputhash();a=e.window();expected=e.state()
    e.restore(path);same(e.state()['rng'],torch.load(path,map_location='cpu',weights_only=False)['rng'])
    secondinput=inputhash();b=e.window();actual=e.state()
    same(expected['rng'],actual['rng'])
    for k in ['position','calls','successful','skips','ema_updates','scheduler','scaler']:same(expected[k],actual[k],k)
    diffs=tensor_diffs(expected,actual)
    finite_state(expected['model']);finite_state(actual['model']);finite_state(expected['optimizer']);finite_state(actual['optimizer'])
    passed=all(x['allclose_1e6_1e5'] and not x['nonfinite'] for x in diffs) and abs(a['loss']-b['loss'])<=1e-5
    report=dict(at=now(),status='PASS' if passed else 'FAIL_EXISTING_NUMERICAL_CONTRACT',seed=43,boundary_calls=actual['calls']-1,
        checkpoint_sha256=sha(path),serialization_restore_exact=True,RNG_counters_sampler_exact=True,inputs_equal=firstinput==secondinput,
        first_input_sha256=firstinput[0],second_input_sha256=secondinput[0],loss1=a['loss'],loss2=b['loss'],loss_abs_difference=abs(a['loss']-b['loss']),
        gradnorm1=a['grad_norm'],gradnorm2=b['grad_norm'],skipped1=a['skipped'],skipped2=b['skipped'],
        component_differences={k:abs(a['components'][k]-b['components'][k]) for k in a['components']},different_tensors=diffs,
        failed_floating_tensors=[x for x in diffs if not x['allclose_1e6_1e5']],max_abs_difference=max([x['max_abs'] for x in diffs],default=0),
        live_model_tensor_hash1=tensor_hash(expected['model']),live_model_tensor_hash2=tensor_hash(actual['model']),
        existing_contract=read_json(ROOT/'reports/nb2_rfdetr_context_v1/continuation_01/numerical_QA_contract.json'),
        tolerance_or_backend_changed=False,main_started=False,seconds=time.perf_counter()-t,CPU_process_seconds=time.process_time()-ct)
    write_json(RF/'resume_diagnostic.json',report)
    sessions=read_json(RF/'gpu_sessions.json');sessions.append(dict(name='failed_resume_diagnostic',seconds=report['seconds'],CPU_process_seconds=report['CPU_process_seconds'],status=report['status']))
    write_json(RF/'gpu_sessions.json',sessions)
    print('DIAGNOSTIC',report['status'],'failedtensors',len(report['failed_floating_tensors']),'maxabs',report['max_abs_difference'],'lossdiff',report['loss_abs_difference'],flush=True)

if __name__=='__main__':main()
