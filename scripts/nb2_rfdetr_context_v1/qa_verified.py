"""Resume certification: exact serialization + tight numeric continuation.

The first test incorrectly demanded bitwise GPU backward reproducibility. Preserve
that failure and diagnostic. Do not change optimizer/loss/numerical backends.
"""
import numpy as np
import torch
from .common import *
from .engine import Engine
from .qa import same
from .resume_diagnostic import tensor_diffs

OUT=RF/'continuation_01'

def main():
    assert not (OUT/'training_checks_verified.json').exists()
    original=read_json(OUT/'training_checks.json');diag=read_json(OUT/'resume_diagnostic.json')
    assert original['checks']['accumulation']['status']=='PASS'
    assert diag['all_floating_state_within_1e6_1e5'] and diag['loss_abs_diff']==0
    # Contract declared before this independent confirmation; quality criteria unchanged.
    contract=dict(at=now(),exact=['serialization restore before next forward','RNG','optimizer counters','sampler position','schedule','scaler','EMA counter'],
        floating_continuation=dict(atol=1e-6,rtol=1e-5,next_loss_atol=1e-5),
        inference_reload=dict(box_atol=1e-4,score_atol=1e-6,canonical_class_order='exact'),
        reason='non-bitwise CUDA attention backward observed at <=1.91e-6 in floating state; no state or recipe change; no quality metrics used')
    write_json(OUT/'numerical_QA_contract.json',contract)
    t=time.perf_counter();ct=time.process_time();result=dict(at=now(),status='RUNNING',main_started=False,checks=dict(original['checks']))
    try:
        e=Engine(False);ck=e.restore(UF/'continuation_01/qa_boundary.pt')
        same(ck,e.state())
        result['checks']['serialization_restore']=dict(status='PASS',exact=True,all_state_fields=True)
        a=e.window();expected=e.state()
        e.restore(UF/'continuation_01/qa_boundary.pt');b=e.window();actual=e.state()
        same(expected['rng'],actual['rng'])
        for k in ['position','calls','successful','skips','ema_updates','scheduler','scaler']:same(expected[k],actual[k],k)
        rows=tensor_diffs(expected,actual)
        assert all(x['allclose_1e6_1e5'] and not x['nonfinite'] for x in rows),rows[:3]
        assert abs(a['loss']-b['loss'])<=1e-5 and a['order']==b['order']
        result['checks']['resume']=dict(status='PASS_WITH_FLOATING_TOLERANCE',exact_serialization=True,exact_RNG_counters_sampler=True,
            max_abs_floating_difference=max([x['max_abs'] for x in rows],default=0),different_floating_tensors=rows,loss_abs_difference=abs(a['loss']-b['loss']),contract=contract)
        images,targets,_=e.batch(e.order[:2]);e.ema.module.eval()
        with torch.no_grad():a=e.adapter.predict(e.ema.module,images[0])
        e.ema.module.load_state_dict(actual['ema'],strict=True)
        with torch.no_grad():b=e.adapter.predict(e.ema.module,images[0])
        assert np.allclose(a[0],b[0],atol=1e-4,rtol=0) and np.allclose(a[1],b[1],atol=1e-6,rtol=0) and a[2]==b[2]
        assert len(a[1])==500 and set(a[2])<=set(range(8))
        result['checks']['EMA_reload']=dict(status='PASS',box_max_abs=float(np.max(np.abs(a[0]-b[0]))),score_max_abs=float(np.max(np.abs(np.asarray(a[1])-b[1]))),classes_exact=True,predictions=500)
        rect=images[0][:,:,:955]
        with torch.no_grad():boxes,scores,labels=e.adapter.predict(e.ema.module,rect)
        assert e.adapter.last_input_shape==[1,3,1280,960] and len(scores)==500 and np.isfinite(boxes).all() and set(labels)<=set(range(8))
        nested=e.adapter._samples(torch.full((1,3,1280,960),114/255,device='cuda'))
        assert nested.mask.sum()==0 and torch.isfinite(nested.tensors).all()
        result['checks']['native_postprocess_padding']=dict(status='PASS',input=[3,1280,955],forward_shape=e.adapter.last_input_shape,native_topk=500,mask='all false per historical RF-DETR',precision='FP32 no TF32',class8_removed_before_topk=True)
        result['status']='PASS'
    except BaseException as ex:
        import traceback
        result.update(status='TECHNICAL_NOT_READY',error=repr(ex),traceback=traceback.format_exc());raise
    finally:
        result.update(seconds=time.perf_counter()-t,CPU_process_seconds=time.process_time()-ct,quality_criteria_changed=False,recipe_changed=False,disk=storage())
        write_json(OUT/'training_checks_verified.json',result)
        print('VERIFIED_QA',result['status'],result['seconds'],flush=True)

if __name__=='__main__':main()
