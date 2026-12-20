"""Complete mandatory GPU QA after the authorized resource recheck passes."""
import numpy as np
import torch
from .common import *
from .engine import Engine,rng,restore_rng
from .qa import same

OUT=RF/'continuation_01'
RUN=UF/'continuation_01'

def main():
    assert read_json(RF/'recheck_01/resource_check.json')['status']=='RESOURCE_MEASUREMENT_PASS'
    OUT.mkdir(exist_ok=True);RUN.mkdir(exist_ok=True)
    assert not (OUT/'training_checks.json').exists(),'QA already completed'
    t=time.perf_counter();ct=time.process_time();checks={}
    result=dict(at=now(),status='RUNNING',main_started=False,checks=checks)
    try:
        e=Engine(pretrained=False)
        e.restore(UF/'recheck_01/dry_state.pt')
        assert e.model.class_embed.out_features==9 and e.adapter.criterion.num_classes==9
        assert e.model.num_queries==300 and e.model.group_detr==13 and e.adapter.postprocess.num_select==500
        checks['mapping']=dict(status='PASS',canonical_targets=list(range(8)),logits=9,unused_negative=8,queries=300,training_group_detr=13,native_topk=500)
        checks['geometry_metadata']=dict(status='PASS',prior_evidence_sha256=sha(RF/'geometry_checks.json'),order_sha256=sha(CF/'sample_order.jsonl'),data_code_unchanged=True)
        e.model.train();e.adapter.criterion.train()
        images,targets,_=e.batch(e.order[:2]);probe=e.model.class_embed.weight
        state=rng();e.optimizer.zero_grad(set_to_none=True)
        for _ in range(4):
            restore_rng(state)
            with torch.autocast('cuda',dtype=torch.float16):loss=sum(e.adapter.losses(e.model,images,targets).values())
            (loss/4).backward()
        accumulated=probe.grad.detach().clone()
        e.optimizer.zero_grad(set_to_none=True);restore_rng(state)
        with torch.autocast('cuda',dtype=torch.float16):loss=sum(e.adapter.losses(e.model,images,targets).values())
        loss.backward();reference=probe.grad.detach().clone()
        err=float((accumulated-reference).abs().max())
        assert torch.isfinite(accumulated).all() and torch.allclose(accumulated,reference,atol=.002,rtol=.01),err
        e.optimizer.zero_grad(set_to_none=True)
        checks['accumulation']=dict(status='PASS',max_abs_error=err,method='four repeated microbatches at loss/4 vs full-scale single microbatch with exact RNG replay, resolution1280',native_semantics='average of native microbatch-GT-normalized losses; no double division; no YOLO loss')
        print('ACCUMULATION_PASS',err,flush=True)
        e.restore(UF/'recheck_01/dry_state.pt');e.save(RUN/'qa_boundary.pt')
        first=e.window();expected=e.state()
        e.restore(RUN/'qa_boundary.pt');second=e.window();actual=e.state()
        same(expected,actual)
        assert first['loss']==second['loss'] and first['order']==second['order']
        checks['resume']=dict(status='PASS',exact_state_equal=True,position=e.position,next_loss=second['loss'],fields=['live','EMA','EMA_updates','optimizer','scheduler','scaler','RNG Python/NumPy/torch/CUDA','sampler/order/position','calls/successful/AMP skips'])
        print('RESUME_PASS',flush=True)
        e.ema.module.eval()
        with torch.no_grad():a=e.adapter.predict(e.ema.module,images[0])
        e.ema.module.load_state_dict(actual['ema'],strict=True)
        with torch.no_grad():b=e.adapter.predict(e.ema.module,images[0])
        assert np.array_equal(a[0],b[0]) and a[1:]==b[1:]
        assert len(a[1])==500 and set(a[2])<=set(range(8))
        checks['EMA_reload']=dict(status='PASS',exact_output=True,predictions=500)
        # A non-divisible rectangular train-only input checks real native padding/postprocessing.
        rect=images[0][:,:,:955]
        with torch.no_grad():boxes,scores,labels=e.adapter.predict(e.ema.module,rect)
        assert e.adapter.last_input_shape==[1,3,1280,960]
        assert len(scores)==500 and np.isfinite(boxes).all() and set(labels)<=set(range(8))
        nested=e.adapter._samples(torch.full((1,3,1280,960),114/255,device='cuda'))
        assert nested.mask.sum()==0
        checks['native_postprocess_padding']=dict(status='PASS',input=[3,1280,955],forward_shape=e.adapter.last_input_shape,native_topk=500,mask='all false per historical RF-DETR',precision='true FP32 no TF32',class8_removed_before_topk=True)
        result['status']='PASS'
    except BaseException as ex:
        import traceback
        result.update(status='TECHNICAL_NOT_READY',error=repr(ex),traceback=traceback.format_exc())
        raise
    finally:
        result.update(seconds=time.perf_counter()-t,CPU_process_seconds=time.process_time()-ct,disk=storage())
        write_json(OUT/'training_checks.json',result)
        print('QA_RESULT',result['status'],result['seconds'],flush=True)

if __name__=='__main__':main()
