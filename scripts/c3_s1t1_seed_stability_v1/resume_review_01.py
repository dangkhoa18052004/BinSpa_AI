"""Bounded diagnostic: repeated backward with no optimizer/state restore between.

Keep all completed failure evidence unchanged. Never train main, alter precision,
attention backend, determinism flags, tolerance, recipe or packages.
"""
import os
import torch
from .common import *
from .engine import Engine,rng,restore_rng,cpu
from .preflight import tensor_hash
from scripts.nb2_rfdetr_context_v1.qa import same

OUT=RF/'resume_review_01'

def main():
    assert not OUT.exists(),'one bounded diagnostic only; preserve previous evidence'
    assert not (UF/'gpu_owner.json').exists()
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).strip()
    OUT.mkdir();t=time.perf_counter();ct=time.process_time()
    previous=read_json(RF/'evidence_inventory.json');prior=previous['GPU_phase_wall_seconds']
    assert prior+300<43200 and storage()['new_bytes']+512*2**20<6*2**30
    # Hash every completed artifact before doing this review.
    for p,row in previous['files'].items():assert sha(ROOT/p)==row['sha256'],p
    report=dict(at=now(),status='RUNNING',purpose='distinguish intrinsic backward variability from checkpoint restoration',
        previous_inventory_sha256=sha(RF/'evidence_inventory.json'),main_started=False,new_clean_training_runs=0)
    write_json(OUT/'status.json',report)
    try:
        e=Engine(43,False);ck=e.restore(UF/'qa/seed43_boundary.pt');same(ck,e.state());del ck
        assert e.calls==3
        e.model.train();e.adapter.set_train_mode(e.model)
        entries=e.order[e.position:e.position+8]
        batches=[e.batch(entries[j:j+2])[:2] for j in range(0,8,2)]
        before=tensor_hash(e.model.state_dict());R=cpu(rng());scale=e.scaler.get_scale()
        flags=dict(deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),cudnn_deterministic=torch.backends.cudnn.deterministic,
            cudnn_benchmark=torch.backends.cudnn.benchmark,TF32_matmul=torch.backends.cuda.matmul.allow_tf32,TF32_cudnn=torch.backends.cudnn.allow_tf32,
            flash_sdp=torch.backends.cuda.flash_sdp_enabled(),memory_efficient_sdp=torch.backends.cuda.mem_efficient_sdp_enabled(),
            math_sdp=torch.backends.cuda.math_sdp_enabled(),cudnn_sdp=torch.backends.cuda.cudnn_sdp_enabled())
        modules=Counter(type(m).__name__ for m in e.model.modules() if 'Attention' in type(m).__name__)
        grads=[];passes=[];ops=[]
        for repeat in range(3):
            assert time.perf_counter()-t<180,'bounded diagnostic deadline'
            e.optimizer.zero_grad(set_to_none=True);restore_rng(R)
            losses=[]
            def backward():
                for im,tg in batches:
                    with torch.autocast('cuda',dtype=torch.float16):loss=sum(e.adapter.losses(e.model,im,tg).values())
                    assert torch.isfinite(loss)
                    e.scaler.scale(loss/4).backward();losses.append(float(loss.detach()))
            if repeat==2:
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:backward()
                ops=[x.key for x in prof.key_averages() if 'attention' in x.key.lower()]
            else:backward()
            torch.cuda.synchronize()
            grad={n:p.grad.detach().cpu().clone()/scale for n,p in e.model.named_parameters() if p.grad is not None}
            assert all(torch.isfinite(v).all() for v in grad.values())
            assert tensor_hash(e.model.state_dict())==before,'unexpected mutable model state in repeated backward'
            passes.append(dict(repeat=repeat,mean_loss=sum(losses)/4,gradient_sha256=tensor_hash(grad),model_unchanged=True,
                no_optimizer_step=True,no_model_optimizer_restore_between_passes=True,RNG_reset_exact=True))
            grads.append(grad)
            print('BACKWARD_REPLAY',repeat,'loss',sum(losses)/4,'grad_hash',passes[-1]['gradient_sha256'],flush=True)
        differences=[]
        for repeat in [1,2]:
            different=[]
            for name,a in grads[0].items():
                b=grads[repeat][name]
                if not torch.equal(a,b):different.append(dict(parameter=name,max_abs=float((a-b).abs().max()),mean_abs=float((a-b).abs().mean())))
            differences.append(dict(repeat=repeat,different_gradient_tensors=len(different),max_abs=max([x['max_abs'] for x in different],default=0),
                largest=sorted(different,key=lambda x:-x['max_abs'])[:20],key_bias=[x for x in different if x['parameter'].endswith('attention.attention.key.bias')]))
        for p,row in previous['files'].items():assert sha(ROOT/p)==row['sha256'],p
        report.update(status='DIAGNOSED_INTRINSIC_BACKWARD_VARIABILITY' if differences[0]['different_gradient_tensors'] else 'NO_INTRINSIC_VARIABILITY_OBSERVED',
            initial_serialization_exact=True,model_unchanged_without_state_restore=True,passes=passes,gradient_differences=differences,
            attention_modules=dict(modules),attention_ops=ops,backend_flags=flags,optimizer_steps=0,
            seed43_boundary_sha256=sha(UF/'qa/seed43_boundary.pt'),old_evidence_unchanged=True,
            numerical_contract_changed=False,recipe_backend_changed=False,
            meaning='if pass0 vs pass1 differ, the difference occurs without checkpoint reload and cannot be attributed solely to missing resume state')
    except BaseException as ex:
        import traceback
        report.update(status='DIAGNOSTIC_FAILURE',error=repr(ex),traceback=traceback.format_exc());raise
    finally:
        report.update(seconds=time.perf_counter()-t,CPU_process_seconds=time.process_time()-ct,total_GPU_phase_wall_seconds_prior_plus_this=prior+time.perf_counter()-t,
            finished_at=now(),storage=storage())
        write_json(OUT/'diagnostic.json',report);write_json(OUT/'status.json',dict(status=report['status'],main_started=False,finished_at=now()))
        print('RESUME_REVIEW',report['status'],flush=True)

if __name__=='__main__':
    from collections import Counter
    main()
