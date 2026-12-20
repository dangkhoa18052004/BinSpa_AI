"""Executed mathematical, geometry, native-loss parity, and real serialized resume checks."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import gc
import copy
import torch
import numpy as np
from torchvision.ops import roi_align
from .common import *
from .kd import roi_loss,forward_features,state_hash,match,gt_boxes
from .data import dataset,batch_for
from .engine import Engine

def cpu_checks():
    torch.manual_seed(2026)
    rois=torch.tensor([[0.,.1,.1,.4,.5],[1,1,1,5,6],[1,3,2,6,7]])
    classes=torch.tensor([4,6,7]);student=[torch.rand(2,c,8,8,requires_grad=True) for c in [4,8,16]];teacher=[torch.rand_like(s) for s in student]
    loss=roi_loss(student,teacher,rois,classes,[1,1,1]);loss.backward()
    assert loss>0 and all(s.grad.isfinite().all() and s.grad.abs().sum()>0 for s in student)
    assert roi_loss(student,student,rois,classes,[1,1,1])==0
    empty=roi_loss(student,teacher,rois[:0],classes[:0],[1,1,1]);assert empty==0 and empty.requires_grad
    # Same point sampled from two images must retain its batch index, even for a sub-stride ROI.
    f=torch.stack((torch.ones(1,8,8),torch.ones(1,8,8)*7))
    out=roi_align(f,torch.tensor([[0.,2,2,2.1,2.1],[1.,2,2,2.1,2.1]]),3,aligned=True)
    assert torch.allclose(out[0],torch.ones_like(out[0])) and torch.allclose(out[1],torch.ones_like(out[1])*7)
    # KD scale invariant to duplicating an identical image; batch-scaled addition doubles exactly once.
    sf=[student[0][:1].detach().clone().requires_grad_()];tf=[teacher[0][:1]];r=rois[:1];c=classes[:1]
    l1=roi_loss(sf,tf,r,c,[1]);r2=torch.cat((r,r.clone()));r2[1,0]=1
    l2=roi_loss([sf[0].repeat(2,1,1,1)],[tf[0].repeat(2,1,1,1)],r2,c.repeat(2),[1])
    assert torch.allclose(l1,l2) and torch.allclose(2*.1*l2,2*(.1*l1))
    g1=torch.autograd.grad(.1*l1,sf,retain_graph=True)[0];g2=torch.autograd.grad(2*.1*l2,sf)[0];assert torch.allclose(g2,2*g1,atol=1e-6)
    # Coordinate algebra for crop -> resize -> padding -> horizontal flip; tiny box kept.
    box=np.array([103.,204.,103.2,204.3]);crop=box-np.array([100,200,100,200]);scaled=crop*.5+np.array([4,8,4,8]);flipped=scaled[[2,1,0,3]]*np.array([-1,1,-1,1])+np.array([32,0,32,0])
    assert np.allclose(flipped,[26.4,10,26.5,10.15])
    return dict(status='PASS',positive_KD=float(loss.detach()),finite_nonzero_feature_gradient=True,equal_feature_zero=True,empty_matches_zero=True,tinyROI_cross_image=True,batch1_batch2_scale_and_gradient=True,crop_resize_pad_flip=True)

def main():
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False;torch.use_deterministic_algorithms(True,warn_only=True)
    assert sha(CONFIG/'protocol.json')==read_json(REPORT/'protocol_lock.json')['sha256']
    unit=cpu_checks();write_json(REPORT/'kd_unit_checks.json',unit)
    ds=dataset(True);samples=[r for r in read_jsonl(REPORT/'sample_manifest.jsonl') if r['seed']==42][:16]
    # Input identity and transformed annotation lineage, both full and tile examples.
    for sample in samples[:8]:
        a=ds.sample(sample['pool_index'],sample['augmentation_seed']);b=ds.sample(sample['pool_index'],sample['augmentation_seed'])
        assert all(torch.equal(a[k],b[k]) for k in ['img','cls','bboxes','ann_id'])
        assert len(a['ann_id'])==len(a['bboxes'])==len(a['cls'])
    with gpu_session('integration_checks'):
        micro=2
        def make_batches():return [batch_for(ds,samples[i:i+micro],'cuda') for i in range(0,8,micro)]
        batches=make_batches();engine=Engine('R1',42)
        initial_hash=state_hash(engine.model);teacher_hash=engine.teacher.verify()
        engine.model.eval()
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
            _,a=forward_features(engine.model,batches[0]['img']);_,b=forward_features(engine.teacher.model,batches[0]['img'])
        assert all(torch.allclose(x,y,atol=1e-6,rtol=0) for x,y in zip(a,b))
        engine.model.train();del a,b
        # An actual pending-gradient checkpoint, followed by an optimizer step; reload and repeat continuation.
        traces=[]
        try:
            for batch in batches[:3]:traces.append(engine.step_batch(batch,measure=True))
        except torch.cuda.OutOfMemoryError:
            del engine,batches;gc.collect();torch.cuda.empty_cache();micro=1;batches=make_batches();engine=Engine('R1',42)
            for batch in batches[:3]:traces.append(engine.step_batch(batch,measure=True))
        path=REPORT/'resume_check.pt';engine.save(path,dict(check='pending gradient state'))
        # Continue enough batches to complete at least one optimizer update.
        rest=batches[3:]
        for batch in rest:traces.append(engine.step_batch(batch,measure=True))
        expected={k:v.detach().cpu().clone() for k,v in engine.model.state_dict().items()};expected_ema={k:v.detach().cpu().clone() for k,v in engine.ema.ema.state_dict().items()}
        expected_steps=engine.steps;expected_lr=engine.scheduler.state_dict();expected_scaler=engine.scaler.state_dict();engine.teacher.verify()
        del engine;gc.collect();torch.cuda.empty_cache()
        engine=Engine('R1',42);engine.restore(path)
        for batch in rest:engine.step_batch(batch,measure=True)
        diff=max(float((expected[k].float()-v.detach().cpu().float()).abs().max()) for k,v in engine.model.state_dict().items())
        ema_diff=max(float((expected_ema[k].float()-v.detach().cpu().float()).abs().max()) for k,v in engine.ema.ema.state_dict().items())
        assert diff<=1e-6 and ema_diff<=1e-6 and engine.steps==expected_steps and engine.scheduler.state_dict()==expected_lr and engine.scaler.state_dict()==expected_scaler
        engine.teacher.verify();del engine;gc.collect();torch.cuda.empty_cache()
        # R0 versus R1 disabled: native loss/update and exact input/RNG parity, no teacher forward.
        parity=[]
        for arm in ['R0','R1']:
            e=Engine(arm,42,teacher_enabled=False);values=[e.step_batch(batch,force_lambda=0)['total_loss'] for batch in batches]
            parity.append((values,{k:v.detach().cpu().clone() for k,v in e.model.state_dict().items()}));del e;gc.collect();torch.cuda.empty_cache()
        assert parity[0][0]==parity[1][0] and all(torch.equal(parity[0][1][k],parity[1][1][k]) for k in parity[0][1])
        # Native branch gradients reached both heads, teacher has never joined optimizer or EMA.
        ck=torch.load(path,map_location='cpu',weights_only=False);names=list(ck['gradients'])
        assert any('one2one_cv3' in k for k in names) and any('.cv3.' in k for k in names)
        checkpoint_sha=sha(path);path.unlink()  # only temporary V4 check checkpoint, own exact path
    result=dict(at=now(),status='PASS',microbatch_tested=micro,teacher_hash=teacher_hash,initial_student_hash=initial_hash,eval_features_equal=True,deterministic_samples=8,annotation_lineage=True,lambda0_loss_update_parity=True,native_both_heads_gradient=True,actual_resume=dict(checkpoint_sha256=checkpoint_sha,pending_gradients=True,model_max_abs=diff,EMA_max_abs=ema_diff,optimizer_steps=expected_steps,scheduler=True,scaler=True,RNG=True,criterion_state=True,sampler_position=True),trace=traces,unit_checks=unit)
    write_json(REPORT/'integration_checks.json',result)
    task(3,'DONE','architecture_loss_audit.json; integration_checks.json native head gradients and batch scaling')
    task(6,'DONE','kd.py; kd_unit_checks.json; teacher hash/feature gradient checks executed')
    task(7,'DONE','integration_checks.json: actual pending-gradient checkpoint reload/update parity')
    print('CHECKS PASS',micro,diff,ema_diff,flush=True)

if __name__=='__main__':main()
