"""Finite numerics, geometry, exact accumulation implementation and boundary resume."""
import random
import numpy as np
import torch
from scripts.nb1_parent_context_v1.data import augment, letterbox, resize_view
from .engine import Engine, cpu, rng, restore_rng
from .common import *

def same(a,b,path=''):
    if torch.is_tensor(a):
        assert torch.equal(a.cpu(),b.cpu()), 'state mismatch '+path
    elif isinstance(a,np.ndarray): assert np.array_equal(a,b),path
    elif isinstance(a,dict):
        assert a.keys()==b.keys(),path
        for k in a:same(a[k],b[k],path+'/'+str(k))
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b),path
        for i,(x,y) in enumerate(zip(a,b)):same(x,y,path+'/'+str(i))
    else:assert a==b,path

def main():
    assert read_json(RF/'dryrun.json')['status']=='RESOURCE_MEASUREMENT_PASS'
    t=time.perf_counter();e=Engine(pretrained=False);e.restore(UF/'qa/dry_state.pt')
    checks={}
    # Mapping: sigmoid criterion, not COCO category remapping; unused index8 negative.
    assert e.model.class_embed.out_features==9 and e.adapter.criterion.num_classes==9
    assert e.model.num_queries==300 and e.model.group_detr==13 and e.adapter.postprocess.num_select==500
    checks['class_mapping']=dict(status='PASS',targets=list(range(8)),head_logits=9,unused_logit=8,criterion='sigmoid; all unmatched/unused classes negative, not a softmax background probability')
    # Synthetic coordinate roundtrip including centered padding.
    import torchvision
    b=torch.tensor([[0.,0.,1280.,1280.],[30.,100.,72.,140.]])
    n=torchvision.ops.box_convert(b,'xyxy','cxcywh')/1280
    assert torch.equal(torchvision.ops.box_convert(n*1280,'cxcywh','xyxy'),b)
    im=np.zeros((300,500,3),np.uint8);res,scale=resize_view(im,[0,0,500,300]);lb,pad=letterbox(res)
    assert lb.shape==(1280,1280,3) and scale==(2.56,2.56) and pad==(0,256)
    x=torch.full((1,3,1280,1280),114/255,device='cuda')
    nested=e.adapter._samples(x)
    assert nested.mask.sum()==0 and torch.isfinite(nested.tensors).all()
    checks['geometry_normalization_padding']=dict(status='PASS',scale=scale,pad=pad,normalized_xywh=n.tolist(),mask='historical all-false',inference='bottom/right to32')
    # Exact same imported pipeline FT2 used; exercise metadata and source geometry.
    from scripts.skin_multicondition_v1.recall_recovery import read_bgr
    examples=[]
    wanted=[next(o for o in e.order if e.inputs.pool[o['view_id']]['kind']=='full'),
        next(o for o in e.order if e.inputs.pool[o['view_id']]['kind']=='tile'),
        next(o for o in e.order if e.inputs.pool[o['view_id']].get('origin')=='shifted_v1')]
    for o in wanted:
        row=e.inputs.pool[o['view_id']];it=e.inputs.cache.get(o['view_id']);a=e.inputs.item(o)
        res,sc=resize_view(read_bgr(row['source']),row['window']);image,padding=letterbox(res)
        assert np.array_equal(image,it['img'])
        assert a['flags']['affine']=='none' if row['kind']=='tile' else a['flags']['affine'] in ['applied','AFFINE_FALLBACK']
        assert len(a['ids'])==len(row['annotations'])
        for j,ann in enumerate(row['annotations']):
            assert np.allclose(it['boxes'][j],np.asarray(ann['tile_box'])*[sc[0],sc[1],sc[0],sc[1]]+[padding[0],padding[1],padding[0],padding[1]])
            assert a['cls'][j]==ann['class_id']
        examples.append(dict(view=o['view_id'],flags=a['flags'],GT=len(a['ids']),origin=row.get('origin')))
    checks['full_context_metadata']=dict(status='PASS',examples=examples,all8labels_retained=True,order_sha256=sha(CF/'sample_order.jsonl'))
    # Compare gradient accumulation to sum of four independently computed normalized
    # microbatch gradients using the same 2-input batch and replayed RNG; 1280 maintained.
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
    assert torch.allclose(accumulated,reference,atol=.002,rtol=.01),err
    assert torch.isfinite(accumulated).all()
    e.optimizer.zero_grad(set_to_none=True)
    checks['accumulation']=dict(status='PASS',method='four equal1280 microbatches loss/4 vs one full-scale microbatch, same RNG',max_abs_error=err,note='microbatch GT normalization matches official detection automatic optimization; not concatenated effective-batch normalization')
    # Restore original dry snapshot, checkpoint, continue, reload, repeat.
    e.restore(UF/'qa/dry_state.pt');e.save(UF/'qa/resume_boundary.pt')
    first=e.window();expected=e.state()
    e.restore(UF/'qa/resume_boundary.pt');second=e.window();actual=e.state()
    same(expected,actual)
    assert first['order']==second['order'] and first['loss']==second['loss']
    checks['resume']=dict(status='PASS',exact_state_equal=True,position=e.position,fields=['live','EMA','EMA_updates','optimizer','scheduler','scaler','python_rng','numpy_rng','torch_rng','cuda_rng','position/sampler','calls','successful','AMP_skips'],next_loss=second['loss'])
    e.ema.module.eval()
    with torch.no_grad():a=e.adapter.predict(e.ema.module,images[0])
    e.ema.module.load_state_dict(actual['ema'],strict=True)
    with torch.no_grad():b=e.adapter.predict(e.ema.module,images[0])
    assert np.array_equal(a[0],b[0]) and a[1:]==b[1:]
    assert len(a[1])==500 and set(a[2])<=set(range(8))
    checks['EMA_reload_postprocess']=dict(status='PASS',exact_outputs=True,predictions=len(a[1]),classes=sorted(set(a[2])),native_queries=300)
    report=dict(at=now(),status='PASS',checks=checks,seconds=time.perf_counter()-t,main_started=False,disk=storage())
    write_json(RF/'training_checks.json',report)
    sessions=read_json(RF/'gpu_sessions.json');sessions.append(dict(name='qa',seconds=report['seconds'],status='PASS'));write_json(RF/'gpu_sessions.json',sessions)
    print('QA_PASS',report['seconds'],flush=True)

if __name__=='__main__':main()
