import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import copy,gc,traceback
import numpy as np
import torch,psutil
from .common import *
from .dryrun import initialize
from .data import TensorStore,batch
from scripts.skin_multicondition_v4.engine import pure_model,rng_state,restore_rng
from scripts.optimization_stability_diagnostic.state import snapshot

def main(arm,resume=False):
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False
    cfg=read_json(CD/'protocol.json');lock=read_json(RD/'training_lock.json');assert arm in cfg['arms']
    assert sha(CD/'protocol.json')==lock['protocol_sha256']
    for p,h in lock['hashes'].items():assert sha(p)==h,p
    assert read_json(RD/'B0_reproduction.json')['status']=='PASS' and read_json(RD/'dryrun.json')['status']=='PASS'
    folder=UD/arm;folder.mkdir(exist_ok=True);mp=folder/'run_manifest.json'
    if mp.exists():
        old=read_json(mp)
        if old['status']=='COMPLETE':return
        assert resume and (folder/'last.pt').exists(),'Inspect interrupted run; never restart silently'
    else:assert not resume
    store=TensorStore();order=read_jsonl(CD/'order.jsonl');N=cfg['updates_per_branch'];per_epoch=cfg['updates_per_epoch'];lr=cfg['arms'][arm]
    manifest=dict(at=now(),status='RUNNING',arm=arm,lr=lr,pid=os.getpid(),create_time=psutil.Process().create_time(),initial_weights=str(B0),initial_sha256=sha(B0),protocol_sha256=sha(CD/'protocol.json'),resume=resume,target_updates=N,target_epochs=20)
    write_json(mp,manifest);task(5 if arm=='control' else 6,'IN_PROGRESS',str(folder))
    try:
        with session('gpu','train_'+arm) as deadline:
            model,criterion,ema,opt,scaler=initialize(lr);start=time.monotonic();step=0;skips=0;consecutive=0;assignment={};handles=[];torch.cuda.reset_peak_memory_stats()
            for head in ['one2many','one2one']:
                def capture(module,inp,out,head=head):assignment[head]=dict(positive_anchors=int(out[3].sum()),per_class=(out[2]>0).sum((0,1)).detach().cpu().tolist())
                handles.append(getattr(criterion,head).assigner.register_forward_hook(capture))
            def save(path):
                ck=dict(model=pure_model(model),ema=pure_model(ema.ema),EMA_updates=ema.updates,optimizer=opt.state_dict(),scaler=scaler.state_dict(),criterion={k:getattr(criterion,k) for k in ['updates','o2m','o2o']},RNG=rng_state(),step=step,skips=skips,arm=arm,protocol_sha256=manifest['protocol_sha256'],order_sha256=sha(CD/'order.jsonl'),next_indices=order[step]['indices'] if step<N else None)
                tmp=path.with_suffix('.tmp');torch.save(ck,tmp);tmp.replace(path)
            if resume:
                ck=torch.load(folder/'last.pt',map_location='cpu',weights_only=False);assert ck['arm']==arm and ck['protocol_sha256']==manifest['protocol_sha256']
                model.load_state_dict(ck['model'].state_dict());ema.ema.load_state_dict(ck['ema'].state_dict());ema.updates=ck['EMA_updates'];opt.load_state_dict(ck['optimizer']);scaler.load_state_dict(ck['scaler']);step=ck['step'];skips=ck['skips']
                for k,v in ck['criterion'].items():setattr(criterion,k,v)
                restore_rng(ck['RNG'])
                rows=read_jsonl(folder/'loss_trace.jsonl') if (folder/'loss_trace.jsonl').exists() else []
                extra=[r for r in rows if r['step']>step]
                if extra:jsonl(folder/f'uncheckpointed_before_resume_{step}.jsonl',extra);jsonl(folder/'loss_trace.jsonl',[r for r in rows if r['step']<=step])
                assert [r['step'] for r in rows if r['step']<=step]==list(range(1,step+1))
            else:
                initial=snapshot(model);write_json(folder/'initial_state.json',dict(state=initial,source_sha256=sha(B0)))
                buffers={k:v.clone() for k,v in model.named_buffers()};b=batch(store,order[0]['indices']);model.train()
                with torch.autocast('cuda',dtype=torch.float16):pred=model(b['img']);a=criterion(pred,b);z=model.loss(b,pred)
                assert torch.equal(a[0],z[0])
                with torch.no_grad():
                    for k,v in model.named_buffers():v.copy_(buffers[k])
                assert snapshot(model)==initial;write_json(folder/'native_call_parity.json',dict(status='PASS',BN_restored=True,max_abs=0.))
                del buffers,b,pred,a,z;save(folder/'last.pt')
            epoch_loss=[]
            while step<N:
                if time.monotonic()>deadline-90:save(folder/'last.pt');raise TimeoutError('INCOMPLETE_BUDGET checkpoint saved')
                entry=order[step];b=batch(store,entry['indices']);model.train();opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.float16):loss,items=model(b);loss=loss.sum()
                assert torch.isfinite(loss),'TECHNICAL_FAILURE nonfinite loss'
                scaler.scale(loss).backward();scaler.unscale_(opt);norm=torch.nn.utils.clip_grad_norm_(model.parameters(),10.)
                before=scaler.get_scale();scaler.step(opt);scaler.update()
                if scaler.get_scale()<before:
                    skips+=1;consecutive+=1;assert consecutive<5,'TECHNICAL_FAILURE5 AMP overflow';continue
                assert torch.isfinite(norm);consecutive=0;step+=1;ema.update(model)
                if step%per_epoch==0:criterion.update()
                row=dict(step=step,epoch=entry['epoch'],indices=entry['indices'],views=entry['views'],loss=float(loss.detach())/2,gradient_norm=float(norm),GT_batch=len(b['cls']),assignments=copy.deepcopy(assignment),scale=scaler.get_scale(),skips=skips,native_updates=criterion.updates,native_o2m=criterion.o2m,loss_components={k:float(v) for k,v in items.items()})
                with (folder/'loss_trace.jsonl').open('a',encoding='utf8') as f:f.write(__import__('json').dumps(row)+'\n')
                epoch_loss.append(row['loss'])
                if step%100==0 or step%per_epoch==0 or step==N:
                    save(folder/'last.pt');storage()
                    write_json(folder/'progress.json',dict(at=now(),status='RUNNING',arm=arm,step=step,target=N,completed_epochs=step//per_epoch,skips=skips,session_seconds=time.monotonic()-start,mean_recent_loss=float(np.mean(epoch_loss[-100:])),peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30))
                if step%per_epoch==0:
                    print('TRAIN',arm,'epoch',step//per_epoch,'/20','updates',step,'/',N,'mean_loss',float(np.mean(epoch_loss)),'seconds',time.monotonic()-start,flush=True);epoch_loss=[]
                    if step//per_epoch in [5,10,15,20]:save(folder/f'checkpoint_epoch_{step//per_epoch:02}.pt')
            assert step==N and criterion.updates==20
            save(folder/'last.pt')
            for h in handles:h.remove()
            for view,m in [('live',model),('EMA',ema.ema)]:
                torch.save(dict(model=pure_model(m).half(),ema=None,train_args=vars(model.args),epoch=19,version=__import__('ultralytics').__version__),folder/f'final_{view}.pt')
            manifest.update(status='COMPLETE',actual_updates=step,epochs=20,skipped_steps=skips,criterion_updates=20,session_seconds=time.monotonic()-start,peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,checkpoints={p.name:sha(p) for p in folder.glob('*.pt')})
            task(5 if arm=='control' else 6,'DONE',f'{step} successful updates;20 epochs; final live primary')
    except BaseException:
        manifest.update(status='INTERRUPTED',exception=traceback.format_exc());raise
    finally:
        manifest['updated_at']=now();write_json(mp,manifest)
        if (folder/'progress.json').exists():p=read_json(folder/'progress.json');p['status']=manifest['status'];write_json(folder/'progress.json',p)
    print('TRAIN COMPLETE',arm,flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('arm',choices=['control','candidate']);p.add_argument('--resume',action='store_true');a=p.parse_args();main(a.arm,a.resume)
