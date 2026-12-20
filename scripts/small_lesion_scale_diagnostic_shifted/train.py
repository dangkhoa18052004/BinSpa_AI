"""Locked49-pair native detector training with complete resumable state."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import copy,random,gc,argparse,traceback
import numpy as np
import torch,psutil
from ultralytics import YOLO
from ultralytics.utils.torch_utils import ModelEMA
from .common import *
from .evaluation import make_coco,predictions,evaluate
from scripts.skin_multicondition_v4.data import settings
from scripts.skin_multicondition_v4.engine import pure_model,rng_state,restore_rng

def batch(items,indices):
 xs=[items[i] for i in indices]
 return dict(img=torch.stack([x['img'] for x in xs]).cuda().float()/255,cls=torch.cat([x['cls'] for x in xs]).cuda(),bboxes=torch.cat([x['bboxes'] for x in xs]).cuda(),batch_idx=torch.cat([torch.full((len(x['cls']),),j) for j,x in enumerate(xs)]).cuda())

def main(arm,resume=False,step0_only=False):
 torch.set_num_threads(4);torch.backends.cudnn.benchmark=False
 cfg=read_json(CD/'protocol.json');lock=read_json(RD/'training_lock.json');assert sha(CD/'protocol.json')==lock['protocol_sha256']
 for p,h in lock['hashes'].items():assert sha(p)==h,f'Locked input/code changed: {p}'
 assert sha(WEIGHTS)==cfg['weights_sha256'];assert read_json(RD/'geometry_checks.json')['manually_viewed'];assert read_json(RD/'evaluation_checks.json')['status']=='PASS'
 cached=torch.load(UD/'paired_tensors_uint8.pt',weights_only=False);items=cached[0::2] if arm=='A' else cached[1::2];del cached;assert len(items)==49
 targets=read_json(RD/'paired_manifest.json')['canonical_targets'];order=read_json(CD/'pair_order.json')['updates'];coco=make_coco(items);folder=UD/arm;folder.mkdir(exist_ok=True)
 statefile=folder/'run_manifest.json'
 if statefile.exists():
  old=read_json(statefile)
  if old['status']=='COMPLETE':return
  assert resume and (folder/'last.pt').exists(),'Inspect failed run before retrying'
 else:assert not resume
 manifest=dict(at=now(),arm=arm,status='RUNNING',pid=os.getpid(),create_time=psutil.Process().create_time(),protocol_sha256=sha(CD/'protocol.json'),initial_weights_sha256=sha(WEIGHTS),pair_order_sha256=sha(CD/'pair_order.json'),tensor_sha256=sha(UD/'paired_tensors_uint8.pt'),resume=resume)
 write_json(statefile,manifest);task(6 if arm=='A' else 7,'IN_PROGRESS',str(folder))
 try:
  with session('gpu',arm) as deadline:
   torch.cuda.reset_peak_memory_stats();random.seed(2026);np.random.seed(2026);torch.manual_seed(2026);torch.cuda.manual_seed_all(2026)
   model=YOLO(str(WEIGHTS)).model.float().cuda();args=settings();args.epochs=20;args.lr0=.001;args.weight_decay=0.;model.args=args
   for p in model.parameters():p.requires_grad_(True)
   criterion=model.init_criterion();model.criterion=criterion;ema=ModelEMA(model);optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=0);scaler=torch.amp.GradScaler('cuda',init_scale=1024,growth_interval=1000000)
   step=0;skip=0;consecutive_skips=0;assignment={};handles=[];start=time.monotonic()
   for name in ['one2many','one2one']:
    def capture(module,inp,out,name=name):assignment[name]=dict(positive_anchors=int(out[3].sum()),per_class=(out[2]>0).sum((0,1)).detach().cpu().tolist())
    handles.append(getattr(criterion,name).assigner.register_forward_hook(capture))
   def save(path):
    ck=dict(model=pure_model(model),ema=pure_model(ema.ema),EMA_updates=ema.updates,optimizer=optimizer.state_dict(),scaler=scaler.state_dict(),criterion={k:getattr(criterion,k) for k in ['updates','o2m','o2o']},RNG=rng_state(),step=step,skips=skip,arm=arm,protocol_sha256=sha(CD/'protocol.json'),tensor_sha256=manifest['tensor_sha256'],pair_order_sha256=manifest['pair_order_sha256'],next_pair_indices=order[step] if step<1000 else None)
    temp=path.with_suffix('.tmp');torch.save(ck,temp);temp.replace(path)
   if resume:
    ck=torch.load(folder/'last.pt',map_location='cpu',weights_only=False)
    assert ck['arm']==arm and ck['protocol_sha256']==manifest['protocol_sha256'] and ck['tensor_sha256']==manifest['tensor_sha256'] and ck['pair_order_sha256']==manifest['pair_order_sha256']
    model.load_state_dict(ck['model'].state_dict());ema.ema.load_state_dict(ck['ema'].state_dict());ema.updates=ck['EMA_updates'];optimizer.load_state_dict(ck['optimizer']);scaler.load_state_dict(ck['scaler']);step=ck['step'];skip=ck['skips']
    for k,v in ck['criterion'].items():setattr(criterion,k,v)
    restore_rng(ck['RNG'])
   else:
    buffers={k:v.detach().clone() for k,v in model.named_buffers()};b=batch(items,order[0]);model.train()
    with torch.autocast('cuda',dtype=torch.float16):pred=model(b['img']);a=criterion(pred,b);z=model.loss(b,pred)
    assert torch.equal(a[0],z[0]);write_json(folder/'native_call_parity.json',dict(status='PASS',max_abs=float((a[0]-z[0]).detach().abs().max()),BN_restored=True))
    with torch.no_grad():
     for k,v in model.named_buffers():v.copy_(buffers[k])
    del buffers,b,pred,a,z;save(folder/'last.pt')
   def assess(view='live'):
    out=folder/f'step_{step:04}'/view;out.mkdir(parents=True,exist_ok=True);records,trace=predictions(model if view=='live' else ema.ema,items,deadline);jsonl(out/'predictions.jsonl',records);write_json(out/'cap_trace.json',trace)
    result=evaluate(coco,records,trace,targets,arm,step);result.update(weights_view=view,predictions_sha256=sha(out/'predictions.jsonl'),native_updates=criterion.updates,skipped_steps=skip);write_json(out/'metrics.json',result)
    return result
   while True:
    assert time.monotonic()<deadline-30,'INCOMPLETE_BUDGET'
    if step%50==0:
     p=folder/f'step_{step:04}/live/metrics.json'
     result=read_json(p) if p.exists() else assess()
     if step in [0,400,1000] and not(folder/f'step_{step:04}/EMA/metrics.json').exists():assess('EMA')
     if step in [400,1000] and not(folder/f'checkpoint_{step}.pt').exists():save(folder/f'checkpoint_{step}.pt')
     write_json(folder/'progress.json',dict(at=now(),status='RUNNING',arm=arm,step=step,target=1000,skips=skip,session_seconds=time.monotonic()-start,AP50=result['AP50'],tiny=result['canonical_cohorts']['tiny'],peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30))
     print(arm,'step',step,'tiny',result['canonical_cohorts']['tiny'],'AP50',result['AP50'],flush=True)
     if step0_only:
      assert step==0
      manifest.update(status='STEP0_COMPLETE',actual_optimizer_updates=0,native_loss_parity='PASS');return
     if step==1000:break
    optimizer.zero_grad(set_to_none=True);b=batch(items,order[step]);model.train()
    with torch.autocast('cuda',dtype=torch.float16):loss,lossitems=model(b);loss=loss.sum()
    assert torch.isfinite(loss),'NUMERICAL_FAILURE: nonfinite loss'
    scaler.scale(loss).backward();scaler.unscale_(optimizer);norm=torch.nn.utils.clip_grad_norm_(model.parameters(),10.);old_scale=scaler.get_scale();scaler.step(optimizer);scaler.update()
    if scaler.get_scale()<old_scale:
     skip+=1;consecutive_skips+=1;assert consecutive_skips<5,'NUMERICAL_FAILURE:5 consecutive AMP overflow skips';continue
    assert torch.isfinite(norm),'NUMERICAL_FAILURE gradient';consecutive_skips=0;step+=1;ema.update(model)
    if step%50==0:criterion.update();save(folder/'last.pt');storage()
    row=dict(step=step,pair_indices=order[step-1],loss=float(loss.detach())/2,gradient_norm=float(norm),GT_batch=len(b['cls']),assignments=assignment,scale=scaler.get_scale(),skips=skip,native_updates=criterion.updates,native_o2m=criterion.o2m)
    with(folder/'loss_trace.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(row)+'\n')
   assert step==1000 and criterion.updates==20;save(folder/'last.pt')
   for h in handles:h.remove()
   manifest.update(status='COMPLETE',actual_optimizer_updates=step,skipped_steps=skip,peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,session_seconds=time.monotonic()-start,checkpoints={p.name:sha(p) for p in folder.glob('*.pt')})
   assert len(list(folder.glob('step_*/live/metrics.json')))==21
   task(6 if arm=='A' else 7,'DONE',str(folder)+';1000 successful updates and21 checkpoints evaluated')
 except BaseException:
  manifest.update(status='INTERRUPTED',exception=traceback.format_exc());raise
 finally:
  manifest['updated_at']=now();write_json(statefile,manifest)
  if(folder/'progress.json').exists():p=read_json(folder/'progress.json');p['status']=manifest['status'];write_json(folder/'progress.json',p)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--arm',choices=['A','B'],required=True);p.add_argument('--resume',action='store_true');p.add_argument('--step0-only',action='store_true');a=p.parse_args();main(a.arm,a.resume,a.step0_only)
