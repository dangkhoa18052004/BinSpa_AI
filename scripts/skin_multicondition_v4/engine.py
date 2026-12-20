"""Explicit native-loss training state with complete accumulation/criterion resume."""
import copy
import random
import numpy as np
import torch
from ultralytics.utils.torch_utils import ModelEMA
from .common import *
from .kd import load_model,Teacher,forward_features,roi_loss

def rng_state():
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all())

def restore_rng(r):
    random.setstate(r['python']);np.random.set_state(r['numpy']);torch.set_rng_state(r['torch'].cpu());torch.cuda.set_rng_state_all([x.cpu() for x in r['cuda']])

def pure_model(model):
    out=copy.deepcopy(model).cpu().float()
    if hasattr(out,'criterion'):delattr(out,'criterion')
    for m in out.modules():
        assert not m._forward_hooks and not m._forward_pre_hooks
    assert not any('teacher' in k for k in out.state_dict())
    return out

class Engine:
    def __init__(self,arm,seed,device='cuda',teacher_enabled=True):
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        self.arm=arm;self.seed=seed;self.model=load_model(device).train();self.criterion=self.model.init_criterion()
        decay=[];nodecay=[];bias=[]
        for name,p in self.model.named_parameters():
            (bias if name.endswith('.bias') else nodecay if p.ndim<2 else decay).append(p)
        self.optimizer=torch.optim.AdamW([dict(params=decay,weight_decay=.0005),dict(params=nodecay,weight_decay=0.),dict(params=bias,weight_decay=0.)],lr=5e-5,betas=(.9,.999))
        self.scheduler=torch.optim.lr_scheduler.LambdaLR(self.optimizer,lr_lambda=lambda e:1-e/30*(1-.01))
        # Numerical correction evidenced by amp_diagnosis.json: default65536 overflows even R0.
        # Shared1024 scale avoids silently skipped updates and preserves identical optimizer counts.
        self.scaler=torch.amp.GradScaler('cuda',init_scale=1024,growth_interval=1000000);self.ema=ModelEMA(self.model)
        self.teacher=Teacher(device) if arm=='R1' and teacher_enabled else None
        self.steps=0;self.pending=0;self.epoch=0;self.position=0
        self.optimizer.zero_grad(set_to_none=True)
    def step_batch(self,batch,measure=False,force_lambda=None):
        B=len(batch['img']);lam=.1*min(self.steps/143,1) if self.teacher else 0.
        if force_lambda is not None:lam=force_lambda
        with torch.autocast('cuda',dtype=torch.float16):
            preds,features=forward_features(self.model,batch['img'])
            native,items=self.criterion(preds,batch);gt=native.sum();kd=gt*0
            counts={k:0 for k in PROTECTED};sizes={s:0 for s in SIZES};hits=0;matched=[]
            if self.teacher is not None and force_lambda!=0:
                tf,rois,classes,idx,hits,_=self.teacher(batch)
                kd=roi_loss(features,tf,rois,classes,self.model.model[-1].stride)
                counts={k:int((classes==k).sum()) for k in PROTECTED}
                matched=batch['ann_id'][idx].detach().cpu().tolist()
                side=((rois[:,3]-rois[:,1])*(rois[:,4]-rois[:,2])).sqrt()
                for i,s in enumerate(SIZES):sizes[s]=int(((side>=([0,8,16,32][i]))&(side<([8,16,32,float('inf')][i]))).sum())
            total=gt+B*lam*kd
        assert torch.isfinite(total),'BLOCKED_RECIPE: nonfinite loss'
        telemetry={}
        if measure:
            # Feature-gradient norms directly at audited neck tensors, before AMP scaling.
            gg=torch.autograd.grad(gt,features,retain_graph=True,allow_unused=True)
            kg=torch.autograd.grad(B*lam*kd,features,retain_graph=True,allow_unused=True)
            norm=lambda gs:float(torch.sqrt(sum(g.float().square().sum() for g in gs if g is not None)))
            gn=norm(gg);kn=norm(kg)
            telemetry=dict(GT_gradient_norm=gn,KD_gradient_norm=kn,gradient_ratio=kn/max(gn,1e-20))
        self.scaler.scale(total).backward();self.pending+=B;self.position+=B
        assert self.pending<=8
        if self.pending==8:
            self.scaler.unscale_(self.optimizer);norm=torch.nn.utils.clip_grad_norm_(self.model.parameters(),10.)
            assert torch.isfinite(norm),'BLOCKED_RECIPE: nonfinite gradient'
            old_scale=self.scaler.get_scale();self.scaler.step(self.optimizer);self.scaler.update()
            assert self.scaler.get_scale()>=old_scale,'BLOCKED_RECIPE: AMP skipped optimizer step'
            self.optimizer.zero_grad(set_to_none=True);self.steps+=1;self.pending=0;self.ema.update(self.model)
        return dict(GT_loss=float(gt.detach())/B,KD_loss=float(kd.detach()),total_loss=float(total.detach())/B,lambda_value=lam,steps=self.steps,pending_images=self.pending,position=self.position,KD_counts=counts,KD_sizes=sizes,matched_annotation_ids=matched,parent_ids=batch['parent_ids'],cap_hits=hits,**telemetry)
    def end_epoch(self):
        assert self.position==380
        self.criterion.update();self.scheduler.step();self.epoch+=1;self.position=0
    def save(self,path,extra=None):
        state=dict(model=pure_model(self.model),ema=pure_model(self.ema.ema),updates=self.ema.updates,optimizer=self.optimizer.state_dict(),scheduler=self.scheduler.state_dict(),scaler=self.scaler.state_dict(),gradients={k:p.grad.detach().cpu().clone() for k,p in self.model.named_parameters() if p.grad is not None},rng=rng_state(),criterion_state={k:getattr(self.criterion,k) for k in ['updates','o2m','o2o']},global_step=self.steps,pending_images=self.pending,epoch=self.epoch,position=self.position,arm=self.arm,seed=self.seed,teacher_reference=dict(path=str(WEIGHTS),sha256=sha(WEIGHTS)),protocol_sha256=sha(CONFIG/'protocol.json'),train_args=vars(self.model.args),version=__import__('ultralytics').__version__,extra=extra or {})
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix('.tmp');torch.save(state,temp);temp.replace(path)
    def restore(self,path):
        ck=torch.load(path,map_location='cpu',weights_only=False)
        assert ck['arm']==self.arm and ck['seed']==self.seed and ck['protocol_sha256']==sha(CONFIG/'protocol.json')
        assert ck['teacher_reference']['sha256']==sha(WEIGHTS)
        self.model.load_state_dict(ck['model'].state_dict());self.ema.ema.load_state_dict(ck['ema'].state_dict());self.ema.updates=ck['updates']
        self.optimizer.load_state_dict(ck['optimizer']);self.scheduler.load_state_dict(ck['scheduler']);self.scaler.load_state_dict(ck['scaler'])
        for k,v in ck['criterion_state'].items():setattr(self.criterion,k,v)
        for k,p in self.model.named_parameters():p.grad=ck['gradients'][k].to(p.device) if k in ck['gradients'] else None
        self.steps=ck['global_step'];self.pending=ck['pending_images'];self.epoch=ck['epoch'];self.position=ck['position'];restore_rng(ck['rng'])
        return ck['extra']
