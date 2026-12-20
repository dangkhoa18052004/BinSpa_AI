"""External teacher and transient feature hooks. No custom objects stored on student."""
import hashlib
import torch
import torch.nn.functional as F
from torchvision.ops import roi_align,box_iou
from ultralytics import YOLO
from .common import *

def state_hash(model):
    h=hashlib.sha256()
    for k,v in model.state_dict().items():h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def load_model(device):
    from .data import settings
    model=YOLO(str(WEIGHTS)).model.float().to(device)
    model.args=settings();model.names=dict(enumerate(LABELS));model.set_head_attr(max_det=2000)
    assert model.model[-1].nc==8
    for p in model.parameters():p.requires_grad_(True)
    return model

def forward_features(model,x):
    features=[]
    handle=model.model[-1].register_forward_pre_hook(lambda module,args:features.extend(tuple(args[0])))
    try:out=model(x)
    finally:handle.remove()
    assert len(features)==len(model.model[-1].stride)
    return out,features

def gt_boxes(batch):
    xywh=batch['bboxes'];xyxy=torch.cat((xywh[:,:2]-xywh[:,2:]/2,xywh[:,:2]+xywh[:,2:]/2),1)
    h,w=batch['img'].shape[-2:];return xyxy*xyxy.new_tensor([w,h,w,h])

def match(pred,batch):
    boxes=gt_boxes(batch);classes=batch['cls'].flatten().long();indices=[];cap_hits=0
    thresholds=pred.new_tensor(THRESHOLDS)
    for b,p in enumerate(pred):
        # Head top-k cap counts all scores; also log threshold-surviving capped rows.
        cap_hits+=int(len(p)>=2000)
        p=p[p[:,4]>=thresholds[p[:,5].long()]]
        for k in PROTECTED:
            ix=torch.where((batch['batch_idx']==b)&(classes==k))[0]
            pp=p[p[:,5]==k];pp=pp[torch.argsort(pp[:,4],descending=True,stable=True)]
            if len(ix)==0 or len(pp)==0:continue
            overlaps=box_iou(pp[:,:4].float(),boxes[ix].float());used=set()
            for row in overlaps:
                if used:row[list(used)]=-1
                value,j=row.max(0);j=int(j)
                if value>=.5:indices.append(int(ix[j]));used.add(j)
    idx=torch.tensor(indices,dtype=torch.long,device=boxes.device)
    rois=torch.cat((batch['batch_idx'][idx,None].float(),boxes[idx]),1)
    return rois,classes[idx],idx,cap_hits

def roi_loss(student,teacher,rois,classes,strides):
    if len(rois)==0:return sum(f.sum()*0 for f in student)
    levels=[]
    for sf,tf,stride in zip(student,teacher,strides):
        a=roi_align(sf.float(),rois.float(),output_size=(3,3),spatial_scale=1/float(stride),sampling_ratio=-1,aligned=True)
        b=roi_align(tf.detach().float(),rois.float(),output_size=(3,3),spatial_scale=1/float(stride),sampling_ratio=-1,aligned=True)
        a=F.normalize(a,p=2,dim=1,eps=1e-6);b=F.normalize(b,p=2,dim=1,eps=1e-6)
        levels.append(((a-b)**2).sum(1).mean((1,2)))
    per_roi=torch.stack(levels).mean(0)
    return torch.stack([per_roi[classes==k].mean() for k in PROTECTED if (classes==k).any()]).mean()

class Teacher:
    def __init__(self,device):
        self.model=load_model(device).eval();self.model.model[-1].end2end=True
        for p in self.model.parameters():p.requires_grad_(False)
        self.initial_hash=state_hash(self.model)
    @torch.no_grad()
    def __call__(self,batch):
        out,features=forward_features(self.model,batch['img']);pred=out[0] if isinstance(out,tuple) else out
        assert pred.ndim==3 and pred.shape[-1]==6,'Expected decoded one2one xyxy score class'
        rois,classes,idx,hits=match(pred,batch)
        return features,rois,classes,idx,hits,pred
    def verify(self):
        assert all(p.grad is None and not p.requires_grad for p in self.model.parameters())
        assert not self.model.training and state_hash(self.model)==self.initial_hash
        return self.initial_hash
