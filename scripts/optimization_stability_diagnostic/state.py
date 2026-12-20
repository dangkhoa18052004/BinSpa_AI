import hashlib
import torch
from .common import *

def tensor_hash(t):
 t=t.detach().cpu().contiguous();h=hashlib.sha256();h.update(str(t.dtype).encode());h.update(str(tuple(t.shape)).encode());h.update(t.numpy().tobytes());return h.hexdigest()
def snapshot(model):return dict(parameters={n:tensor_hash(t) for n,t in model.named_parameters()},buffers={n:tensor_hash(t) for n,t in model.named_buffers()})
def inventory(model):
 result=[]
 for name,m in model.named_modules():
  if isinstance(m,torch.nn.modules.batchnorm._BatchNorm):result.append(dict(name=name,type=type(m).__name__,affine=m.affine,track_running_stats=m.track_running_stats,momentum=m.momentum,training=m.training,num_features=m.num_features,running_mean_sha256=tensor_hash(m.running_mean) if m.running_mean is not None else None,running_var_sha256=tensor_hash(m.running_var) if m.running_var is not None else None,num_batches_tracked=int(m.num_batches_tracked) if m.num_batches_tracked is not None else None,has_stats=m.running_mean is not None and m.running_var is not None))
 return result
def eligible(model):return {n:m for n,m in model.named_modules() if isinstance(m,torch.nn.modules.batchnorm._BatchNorm) and m.track_running_stats and m.running_mean is not None and m.running_var is not None and m.num_batches_tracked is not None}
def runtime(model):
 head=model.model[-1];return dict(training=model.training,head_training=head.training,head_end2end=bool(head.end2end),head_max_det=head.max_det,head_shape=str(getattr(head,'shape',None)),head_anchors_sha256=tensor_hash(head.anchors) if hasattr(head,'anchors') else None,head_strides_sha256=tensor_hash(head.strides) if hasattr(head,'strides') else None)
def compare_records(a,b,tol=1e-6):
 import numpy as np
 assert len(a)==len(b);boxmax=scoremax=0.
 for x,y in zip(a,b):
  assert x['image_id']==y['image_id'] and x['image_size']==y['image_size'];assert len(x['predictions'])==len(y['predictions'])
  for p,q in zip(x['predictions'],y['predictions']):
   assert p['class_id']==q['class_id'];boxmax=max(boxmax,float(np.max(abs(np.array(p['bbox_xyxy'])-np.array(q['bbox_xyxy'])))));scoremax=max(scoremax,abs(p['detector_score']-q['detector_score']))
 assert boxmax<=tol and scoremax<=tol,(boxmax,scoremax)
 return dict(status='PASS',records=len(a),bbox_max_abs=boxmax,score_max_abs=scoremax)
