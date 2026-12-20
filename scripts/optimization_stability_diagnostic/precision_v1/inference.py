"""Local, temporary decode-cache guard. Native forward and postprocess stay frozen."""
from contextlib import contextmanager
from types import MethodType
import torch
from scripts.context_detail_diagnostic.tensor_inference import predictions as frozen_predictions

@contextmanager
def decode_guard(model, events=None, expected_dtype=torch.float16):
    head=model.model[-1];original=head._get_decode_boxes
    owned=head.__dict__.get('_get_decode_boxes');signature=None
    events=[] if events is None else events
    def guarded(this,x):
        nonlocal signature
        features=x['feats'];first=features[0]
        assert all(f.dtype==expected_dtype and f.device==first.device for f in features)
        key=tuple((tuple(f.shape),str(f.dtype),str(f.device)) for f in features)
        n=sum(f.shape[-2]*f.shape[-1] for f in features)
        reasons=[]
        if signature!=key:reasons.append('feature_dtype_device_shape_signature')
        if this.shape!=first.shape:reasons.append('head_shape')
        for attr,shape in [('anchors',(2,n)),('strides',(1,n))]:
            t=getattr(this,attr,None)
            if t is None or tuple(t.shape)!=shape:reasons.append(attr+'_layout')
            if t is None or t.dtype!=first.dtype:reasons.append(attr+'_dtype')
            if t is None or t.device!=first.device:reasons.append(attr+'_device')
        if reasons:this.shape=None
        result=original(x)
        assert this.shape==first.shape
        assert this.anchors.dtype==this.strides.dtype==first.dtype
        assert this.anchors.device==this.strides.device==first.device
        assert tuple(this.anchors.shape)==(2,n) and tuple(this.strides.shape)==(1,n)
        events.append(dict(feature_key=key,invalidated=bool(reasons),reasons=reasons,cache_dtype=str(this.anchors.dtype),cache_device=str(this.anchors.device),cache_shape=list(this.anchors.shape)))
        signature=key
        return result
    head._get_decode_boxes=MethodType(guarded,head)
    try:yield events
    finally:
        if owned is None:del head.__dict__['_get_decode_boxes']
        else:head._get_decode_boxes=owned

def predictions(model,items,deadline,events=None):
    with decode_guard(model,events):return frozen_predictions(model,items,deadline)
