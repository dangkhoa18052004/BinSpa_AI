"""Exact V3.1 quality gate; isolated imports."""
from .common import LABELS,PROTECTED
def gate(m,b,ap,bap,new_weights=False):
    out={};eps=1e-12
    def low(name,value,target):out[name]=None if value is None or target is None else bool(value+eps>=target)
    low('recall_gain',m['recall'],b['recall']+(.01 if new_weights else .02))
    low('small_recall',m['small_recall'],b['small_recall']+(0 if new_weights else .02) if b['small_recall'] is not None else None)
    low('precision',m['precision'],b['precision']+(0 if new_weights else .01))
    out['FP_per_image']=m['FP_per_image']<=b['FP_per_image']*(1 if new_weights else .95)+eps
    for k in range(8):
        if new_weights and k not in PROTECTED:continue
        x,ref=m['per_class'][k],b['per_class'][k];delta=0 if k in [4,7] else .01 if k==6 else .02
        low('recall_'+LABELS[k],x['recall'],ref['recall']-delta if ref['recall'] is not None else None)
        if k in PROTECTED:low('precision_'+LABELS[k],x['precision'],ref['precision']-.02 if ref['precision'] is not None else None)
    if not new_weights:
        low('macro_acne',m['macro_acne_recall'],b['macro_acne_recall']);low('macro_F1',m['macro_F1'],b['macro_F1']);low('AP500_raw',ap,bap)
    return dict(passes=all(v is True for v in out.values()),checks=out,failed=[k for k,v in out.items() if v is not True])
