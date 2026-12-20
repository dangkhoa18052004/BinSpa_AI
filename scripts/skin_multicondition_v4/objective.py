"""Exact V3.1 Objective class; isolated imports."""
import numpy as np
from .common import LABELS,PROTECTED
class Objective:
    def __init__(self,reference,gt,sz,n):
        self.ref=reference;self.gt=np.asarray(gt,float);self.sz=np.asarray(sz,float);self.n=n
    def batch(self,counts):
        tp=counts[:,:,0];fp=counts[:,:,1];valid=self.gt>0
        recall=np.divide(tp,self.gt,out=np.zeros_like(tp,dtype=float),where=self.gt>0)
        prec=np.divide(tp,tp+fp,out=np.zeros_like(tp,dtype=float),where=tp+fp>0)
        f1=np.divide(2*tp,self.gt+tp+fp,out=np.zeros_like(tp,dtype=float),where=self.gt+tp+fp>0)
        R=tp.sum(1)/self.gt.sum();S=counts[:,:,2].sum(1)/self.sz[0] if self.sz[0] else np.full(len(counts),np.nan)
        P=np.divide(tp.sum(1),tp.sum(1)+fp.sum(1),out=np.zeros(len(counts)),where=tp.sum(1)+fp.sum(1)>0)
        F=fp.sum(1)/self.n;macro=recall[:,valid].mean(1);acne=recall[:,:5][:,valid[:5]].mean(1);F1=f1[:,valid].mean(1)
        b=self.ref;violations=[];names=[]
        def low(value,target,name,den=.01):
            if target is not None:names.append(name);violations.append(np.maximum(target-value-1e-12,0)/den)
        def high(value,target,name,den):names.append(name);violations.append(np.maximum(value-target-1e-12,0)/den)
        low(R,b['recall'],'recall');low(P,b['precision'],'precision');high(F,b['FP_per_image'],'FP',max(1,.05*b['FP_per_image']))
        if self.sz[0]:low(S,b['small_recall'],'small')
        for k in range(8):
            if not self.gt[k]:continue
            base=b['per_class'][k]
            loss=0 if k in [4,7] else .01 if k==6 else .02
            low(recall[:,k],base['recall']-loss,f'recall_{LABELS[k]}')
            if k in PROTECTED and base['precision'] is not None:low(prec[:,k],base['precision']-.02,f'precision_{LABELS[k]}')
        low(acne,b['macro_acne_recall'],'macro_acne');low(F1,b['macro_F1'],'macro_F1')
        violation=np.stack(violations,axis=1).sum(1)
        parts=[(R-b['recall'])/.02,(P-b['precision'])/.01]
        if self.sz[0]:parts.append((S-b['small_recall'])/.02)
        if b['FP_per_image']>0:parts.append((b['FP_per_image']-F)/(.05*b['FP_per_image']))
        J=np.stack(parts,axis=1).min(1)
        values=np.stack([R,S,P,F,macro,acne,F1,violation,J],axis=1)
        return values,names,np.stack(violations,axis=1)
