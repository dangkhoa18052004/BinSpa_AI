"""Exact prefix statistics for score-ordered class-wise greedy detector matching."""
from collections import defaultdict
import numpy as np
from .common import *
from scripts.skin_multicondition_v1.evaluation.evaluator import iou
from scripts.skin_multicondition_v1.error_analysis import size_bin

class Cache:
    def __init__(self,coco,records):
        self.coco=coco;self.records=records;self.images={i['id']:i for i in coco['images']};self.ids=sorted(self.images)
        self.gts=defaultdict(list);self.ann={}
        for a in coco['annotations']:
            x,y,w,h=a['bbox'];g=dict(id=a['id'],image_id=a['image_id'],cls=a['category_id']-1,box=[x,y,x+w,y+h],size=size_bin([x,y,x+w,y+h],self.images[a['image_id']]))
            self.gts[a['image_id']].append(g);self.ann[a['id']]=g
        self.events=[]
        for r in records:
            iid=r['image_id']
            for k in range(8):
                gt=[g for g in self.gts[iid] if g['cls']==k];pred=sorted([(j,p) for j,p in enumerate(r['predictions']) if p['class_id']==k],key=lambda jp:-jp[1]['detector_score'])
                overlaps=iou([p['bbox_xyxy'] for _,p in pred],[g['box'] for g in gt]);used=set()
                for j,(index,p) in enumerate(pred):
                    candidates=[v for v in range(len(gt)) if v not in used and overlaps[j,v]>=.5]
                    hit=max(candidates,key=lambda v:overlaps[j,v]) if candidates else None
                    if hit is not None:used.add(hit)
                    self.events.append(dict(image_id=iid,cls=k,score=p['detector_score'],TP=int(hit is not None),gt_id=gt[hit]['id'] if hit is not None else None,size=gt[hit]['size'] if hit is not None else None,prediction_index=index))
        self.arrays={}
        for iid in self.ids:
            for k in range(8):
                ev=sorted([e for e in self.events if e['image_id']==iid and e['cls']==k],key=lambda e:-e['score'])
                counts=np.array([[e['TP'],1-e['TP'],*[int(e['TP'] and e['size']==s) for s in SIZES]] for e in ev],dtype=np.int64).reshape(-1,6)
                self.arrays[(iid,k)]=(np.array([-e['score'] for e in ev]),np.vstack([np.zeros((1,6),dtype=np.int64),counts.cumsum(axis=0)]))

    def denominators(self,ids):
        ids=set(ids);gt=np.zeros(8,dtype=np.int64);sizes=np.zeros(4,dtype=np.int64)
        for g in self.ann.values():
            if g['image_id'] in ids:gt[g['cls']]+=1;sizes[SIZES.index(g['size'])]+=1
        return gt,sizes

    def counts(self,thresholds,ids=None):
        out=np.zeros((8,6),dtype=np.int64)
        for iid in self.ids if ids is None else ids:
            th=thresholds[iid] if isinstance(thresholds,dict) else thresholds
            for k in range(8):
                scores,prefix=self.arrays[(iid,k)];j=np.searchsorted(scores,-th[k],side='right');out[k]+=prefix[j]
        return out

    def metrics(self,thresholds,ids=None):
        ids=self.ids if ids is None else list(ids);counts=self.counts(thresholds,ids);gt,size=self.denominators(ids)
        return metric_counts(counts,gt,size,len(ids))

    def matched_ids(self,thresholds):
        return {e['gt_id'] for e in self.events if e['TP'] and e['score']>=(thresholds[e['image_id']] if isinstance(thresholds,dict) else thresholds)[e['cls']]}

    def table(self,grids,ids):
        out=[]
        for k,grid in enumerate(grids):
            rows=[]
            for threshold in grid:
                count=np.zeros(6,dtype=np.int64)
                for iid in ids:
                    scores,prefix=self.arrays[(iid,k)];count+=prefix[np.searchsorted(scores,-threshold,side='right')]
                rows.append(count)
            out.append(np.array(rows))
        return out

def metric_counts(counts,gt,gt_size,nimages):
    tp=counts[:,0];fp=counts[:,1];per=[]
    for k in range(8):
        n=int(gt[k]);t=int(tp[k]);f=int(fp[k]);per.append(dict(label=LABELS[k],TP=t,FP=f,FN=n-t,GT=n,recall=t/n if n else None,precision=t/(t+f) if t+f else (0. if n else None),F1=2*t/(n+t+f) if n else None))
    mean=lambda key,ks:float(np.mean([per[k][key] for k in ks if per[k][key] is not None])) if any(per[k][key] is not None for k in ks) else None
    sz={s:dict(GT=int(gt_size[j]),TP=int(counts[:,2+j].sum()),recall=float(counts[:,2+j].sum()/gt_size[j]) if gt_size[j] else None) for j,s in enumerate(SIZES)}
    return dict(TP=int(tp.sum()),FP=int(fp.sum()),FN=int(gt.sum()-tp.sum()),GT=int(gt.sum()),images=nimages,recall=float(tp.sum()/gt.sum()) if gt.sum() else None,precision=float(tp.sum()/(tp.sum()+fp.sum())) if tp.sum()+fp.sum() else 0.,FP_per_image=float(fp.sum()/nimages),small_recall=sz['lt8px']['recall'],macro_recall=mean('recall',range(8)),macro_acne_recall=mean('recall',range(5)),macro_F1=mean('F1',range(8)),per_class=per,per_size=sz)

def filtered(records,thresholds):
    return [dict(r,predictions=[p for p in r['predictions'] if p['detector_score']>=(thresholds[r['image_id']] if isinstance(thresholds,dict) else thresholds)[p['class_id']]]) for r in records]
