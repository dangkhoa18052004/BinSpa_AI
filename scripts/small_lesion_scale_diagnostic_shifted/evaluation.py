"""All-view matching first, then canonical source-target scoring exactly once."""
import copy
import numpy as np
import torch
from .common import *
from scripts.skin_multicondition_v4.cache import Cache
from scripts.skin_multicondition_v1.evaluation.evaluator import coco_metrics,validate_predictions,iou

def occurrence(pair,aid):return (pair+1)*10000000+int(aid)

def make_coco(items):
 coco=dict(images=[],annotations=[],categories=[dict(id=i+1,name=l) for i,l in enumerate(LABELS)],info={})
 for pair,item in enumerate(items):
  coco['images'].append(dict(id=pair,width=1280,height=1280,file_name=f'pair{pair}.jpg'))
  for b,k,aid in zip(item['bboxes'].tolist(),item['cls'].flatten().tolist(),item['ann_id'].tolist()):
   x,y,w,h=b;box=[(x-w/2)*1280,(y-h/2)*1280,w*1280,h*1280];coco['annotations'].append(dict(id=occurrence(pair,aid),source_annotation_id=int(aid),image_id=pair,category_id=int(k)+1,bbox=box,area=box[2]*box[3],iscrowd=0))
 assert len({a['id'] for a in coco['annotations']})==len(coco['annotations'])
 return coco

@torch.no_grad()
def predictions(model,items,deadline):
 model.eval();model.model[-1].end2end=True;model.set_head_attr(max_det=2000);records=[];traces=[]
 for pair,item in enumerate(items):
  assert time.monotonic()<deadline-10,'INCOMPLETE_BUDGET inference'
  with torch.autocast('cuda',dtype=torch.float16):out=model(item['img'][None].cuda().float()/255)
  raw=out[0][0];above=raw[raw[:,4]>=.001];p=above[torch.argsort(above[:,4],descending=True,stable=True)];dropped=p[500:].detach().float().cpu();p=p[:500].clone();p[:,:4].clamp_(0,1280);valid=(p[:,2]>p[:,0])&(p[:,3]>p[:,1]);invalid=int((~valid).sum());p=p[valid]
  records.append(dict(image_id=pair,image_size=[1280,1280],predictions=[dict(bbox_xyxy=q[:4].float().tolist(),detector_score=float(q[4]),class_id=int(q[5]),label=LABELS[int(q[5])]) for q in p]))
  traces.append(dict(pair_id=pair,raw_head_rows=len(raw),above_floor=len(above),output_count=len(p),invalid_after_clip=invalid,dropped_by_output_cap=len(dropped),dropped_rows=dropped.tolist()))
 model.train();return records,traces

def evaluate(coco,records,trace,targets,arm,step):
 cache=Cache(coco,records);ap=coco_metrics(coco,validate_predictions(coco,records,500),500);points={str(t):cache.metrics([t]*8) for t in [.05,.1,.25]}
 for m in points.values():m['FP_per_crop']=m.pop('FP_per_image')
 locc=copy.deepcopy(coco);locr=copy.deepcopy(records)
 for a in locc['annotations']:a['category_id']=1
 for r in locr:
  for p in r['predictions']:p['class_id']=0
 loc=Cache(locc,locr);correct=cache.matched_ids([.1]*8);raw=cache.matched_ids([.001]*8);located=loc.matched_ids([.1]*8);locraw=loc.matched_ids([.001]*8)
 hits={e['gt_id']:e for e in cache.events if e['TP']};rows=[];rec_by={r['image_id']:r for r in records};trace_by={r['pair_id']:r for r in trace}
 for t in targets:
  aid=occurrence(t['pair_id'],t['annotation_id']);assert aid in cache.ann;gt=cache.ann[aid];event=hits.get(aid);record=rec_by[t['pair_id']];pred=record['predictions'];box=gt['box'];over=iou([box],[p['bbox_xyxy'] for p in pred])[0] if pred else np.array([])
  if aid in correct:kind='TP'
  elif aid in raw:kind='score_below_operating_threshold'
  elif aid in located:kind='wrong_class'
  elif len(over) and over.max()>=.5:kind='matching_competition'
  elif len(over) and over.max()>=.1:kind='localization'
  else:kind='no_proposal_at_floor_cap'
  drops=trace_by[t['pair_id']]['dropped_rows'];cap_match=False
  if drops:
   pp=[p[:4] for p in drops if int(p[5])==t['class_id']]
   cap_match=bool(len(pp) and iou([box],pp).max()>=.5)
  pi=event['prediction_index'] if event else None;matched_iou=float(iou([box],[pred[pi]['bbox_xyxy']])[0,0]) if pi is not None else None
  rows.append(dict(**t,arm=arm,step=step,occurrence_id=aid,TP=aid in correct,raw_correct_TP=aid in raw,localization_TP=aid in located,raw_localization_TP=aid in locraw,matched_score=event['score'] if event else None,matched_IoU=matched_iou,error=kind,potential_same_class_match_lost_to_output_cap=cap_match))
 cohorts={}
 for group in ['tiny','nodule','atrophic_scar','hypertrophic_scar','all']:
  rr=[r for r in rows if group=='all' or (r['tiny_A'] if group=='tiny' else r['class_id']==LABELS.index(group))]
  cohorts[group]=dict(GT=len(rr),TP=sum(r['TP'] for r in rr),recall=sum(r['TP'] for r in rr)/len(rr) if rr else None,parents=len({r['parent_id'] for r in rr}))
 return dict(arm=arm,step=step,AP50=ap['AP50'],AP500=ap['AP50_95'],points=points,canonical_cohorts=cohorts,targets=rows,cap_summary=dict(crops_output_truncated=sum(t['dropped_by_output_cap']>0 for t in trace),invalid_after_clip=sum(t['invalid_after_clip'] for t in trace)))
