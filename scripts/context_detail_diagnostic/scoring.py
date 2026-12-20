"""Stable same-weights fusion on source-coordinate A canvases, no GT in merge."""
import copy
import numpy as np
from .common import *
from scripts.skin_multicondition_v4.cache import Cache
from scripts.skin_multicondition_v1.evaluation.evaluator import iou,coco_metrics,validate_predictions
from scripts.small_lesion_scale_diagnostic_shifted.evaluation import occurrence

def remap(box,meta,view_window,canvas_window):
 p=np.array(box,dtype=float);p=(p-np.array([meta['pad_x'],meta['pad_y'],meta['pad_x'],meta['pad_y']]))/np.array([meta['scale_x'],meta['scale_y'],meta['scale_x'],meta['scale_y']]);p+=np.array(view_window[:2]*2)-np.array(canvas_window[:2]*2)
 w,h=canvas_window[2]-canvas_window[0],canvas_window[3]-canvas_window[1];p[[0,2]]=p[[0,2]].clip(0,w);p[[1,3]]=p[[1,3]].clip(0,h)
 return p.tolist()

def postprocess(candidates,cap=500):
 # Explicit stable tie: A beforeB, then original prediction index.
 ordered=sorted(candidates,key=lambda p:(-p['detector_score'],0 if p['origin_view']=='A' else 1,p['origin_index']));kept=[];suppressed=[];zero=[]
 for p in ordered:
  b=p['bbox_xyxy']
  if b[2]<=b[0] or b[3]<=b[1]:zero.append(p);continue
  same=[q for q in kept if q['class_id']==p['class_id']]
  overlaps=iou([b],[q['bbox_xyxy'] for q in same])[0] if same else []
  conflicts=[j for j,v in enumerate(overlaps) if v>.7]
  conflict=same[conflicts[0]] if conflicts else None
  if conflict is not None:suppressed.append(dict(prediction=p,suppressor=dict(view=conflict['origin_view'],index=conflict['origin_index'])));continue
  kept.append(p)
 return kept[:cap],dict(input_count=len(candidates),zero_area=len(zero),NMS_suppressed=len(suppressed),cap_dropped=max(0,len(kept)-cap),output_count=min(len(kept),cap),suppressed=suppressed,cap_dropped_predictions=kept[cap:])

def fuse(recordsA,recordsB,pairs,geometry,policy):
 A={r['image_id']:r for r in recordsA};B={r['image_id']:r for r in recordsB};geom={(g['pair_id'],g['arm']):g for g in geometry};records=[];traces=[]
 for p in pairs:
  pid=p['pair_id'];win=p['A']['window'];candidates=[]
  for view in ['A'] if policy=='A-only' else ['A','B']:
   record=A[pid] if view=='A' else B[pid]
   for index,pred in enumerate(record['predictions']):candidates.append(dict(pred,bbox_xyxy=remap(pred['bbox_xyxy'],geom[(pid,view)],p[view]['window'],win),origin_view=view,origin_index=index))
  kept,trace=postprocess(candidates);records.append(dict(image_id=pid,image_size=[win[2]-win[0],win[3]-win[1]],predictions=kept));traces.append(dict(pair_id=pid,policy=policy,**trace))
 return records,traces

def canvas_coco(pairs):
 coco=dict(images=[],annotations=[],categories=[dict(id=k+1,name=l) for k,l in enumerate(LABELS)],info={})
 for p in pairs:
  pid=p['pair_id'];win=p['A']['window'];coco['images'].append(dict(id=pid,width=win[2]-win[0],height=win[3]-win[1],file_name=f'canvas{pid}'))
  for a in p['A']['annotations']:
   x,y,xx,yy=a['tile_box'];coco['annotations'].append(dict(id=occurrence(pid,a['annotation_id']),source_annotation_id=a['annotation_id'],image_id=pid,category_id=a['class_id']+1,bbox=[x,y,xx-x,yy-y],area=(xx-x)*(yy-y),iscrowd=0))
 return coco

def score(coco,records,targets,name,policy):
 cache=Cache(coco,records);ap=coco_metrics(coco,validate_predictions(coco,records,500),500);points={str(t):cache.metrics([t]*8) for t in [.05,.1,.25]}
 for m in points.values():m['FP_per_canvas']=m.pop('FP_per_image')
 locc=copy.deepcopy(coco);locr=copy.deepcopy(records)
 for a in locc['annotations']:a['category_id']=1
 for r in locr:
  for p in r['predictions']:p['class_id']=0
 loc=Cache(locc,locr);hit=cache.matched_ids([.1]*8);raw=cache.matched_ids([.001]*8);located=loc.matched_ids([.1]*8);rows=[];events={e['gt_id']:e for e in cache.events if e['TP']}
 for t in targets:
  oid=occurrence(t['pair_id'],t['annotation_id']);assert oid in cache.ann;ev=events.get(oid);rows.append(dict(**t,TP=oid in hit,raw_TP=oid in raw,localization_TP=oid in located,score=ev['score'] if ev else None))
 cohorts={}
 for group in ['tiny','nodule','atrophic_scar','hypertrophic_scar','all']:
  rr=[r for r in rows if group=='all' or (r['tiny_A'] if group=='tiny' else r['class_id']==LABELS.index(group))];cohorts[group]=dict(GT=len(rr),TP=sum(r['TP'] for r in rr),recall=sum(r['TP'] for r in rr)/len(rr) if rr else None,parents=len({r['parent_id'] for r in rr}))
 return dict(at=now(),weights=name,policy=policy,AP50=ap['AP50'],AP500=ap['AP50_95'],points=points,cohorts=cohorts,targets=rows,one_detector=True,input_count=49 if policy=='A-only' else 98,input_pixels=(49 if policy=='A-only' else 98)*1280**2)
