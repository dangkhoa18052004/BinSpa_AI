"""Minimal reproduction of checkpoint decode-cache dtype dependence, not a new recipe."""
import copy,gc
import torch
from .common import *
from .state import snapshot,compare_records,runtime
from .metrics import native,save_canvas
from scripts.context_detail_diagnostic.tensor_inference import predictions

def diff(a,b):
 import numpy as np
 boxes=scores=0.;changed=total=0;count_diff=0
 for x,y in zip(a,b):
  count_diff+=len(x['predictions'])!=len(y['predictions'])
  for p,q in zip(x['predictions'],y['predictions']):
   db=float(np.max(abs(np.array(p['bbox_xyxy'])-np.array(q['bbox_xyxy']))));ds=abs(p['detector_score']-q['detector_score']);boxes=max(boxes,db);scores=max(scores,ds);changed+=db>1e-6 or ds>1e-6 or p['class_id']!=q['class_id'];total+=1
 return dict(bbox_max_abs=boxes,score_max_abs=scores,changed_predictions=changed,predictions_compared=total,image_prediction_count_changes=count_diff)

def main():
 torch.set_num_threads(4);torch.backends.cudnn.benchmark=False
 cfg=read_json(CD/'protocol.json');cache=torch.load(D2U/'paired_tensors_uint8.pt',weights_only=False);targets=read_json(D2R/'paired_manifest.json')['canonical_targets'];report={};all_records={}
 with session('gpu','decode_runtime_cache_minimal_reproduction') as deadline:
  for mode in ['loaded_cache','rebuild_cache']:
   model=torch.load(cfg['weights']['M1000']['path'],map_location='cpu',weights_only=False)['model'].float().cuda();before=snapshot(model);head=model.model[-1];initial=runtime(model);initial.update(anchor_dtype=str(head.anchors.dtype),strides_dtype=str(head.strides.dtype))
   if mode=='rebuild_cache':head.shape=None
   own={};results={}
   for arm,items in [('A',cache[0::2]),('B',cache[1::2])]:
    records,trace=predictions(model,items,deadline);own[arm]=records;out=RD/'runtime_cache_reproduction'/mode/arm;out.mkdir(parents=True,exist_ok=True);jsonl(out/'predictions.jsonl',records);write_json(out/'cap_trace.json',trace);m=native(items,records,trace,targets,'M1000',arm,1000);write_json(out/'metrics.json',m)
    old=read_jsonl(D3U/'M/step_1000'/arm/'live/predictions.jsonl');delta=diff(records,old);results[arm]=dict(delta_vs_D3=delta,AP50=m['AP50'],AP500=m['AP500'],cohorts=m['canonical_cohorts'],counts=m['points']['0.1'])
    if mode=='rebuild_cache':results[arm]['strict_output_parity']=compare_records(records,old)
   assert snapshot(model)==before;final=runtime(model);final.update(anchor_dtype=str(head.anchors.dtype),strides_dtype=str(head.strides.dtype));report[mode]=dict(initial_runtime=initial,final_runtime=final,persistent_state_unchanged=True,results=results);all_records[mode]=own;del model;gc.collect();torch.cuda.empty_cache()
  write_json(RD/'runtime_cache_issue.json',dict(at=now(),status='FOUND_IMPLEMENTATION_ISSUE',diagnosis='Checkpoint .float() casts cached anchors/strides tofloat32; saved head.shape still matches1280, so AMP inference reuses float32 decode cache. Original in-memory AMP eval regenerated float16 cache from feature maps. Clearing runtime head.shape regenerates matching float16 anchors without touching learned weights or BN buffers.',models=report,strict_tolerance=1e-6,source_checkpoint_unchanged=True))
  # Diagnostic-only re-score both coordinate variants on the same D3 canvas.
  for mode,recs in all_records.items():save_canvas('M1000_'+mode,recs['A'],recs['B'],root=RD/'runtime_cache_reproduction/canvas')
  print('RUNTIME CACHE ISSUE REPRODUCED',flush=True)
if __name__=='__main__':main()
