import argparse,copy,gc
import torch
from .common import *
from .scoring import fuse,canvas_coco,score
from scripts.small_lesion_scale_diagnostic_shifted.evaluation import predictions,evaluate,make_coco

def native_path(name,view):
 arm,step=('A',0) if name=='B0' else ('A',1000) if name=='A1000' else ('B',1000)
 if (name=='A1000' and view=='B') or (name=='B1000' and view=='A'):return RD/'native'/f'{name}_{view}'
 if name=='M1000':return UD/'M'/f'step_1000/{view}/live'
 return D2U/arm/f'step_{step:04}/live' if name!='B0' else D2U/view/'step_0000/live'

def cross():
 assert read_json(RD/'reproduction.json')['status']=='PASS';assert read_json(RD/'fusion_checks.json')['status']=='PASS';cfg=read_json(CD/'protocol.json');cached=torch.load(D2U/'paired_tensors_uint8.pt',weights_only=False);targets=read_json(D2R/'paired_manifest.json')['canonical_targets']
 with session('gpu','cross_live_checkpoints') as deadline:
  for name,view in [('A1000','B'),('B1000','A')]:
   out=native_path(name,view);out.mkdir(parents=True,exist_ok=True);path=cfg['weights'][name]['path'];assert sha(path)==cfg['weights'][name]['sha256']
   ck=torch.load(path,map_location='cpu',weights_only=False);model=ck['model'].float().cuda();assert list(model.names.values())==LABELS;model.set_head_attr(max_det=2000)
   items=cached[0::2] if view=='A' else cached[1::2];torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter();records,trace=predictions(model,items,deadline);torch.cuda.synchronize();elapsed=time.perf_counter()-start
   result=evaluate(make_coco(items),records,trace,targets,name,1000);result.update(weights_view='checkpoint model LIVE',weights_sha256=sha(path),predictions_sha256=None,inference_seconds=elapsed,peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,input_count=49,latency_protocol='single pass49 cached tensors, first-call overhead included, descriptive only')
   jsonl(out/'predictions.jsonl',records);result['predictions_sha256']=sha(out/'predictions.jsonl');write_json(out/'cap_trace.json',trace);write_json(out/'metrics.json',result);del model,ck;gc.collect();torch.cuda.empty_cache()
   print('CROSS DONE',name,view,flush=True)
 task(4,'IN_PROGRESS','Two cross-view predictions complete; same-weights canvas scoring next')

def canvas(names):
 manifest=read_json(D2R/'paired_manifest.json');geometry=read_jsonl(D2R/'actual_tensor_geometry.jsonl');coco=canvas_coco(manifest['pairs']);rows=[];native=[]
 with session('cpu','same_canvas_'+','.join(names)):
  for name in names:
   a,b=[read_jsonl(native_path(name,v)/'predictions.jsonl') for v in ['A','B']]
   for view in ['A','B']:
    m=read_json(native_path(name,view)/'metrics.json');native.append(dict(weights=name,view=view,AP50=m['AP50'],AP500=m['AP500'],tiny_TP=m['canonical_cohorts']['tiny']['TP'],nodule_TP=m['canonical_cohorts']['nodule']['TP'],precision=m['points']['0.1']['precision'],FP_per_crop=m['points']['0.1']['FP_per_crop']))
   for policy in ['A-only','A+B']:
    start=time.perf_counter();records,trace=fuse(a,b,manifest['pairs'],geometry,policy);out=RD/'canvas'/f"{name}_{policy.replace('+','plus')}";out.mkdir(parents=True,exist_ok=True);jsonl(out/'predictions.jsonl',records);write_json(out/'merge_trace.json',trace);merge_seconds=time.perf_counter()-start
    result=score(coco,records,manifest['canonical_targets'],name,policy);result.update(predictions_sha256=sha(out/'predictions.jsonl'),merge_seconds=merge_seconds,source_prediction_hashes=dict(A=sha(native_path(name,'A')/'predictions.jsonl'),B=sha(native_path(name,'B')/'predictions.jsonl')),NMS_suppressed=sum(t['NMS_suppressed'] for t in trace),cap_dropped=sum(t['cap_dropped'] for t in trace));write_json(out/'metrics.json',result)
    m=result['points']['0.1'];rows.append(dict(weights=name,policy=policy,TP=m['TP'],FP=m['FP'],FN=m['FN'],GT=m['GT'],precision=m['precision'],recall=m['recall'],FP_per_canvas=m['FP_per_canvas'],AP50=result['AP50'],AP500=result['AP500'],macro_F1=m['macro_F1'],**{g+'_TP':result['cohorts'][g]['TP'] for g in ['tiny','nodule','atrophic_scar','hypertrophic_scar']},input_count=result['input_count'],input_pixels=result['input_pixels'],NMS_suppressed=result['NMS_suppressed'],cap_dropped=result['cap_dropped']))
    print('CANVAS',name,policy,'tiny',result['cohorts']['tiny']['TP'],'nodule',result['cohorts']['nodule']['TP'],flush=True)
  suffix='' if names==['B0','A1000','B1000'] else '_M';write_csv(RD/f'common_canvas_metrics{suffix}.csv',rows,list(rows[0]));write_csv(RD/f'cross_view_metrics{suffix}.csv',native,list(native[0]))
 if names==['B0','A1000','B1000']:task(4,'DONE','cross_view_metrics; fusion_checks; same-weights A-only/A+B on same canvas')

if __name__=='__main__':
 torch.set_num_threads(4);p=argparse.ArgumentParser();p.add_argument('action',choices=['cross','canvas','canvas_M']);a=p.parse_args()
 if a.action=='cross':cross()
 else:canvas(['M1000'] if a.action=='canvas_M' else ['B0','A1000','B1000'])
