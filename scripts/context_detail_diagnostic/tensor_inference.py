"""D2-identical postprocessing with a single tensor transfer before Python parsing."""
import torch
from .common import LABELS,time
def rows(p):
 p=p.detach().float().cpu()
 return [dict(bbox_xyxy=q[:4].tolist(),detector_score=float(q[4]),class_id=int(q[5]),label=LABELS[int(q[5])]) for q in p]
@torch.no_grad()
def predictions(model,items,deadline):
 model.eval();model.model[-1].end2end=True;model.set_head_attr(max_det=2000);records=[];traces=[]
 for pair,item in enumerate(items):
  assert time.monotonic()<deadline-10,'INCOMPLETE_BUDGET inference'
  with torch.autocast('cuda',dtype=torch.float16):out=model(item['img'][None].cuda().float()/255)
  raw=out[0][0];above=raw[raw[:,4]>=.001];p=above[torch.argsort(above[:,4],descending=True,stable=True)];dropped=p[500:].detach().float().cpu();p=p[:500].clone();p[:,:4].clamp_(0,1280);valid=(p[:,2]>p[:,0])&(p[:,3]>p[:,1]);invalid=int((~valid).sum());p=p[valid]
  records.append(dict(image_id=pair,image_size=[1280,1280],predictions=rows(p)));traces.append(dict(pair_id=pair,raw_head_rows=len(raw),above_floor=len(above),output_count=len(p),invalid_after_clip=invalid,dropped_by_output_cap=len(dropped),dropped_rows=dropped.tolist()))
 model.train();return records,traces
