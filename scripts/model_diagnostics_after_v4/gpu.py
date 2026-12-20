"""Train-set inference and bounded fixed-tensor native-loss memorization probes."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,copy,gc,hashlib,random
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils.torch_utils import ModelEMA
from .common import *
from scripts.skin_multicondition_v4.cache import Cache
from scripts.skin_multicondition_v4.engine import pure_model,rng_state,restore_rng
from scripts.skin_multicondition_v4.data import Dataset,settings
from scripts.skin_multicondition_v1.recall_recovery import capped
from scripts.skin_multicondition_v1.evaluation.evaluator import coco_metrics,validate_predictions,iou
from scripts.skin_multicondition_v2.inference import Predictor

def metrics(coco,records,thresholds):
 cache=Cache(coco,records);m=cache.metrics(thresholds);raw=cache.metrics([.001]*8);ap=coco_metrics(coco,validate_predictions(coco,records,500),500)
 locc=copy.deepcopy(coco)
 for a in locc['annotations']:a['category_id']=1
 locr=copy.deepcopy(records)
 for r in locr:
  for p in r['predictions']:p['class_id']=0
 loc=Cache(locc,locr).metrics([.001]*8);anyhit=0
 for r in records:
  gt=[g['box'] for g in cache.gts[r['image_id']]];pred=[p['bbox_xyxy'] for p in r['predictions']];over=iou(gt,pred)
  anyhit+=int((over.max(1)>=.5).sum()) if len(pred) else 0
 return dict(operating=m,raw_correct_class=raw,raw_localization_one_to_one_recall=loc['recall'],raw_any_box_IoU05_coverage=anyhit/len(coco['annotations']),AP50=ap['AP50'],AP500=ap['AP50_95'])

def infer(name):
 cfg=read_json(CD/'protocol.json');m=cfg['models'][name];assert sha(m['weights'])==m['weights_sha256'];coco=read_json(DATA/'coco/train.json');out=RD/'train_eval'/name;out.mkdir(parents=True,exist_ok=True);task(4 if name=='B0' else 5,'IN_PROGRESS',str(out))
 with session('gpu','train_inference_'+name) as deadline:
  predictor=Predictor(m['weights'],cfg['profile']);records=[];trace=[]
  for j,im in enumerate(coco['images']):
   assert time.monotonic()<deadline-15,'INCOMPLETE_BUDGET'
   r,t=predictor.predict(im);records.append(r);trace.append(dict(image_id=im['id'],**t))
   if j%20==0:write_json(out/'progress.json',dict(at=now(),completed=j+1,total=190));print(name,j+1,flush=True)
  jsonl(out/'predictions.jsonl',records);write_json(out/'profile_trace.json',trace)
  result=metrics(coco,records,m['thresholds']);result.update(weights_sha256=sha(m['weights']),thresholds=m['thresholds'],profile=cfg['profile'],predictions_sha256=sha(out/'predictions.jsonl'),split='train',independent_quality=False)
  write_json(out/'metrics.json',result)
 task(4 if name=='B0' else 5,'DONE',str(out))

def fixed_data():
 assert read_json(RD/'data_audit.json')['technical_errors']==[]
 rows=read_jsonl(V4/'virtual_pool.jsonl');audit=read_json(RD/'data_audit.json');conflict={x['ann_a'] for x in audit['near_duplicate_or_conflicting_boxes']}|{x['ann_b'] for x in audit['near_duplicate_or_conflicting_boxes']}
 candidates=[(i,r) for i,r in enumerate(rows) if r['kind']=='tile' and not any(a['annotation_id'] in conflict for a in r['annotations'])]
 if not candidates:candidates=[(i,r) for i,r in enumerate(rows) if r['kind']=='full' and max(r['window'][2:])<=1920]
 candidates.sort(key=lambda ir:(ir[1]['parent_image_id'],ir[1]['id']))
 selected=[];parents=set()
 for cls in [4,7]:
  choice=next((ir for ir in candidates if ir[1]['parent_image_id'] not in parents and any(a['class_id']==cls for a in ir[1]['annotations'])),None)
  if choice:selected.append(choice);parents.add(choice[1]['parent_image_id'])
 for ir in candidates:
  if len(selected)>=2:break
  if ir[1]['parent_image_id'] not in parents:selected.append(ir);parents.add(ir[1]['parent_image_id'])
 assert len(selected)==2
 remaining=list(selected);seen={a['class_id'] for _,r in remaining for a in r['annotations']}
 while len(remaining)<16:
  available=[ir for ir in candidates if ir[1]['parent_image_id'] not in parents];assert available
  choice=max(available,key=lambda ir:(len({a['class_id'] for a in ir[1]['annotations']}-seen),sum(a['class_id'] in [4,7] for a in ir[1]['annotations'])>0,-ir[1]['parent_image_id']))
  remaining.append(choice);parents.add(choice[1]['parent_image_id']);seen.update(a['class_id'] for a in choice[1]['annotations'])
 args=settings()
 for key in ['hsv_h','hsv_s','hsv_v','fliplr','flipud','mosaic','mixup','copy_paste','scale','translate','degrees','shear','perspective']:setattr(args,key,0.)
 ds=Dataset(rows,img_path='virtual',imgsz=1280,cache=False,augment=False,hyp=args,rect=False,batch_size=2,stride=32,data={'names':dict(enumerate(LABELS)),'nc':8,'channels':3},task='detect')
 items=[];manifest=[]
 for n,(i,r) in enumerate(remaining):
  item=ds.sample(i,2026);assert len(item['ann_id'])==len(r['annotations'])
  items.append({k:item[k] for k in ['img','cls','bboxes','ann_id']})
  hashes={k:hashlib.sha256(item[k].numpy().tobytes()).hexdigest() for k in ['img','cls','bboxes','ann_id']}
  manifest.append(dict(index=n,pool_index=i,parent_id=r['parent_image_id'],window=r['window'],sample_id=r['id'],annotation_ids=item['ann_id'].tolist(),hashes=hashes,GT=len(item['cls'])))
 torch.save(items,UD/'fixed_tensors.pt');write_json(RD/'memorization_manifest.json',dict(selection='First non-conflicting nodule tile and hypertrophic tile from different parents, then greedily cover missing classes; ascending parent ties; no predictions used',cases=manifest,excluded_near_duplicate_annotation_ids=sorted(conflict),M2_indices=[0,1],M16_indices=list(range(16)),unique_cached_crops=16,tensor_cache_sha256=sha(UD/'fixed_tensors.pt')))
 write_json(CD/'memorization_protocol.json',dict(base_protocol_sha256=sha(CD/'protocol.json'),augmentation=False,loss='native E2ELoss',LR=.001,weight_decay=0,AMP_init_scale=1024,microbatch=2,effective_batch=2,thresholds=[.05,.1,.25],check_steps='0 and every50 actual updates',native_epoch_updates=50,M2_max=500,M16_max=1000,stop='joint precision/recall>=.9 at same threshold and AP50>=.9 for2 consecutive checks',best_rule='max AP50, then recall at.1; live weights, EMA reported separately',cache_sha256=sha(UD/'fixed_tensors.pt')))
 task(7,'DONE','memorization_manifest.json; fixed_tensors.pt; memorization_protocol.json')

def tensor_coco(items):
 coco=dict(images=[],annotations=[],categories=[dict(id=i+1,name=l) for i,l in enumerate(LABELS)],info={})
 for j,item in enumerate(items):
  coco['images'].append(dict(id=j,width=1280,height=1280,file_name=f'fixed_{j}.jpg'))
  for box,cls,aid in zip(item['bboxes'].tolist(),item['cls'].flatten().tolist(),item['ann_id'].tolist()):
   x,y,w,h=box;bb=[(x-w/2)*1280,(y-h/2)*1280,w*1280,h*1280];coco['annotations'].append(dict(id=int(aid),image_id=j,category_id=int(cls)+1,bbox=bb,area=bb[2]*bb[3],iscrowd=0))
 return coco

def batch(items,indices):
 chosen=[items[i] for i in indices]
 return dict(img=torch.stack([i['img'] for i in chosen]).cuda().float()/255,cls=torch.cat([i['cls'] for i in chosen]).cuda(),bboxes=torch.cat([i['bboxes'] for i in chosen]).cuda(),batch_idx=torch.cat([torch.full((len(it['cls']),),j) for j,it in enumerate(chosen)]).cuda())

@torch.no_grad()
def predict_tensor(model,items,head='one2one'):
 model.eval();model.model[-1].end2end=True;model.set_head_attr(max_det=2000);records=[]
 for j,item in enumerate(items):
  with torch.autocast('cuda',dtype=torch.float16):out=model(item['img'][None].cuda().float()/255)
  p=out[0][0];p=p[p[:,4]>=.001];p=p[torch.argsort(p[:,4],descending=True,stable=True)][:500]
  # Native decoded boxes may cross tensor bounds. Match the standard predictor's
  # clip-to-image postprocessing before the shared evaluator; never change GT.
  p=p.clone();p[:,:4].clamp_(0,1280)
  p=p[(p[:,2]>p[:,0])&(p[:,3]>p[:,1])]
  records.append(dict(image_id=j,image_size=[1280,1280],predictions=[dict(bbox_xyxy=q[:4].float().tolist(),detector_score=float(q[4]),class_id=int(q[5]),label=LABELS[int(q[5])]) for q in p]))
 model.train();return records

def probe(name,resume=False):
 count=2 if name=='M2' else 16;maxsteps=500 if name=='M2' else 1000;items=torch.load(UD/'fixed_tensors.pt',weights_only=False)[:count];coco=tensor_coco(items);run=UD/name;run.mkdir(exist_ok=True);task(8 if name=='M2' else 9,'IN_PROGRESS',str(run));cfg=read_json(CD/'protocol.json')
 with session('gpu',name) as deadline:
  random.seed(2026);np.random.seed(2026);torch.manual_seed(2026);model=YOLO(cfg['models']['B0']['weights']).model.float().cuda();args=settings();args.epochs=maxsteps//50;model.args=args
  for p in model.parameters():p.requires_grad_(True)
  criterion=model.init_criterion();model.criterion=criterion;optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=0);scaler=torch.amp.GradScaler('cuda',init_scale=1024,growth_interval=1000000);ema=ModelEMA(model);step=0;skip=0;checks=[];best=-1.;streak=0
  initial={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};assignment={};handles=[]
  for hn in ['one2many','one2one']:
   def capture(module,inp,out,hn=hn):assignment[hn]=dict(positive_anchors=int(out[3].sum()),per_class=(out[2]>0).sum((0,1)).detach().cpu().tolist())
   handles.append(getattr(criterion,hn).assigner.register_forward_hook(capture))
  def checkpoint(path):
   temp=path.with_suffix('.tmp')
   torch.save(dict(model=pure_model(model),ema=pure_model(ema.ema),ema_updates=ema.updates,optimizer=optimizer.state_dict(),scaler=scaler.state_dict(),criterion={k:getattr(criterion,k) for k in ['updates','o2m','o2o']},rng=rng_state(),step=step,skip=skip,checks=checks,best=best,streak=streak,protocol_sha256=sha(CD/'memorization_protocol.json')),temp)
   temp.replace(path)
  # Native call parity on the identical live model and predictions before any update.
  buffers={k:v.detach().clone() for k,v in model.named_buffers()}
  b=batch(items,[0,1]);model.train();pred=model(b['img']);a=criterion(pred,b);z=model.loss(b,pred);assert torch.equal(a[0],z[0]);write_json(run/'native_call_parity.json',dict(status='PASS',same_tensor_target_and_predictions=True,loss_max_abs=float((a[0]-z[0]).detach().abs().max()),live_view=True,BN_buffers_restored_after_check=True));del pred,a,z,b
  with torch.no_grad():
   for k,v in model.named_buffers():v.copy_(buffers[k])
  del buffers
  if resume:
   ck=torch.load(run/'last.pt',weights_only=False,map_location='cpu');assert ck['protocol_sha256']==sha(CD/'memorization_protocol.json');model.load_state_dict(ck['model'].state_dict());ema.ema.load_state_dict(ck['ema'].state_dict());ema.updates=ck['ema_updates'];optimizer.load_state_dict(ck['optimizer']);scaler.load_state_dict(ck['scaler']);step=ck['step'];skip=ck['skip'];checks=ck['checks'];best=ck['best'];streak=ck['streak']
   for k,v in ck['criterion'].items():setattr(criterion,k,v)
   restore_rng(ck['rng'])
  status='NOT_FIT_WITHIN_BUDGET';lastloss=None;lastgrad=None
  while step<=maxsteps:
   assert time.monotonic()<deadline-30,'INCOMPLETE_BUDGET'
   if step%50==0 and (not checks or checks[-1]['step']!=step):
    records=predict_tensor(model,items);ap=coco_metrics(coco,validate_predictions(coco,records,500),500);cache=Cache(coco,records);points={str(t):cache.metrics([t]*8) for t in [.05,.1,.25]};passes=ap['AP50']>=.9 and any(m['recall']>=.9 and m['precision']>=.9 for m in points.values());streak=streak+1 if passes else 0
    delta=max(float((initial[k].float()-v.detach().cpu().float()).abs().max()) for k,v in model.state_dict().items())
    row=dict(step=step,AP50=ap['AP50'],AP500=ap['AP50_95'],points=points,passes=passes,streak=streak,last_loss=lastloss,last_gradient_norm=lastgrad,weight_max_abs_delta=delta,assignments=copy.deepcopy(assignment),skipped_steps=skip,native_updates=criterion.updates,native_o2m=criterion.o2m)
    checks.append(row);jsonl(run/f'predictions_step_{step:04}.jsonl',records);write_json(run/'checks.json',checks)
    if ap['AP50']>best:best=ap['AP50'];checkpoint(run/'best_diagnostic.pt')
    checkpoint(run/'last.pt');write_json(run/'progress.json',dict(at=now(),step=step,max_steps=maxsteps,skips=skip,status='RUNNING',AP50=ap['AP50']))
    print(name,'step',step,'AP50',round(ap['AP50'],4),'recall@.1',round(points['0.1']['recall'],4),flush=True)
    if streak>=2:status='FIT';break
    if step==maxsteps:break
   if step>=maxsteps:break
   ix=[(step*2)%count,(step*2+1)%count];b=batch(items,ix);optimizer.zero_grad(set_to_none=True);model.train()
   with torch.autocast('cuda',dtype=torch.float16):loss,lossitems=model(b);loss=loss.sum()
   if not torch.isfinite(loss):status='NUMERICAL_FAILURE';break
   scaler.scale(loss).backward();scaler.unscale_(optimizer);grad=torch.nn.utils.clip_grad_norm_(model.parameters(),10.);old=scaler.get_scale();scaler.step(optimizer);scaler.update()
   if scaler.get_scale()<old:
    skip+=1
    if skip>=5:status='NUMERICAL_FAILURE';break
    continue
   step+=1;ema.update(model);lastloss=float(loss.detach())/2;lastgrad=float(grad)
   if step%50==0:criterion.update()
   with (run/'loss_trace.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(dict(step=step,loss=lastloss,grad_norm=lastgrad,scale=scaler.get_scale(),assignments=assignment))+'\n')
  ema_records=predict_tensor(ema.ema,items);ema_metrics=metrics(coco,ema_records,[.1]*8)
  for h in handles:h.remove()
  result=dict(at=now(),status=status,actual_optimizer_updates=step,skipped_steps=skip,crops=count,checks=checks,EMA_separate=ema_metrics,initial_weights_sha256=cfg['models']['B0']['weights_sha256'],checkpoint_sha256=sha(run/'last.pt'),diagnostic_only=True)
  write_json(run/'result.json',result)
  (RD/f'{name}_report.md').write_text(f'# {name}\n\nStatus: {status}; actual optimizer updates: {step}; skipped AMP steps: {skip}.\n\nFull metrics by class/size at all3 fixed thresholds: runs/model_diagnostics_after_v4/{name}/checks.json. Live and EMA views reported separately. No validation/test inference.\n',encoding='utf8')
 task(8 if name=='M2' else 9,'DONE',f'{name}_report.md; {run}/result.json')

if __name__=='__main__':
 torch.set_num_threads(4);torch.backends.cudnn.benchmark=False
 p=argparse.ArgumentParser();p.add_argument('action',choices=['B0','R0','fixed','M2','M16']);p.add_argument('--resume',action='store_true');a=p.parse_args()
 if a.action in ['B0','R0']:infer(a.action)
 elif a.action=='fixed':fixed_data()
 else:probe(a.action,a.resume)
