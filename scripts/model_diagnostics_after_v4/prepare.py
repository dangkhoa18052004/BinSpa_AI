from collections import Counter,defaultdict
import numpy as np
from PIL import Image,ImageOps,ImageDraw
from .common import *
from scripts.skin_multicondition_v4.cache import Cache
from scripts.skin_multicondition_v1.recall_recovery import capped,read_bgr
from scripts.skin_multicondition_v1.error_analysis import size_bin
from scripts.skin_multicondition_v4.data import dataset

def main():
 import torch,ultralytics,psutil
 for p in [RD,CD,UD]:p.mkdir(parents=True,exist_ok=True)
 assert not (RD/'protocol_lock.json').exists(),'Already prepared; do not overwrite'
 with session('cpu','prepare') as deadline:
  protected=read_json(V4/'protected_files.json')['hashes']
  for root in [V4,ROOT/'configs/skin_multicondition_v4',ROOT/'scripts/skin_multicondition_v4',ROOT/'runs/skin_multicondition_v4']:
   for f in root.rglob('*'):
    if f.is_file() and '__pycache__' not in f.parts and f.suffix!='.pyc':protected[str(f)]=sha(f)
  write_json(RD/'protected_files.json',dict(at=now(),hashes=protected))
  write_json(RD/'preflight.json',dict(at=now(),plan_sha256=sha(PLAN),storage=storage(),GPU=command(['nvidia-smi']),processes=[p.info for p in psutil.process_iter(['pid','name','create_time']) if 'python' in (p.info['name'] or '').lower()],torch=torch.__version__,ultralytics=ultralytics.__version__,imports='V4 data/cache pure helpers; V1 common changes only sys.path; no V4 entrypoints called',subagents=False))
  task(0,'DONE','preflight.json; protected_files.json')
  b=read_json(V4/'baseline.json');selection=read_json(ROOT/'runs/skin_multicondition_v4/R0_s42_full/checkpoint_selection.json')['best_diagnostic']
  assert sha(b['weights'])==b['weights_sha256'];assert sha(selection['checkpoint'])==selection['checkpoint_sha256']
  coco=read_json(DATA/'coco/train.json');val=read_json(DATA/'coco/val.json');assert len(coco['images'])==190 and len(coco['annotations'])==20814 and len(val['annotations'])==4491
  models={'B0':dict(weights=b['weights'],weights_sha256=b['weights_sha256'],thresholds=b['thresholds'],val_predictions=b['predictions'],val_metrics=b['metrics'],AP500=b['AP500']),'R0':dict(weights=selection['checkpoint'],weights_sha256=selection['checkpoint_sha256'],thresholds=selection['thresholds'],val_predictions=selection['predictions'],val_metrics=selection['fit_metrics'],AP500=selection['AP500'],epoch=selection['epoch'],view='EMA')}
  for m in models.values():m['val_prediction_sha256']=sha(m['val_predictions'])
  cfg=dict(at=now(),models=models,profile=read_json(ROOT/'configs/skin_multicondition_v4/protocol.json')['validation_profile'],output_cap=500,floor=.001,train_sha256=sha(DATA/'coco/train.json'),val_sha256=sha(DATA/'coco/val.json'),no_threshold_search=True,test_used=False,budget=dict(GPU_seconds=10800,CPU_seconds=7200,new_GiB=5),panel='6 nodule +6 hypertrophic +6 richest <8px +6 RNG2026, fill ascending unused IDs; alternating full/first valid tile; actual V4 sample and seed',M2=dict(updates=500,LR=.001,weight_decay=0,microbatch=2,effective_batch=2,AMP_scale=1024,epoch_updates=50),M16=dict(updates=1000,initialize='B0 fresh'),thresholds=[.05,.1,.25],stop='P and R>=.9 at same one of3 thresholds AND AP50>=.9 at2 consecutive checks',checkpoint='max AP50 then mean precision/recall at.1; diagnostic only')
  write_json(CD/'protocol.json',cfg);write_json(RD/'input_manifest.json',cfg);write_json(RD/'protocol_lock.json',dict(at=now(),sha256=sha(CD/'protocol.json'),before_new_train_evaluation=True));task(1,'DONE','input_manifest.json; protocol_lock.json')
  reproduction={}
  for name,m in models.items():
   recs=capped(read_jsonl(m['val_predictions']),500);metrics=Cache(val,recs).metrics(m['thresholds']);assert metrics==m['val_metrics'];reproduction[name]=dict(status='PASS',metrics=metrics,predictions_sha256=m['val_prediction_sha256'],AP500=m['AP500'],AP_source='frozen V4 raw evaluation')
  write_json(RD/'val_reproduction.json',reproduction);task(2,'DONE','Cached40-image counts and all derived metrics exactly reproduced')
  anns=defaultdict(list)
  for a in coco['annotations']:anns[a['image_id']].append(a)
  technical=[];flags=[];auditrows=[];small={};class_counts=Counter();orientation=Counter();yolo_errors=[]
  for im in coco['images']:
   assert time.monotonic()<deadline
   with Image.open(DATA/im['file_name']) as pic:
    orientation[str(pic.getexif().get(274,1))]+=1;decoded=ImageOps.exif_transpose(pic);dims=decoded.size
   if dims!=(im['width'],im['height']):technical.append(dict(image_id=im['id'],kind='dimension_EXIF_mismatch',decoded=dims,COCO=[im['width'],im['height']]))
   aa=anns[im['id']];boxes=[];ids=[];classes=[]
   for a in aa:
    x,y,w,h=a['bbox'];k=a['category_id']-1;class_counts[k]+=1;ids.append(a['id']);classes.append(k);boxes.append([x,y,x+w,y+h])
    if not(0<=k<8 and w>0 and h>0 and x>=-.01 and y>=-.01 and x+w<=im['width']+.01 and y+h<=im['height']+.01):technical.append(dict(image_id=im['id'],annotation_id=a['id'],kind='invalid_class_or_box',bbox=a['bbox']))
   from scripts.skin_multicondition_v1.evaluation.evaluator import iou
   overlaps=iou(boxes,boxes)
   for i,j in zip(*np.where(np.triu(overlaps>=.95,1))):flags.append(dict(image_id=im['id'],ann_a=ids[i],ann_b=ids[j],IoU=float(overlaps[i,j]),different_class=classes[i]!=classes[j],exact=bool(np.allclose(boxes[i],boxes[j],atol=1e-7,rtol=0))))
   small[im['id']]=sum(size_bin(box,im)=='lt8px' for box in boxes)
   label=DATA/str(im['file_name']).replace('/images/','/labels/').replace('.jpg','.txt')
   if label.exists():
    ys=np.loadtxt(label,ndmin=2);expected=np.array([[a['category_id']-1,(a['bbox'][0]+a['bbox'][2]/2)/im['width'],(a['bbox'][1]+a['bbox'][3]/2)/im['height'],a['bbox'][2]/im['width'],a['bbox'][3]/im['height']] for a in aa])
    if ys.shape!=expected.shape or not np.allclose(ys,expected,atol=1e-5):yolo_errors.append(im['id'])
   else:yolo_errors.append(im['id'])
   auditrows.append(dict(image_id=im['id'],GT=len(aa),small=small[im['id']]))
  pools=read_jsonl(V4/'virtual_pool.jsonl');schedule=[r for r in read_jsonl(V4/'sample_manifest.jsonl') if r['seed']==42];gtids={a['id'] for a in coco['annotations']};crop_issues=[]
  from scripts.skin_multicondition_v1.finetune_data import clipped_targets
  from scripts.skin_multicondition_v1.error_analysis import gt_by_image
  gts=gt_by_image(coco)
  for r in pools:
   expected,bad=clipped_targets(gts[r['parent_image_id']],r['window'])
   if bad or {a['annotation_id'] for a in expected}!={a['annotation_id'] for a in r['annotations']}:crop_issues.append(r['id'])
  ds=dataset(True);replay=[];dropped=[];exposure=Counter();parents=Counter()
  for s in schedule[:380]:
   item=ds.sample(s['pool_index'],s['augmentation_seed']);r=pools[s['pool_index']];before={a['annotation_id'] for a in r['annotations']};after=set(item['ann_id'].tolist());assert after<=before
   exposure.update(item['cls'].flatten().int().tolist());parents[item['parent_id']]+=1
   missing=before-after
   for aid in missing:dropped.append(dict(annotation_id=aid,parent_id=item['parent_id'],sample_id=r['id'],seed=s['augmentation_seed'],reason='native RandomPerspective clipping/area/aspect candidate policy; tile should lose none',kind=r['kind']))
   assert r['kind']!='tile' or not missing
   replay.append(dict(sample_id=r['id'],before=len(before),after=len(after),shape=list(item['img'].shape),kind=r['kind'],empty=len(after)==0))
  jsonl(RD/'augmentation_removed_targets.jsonl',dropped);jsonl(RD/'epoch1_replay.jsonl',replay)
  ids=sorted(anns);groups=[[i for i in ids if any(a['category_id']==5 for a in anns[i])][:6],[i for i in ids if any(a['category_id']==8 for a in anns[i])][:6],sorted(ids,key=lambda i:(-small[i],i))[:6],np.random.default_rng(2026).permutation(ids).tolist()[:6]];panel=[]
  for group in groups:
   for iid in group:
    if iid not in panel:panel.append(iid)
  panel=(panel+[i for i in ids if i not in panel])[:24];cases=[];out=RD/'visual_panel';out.mkdir(exist_ok=True)
  for j,iid in enumerate(panel):
   choices=[(k,r) for k,r in enumerate(pools) if r['parent_image_id']==iid and r['kind']==('tile' if j%2 else 'full')];k,r=choices[0] if choices else next((k,r) for k,r in enumerate(pools) if r['parent_image_id']==iid)
   s=next((s for s in schedule if s['pool_index']==k),dict(pool_index=k,augmentation_seed=2026+j));item=ds.sample(k,s['augmentation_seed']);pixels=item['img'].permute(1,2,0).numpy();pic=Image.fromarray(pixels);draw=ImageDraw.Draw(pic)
   for b,c in zip(item['bboxes'].tolist(),item['cls'].flatten().tolist()):
    x,y,w,h=b;draw.rectangle([(x-w/2)*1280,(y-h/2)*1280,(x+w/2)*1280,(y+h/2)*1280],outline='cyan',width=1)
   pic.resize((640,640)).save(out/f'{j:02}_tensor_GT.jpg');src=Image.open(r['source']).convert('RGB');src.thumbnail((640,640));src.save(out/f'{j:02}_source.jpg')
   cases.append(dict(index=j,parent_id=iid,pool_index=k,kind=r['kind'],window=r['window'],augmentation_seed=s['augmentation_seed'],annotation_ids=item['ann_id'].tolist(),image_tensor_sha256=__import__('hashlib').sha256(item['img'].numpy().tobytes()).hexdigest()))
  for page in range(4):
   sheet=Image.new('RGB',(1200,800),'#222222');d=ImageDraw.Draw(sheet)
   for p in range(6):
    j=page*6+p;pic=Image.open(out/f'{j:02}_tensor_GT.jpg');pic.thumbnail((400,370));x=(p%3)*400;y=(p//3)*400;sheet.paste(pic,(x,y));d.text((x,y+375),f"{j:02} parent={cases[j]['parent_id']} {cases[j]['kind']}",fill='white')
   sheet.save(out/f'contact_{page}.jpg')
  write_json(RD/'visual_panel_manifest.json',dict(rule=cfg['panel'],cases=cases,selected_before_new_predictions=True))
  audit=dict(at=now(),images=190,GT=20814,max_GT_per_image=max(r['GT'] for r in auditrows),cap500_GT_count_ceiling=sum(min(500,r['GT']) for r in auditrows)/20814,technical_errors=technical,YOLO_roundtrip_mismatches=yolo_errors,EXIF=orientation,near_duplicate_or_conflicting_boxes=flags,crop_lineage_issues=crop_issues,per_image=auditrows,class_counts=dict(class_counts),replay_scope='all380 samples of actual seed42 epoch1; all1118 pool crop lineage; all30-epoch schedule metadata',replay_dropped=len(dropped),replay_class_exposure=dict(exposure),replay_empty=sum(r['empty'] for r in replay),full=sum(r['kind']=='full' for r in replay),tile=sum(r['kind']=='tile' for r in replay),no_new_diagnosis_labels=True)
  write_json(RD/'data_audit.json',audit);task(3,'IN_PROGRESS','data_audit.json;24 actual tensor panels generated; direct visual review pending')
  print('PREPARED',dict(technical=len(technical),YOLO=len(yolo_errors),crop=len(crop_issues),removed=len(dropped),near_duplicates=len(flags)),flush=True)
if __name__=='__main__':main()
