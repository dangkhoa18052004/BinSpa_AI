from collections import defaultdict,Counter
import math,hashlib
import numpy as np
from .common import *
from scripts.skin_multicondition_v1.error_analysis import gt_by_image
from scripts.skin_multicondition_v1.finetune_data import clipped_targets

def main():
 import torch,ultralytics
 for p in [RD,CD,UD]:p.mkdir(parents=True,exist_ok=True)
 assert not (RD/'paired_manifest.json').exists(),'Preserve existing D2 selection'
 with session('cpu','prepare_select') as deadline:
  h=read_json(ROOT/'reports/model_diagnostics_after_v4/protected_files.json')['hashes']
  for base in ['reports','configs','scripts','runs']:
   for f in (ROOT/base/'model_diagnostics_after_v4').rglob('*'):
    if f.is_file() and '__pycache__' not in f.parts and f.suffix!='.pyc':h[str(f)]=sha(f)
  write_json(RD/'protected_files.json',dict(at=now(),hashes=h));write_json(RD/'preflight.json',dict(at=now(),plan_sha256=sha(PLAN),GPU=command(['nvidia-smi']),storage=storage(1.5),torch=torch.__version__,ultralytics=ultralytics.__version__,prior_D1=dict(M2=read_json(ROOT/'runs/model_diagnostics_after_v4/M2/result.json')['actual_optimizer_updates'],M16=read_json(ROOT/'runs/model_diagnostics_after_v4/M16/result.json')['actual_optimizer_updates']),subagents=False))
  task(0,'DONE','preflight.json; protected_files.json; D1 results verified')
  assert sha(WEIGHTS)=='fcf6a55130ff32db9ec92594f87f5eba4e6ced9725d7619e9b749add7c00709d'
  train=read_json(DATA/'coco/train.json');assert len(train['images'])==190 and len(train['annotations'])==20814
  pool=read_jsonl(ROOT/'reports/skin_multicondition_v4/virtual_pool.jsonl');tiles=[r for r in pool if r['kind']=='tile'];assert len(tiles)==928
  imap={im['id']:im for im in train['images']};gts=gt_by_image(train);ann={a['id']:a for a in train['annotations']};parents=defaultdict(list)
  for r in tiles:parents[r['parent_image_id']].append(r)
  protocol=dict(at=now(),weights=str(WEIGHTS),weights_sha256=sha(WEIGHTS),train_sha256=sha(DATA/'coco/train.json'),pool_sha256=sha(ROOT/'reports/skin_multicondition_v4/virtual_pool.jsonl'),classes=LABELS,seed=2026,windowA='existing valid V4 tiles; actual dimensions preserved',windowB=768,input=1280,border_policy='same V4 whole-window rejection if any intersecting annotation retained_fraction<.5; keep all other intersecting annotations, no tiny filter',selection='GT-centered integer B clamped to source bounds; nearest containing A by center distance then sample_id; greedy sum normalized deficits for unique tiny/nodule/scar counts and parent quotas, tie parent/A/window; max32 and max3 per parent',cohorts=dict(tiny=100,nodule=20,atrophic_scar=20,hypertrophic_scar=20),parent_quotas=dict(all=12,tiny=10,nodule=6,atrophic_scar=6,hypertrophic_scar=6),canonical='all intact common annotation IDs assigned to first selected pair; tiny=A tensor sqrtarea<8 forever',size_formula=dict(source='sqrt(w*h)',full='sqrt(w*h)*1280/max(parentW,parentH)',tensor='sqrt(actual tensor box w*h)'),train=dict(updates=1000,microbatch=2,effective_batch=2,LR=.001,weight_decay=0,optimizer='AdamW',native_E2ELoss_epochs=20,native_update_every=50,AMP_init_scale=1024,growth_interval=1000000,augmentation=False,milestones=list(range(0,1001,50)),primary_weights='live',EMA='separate',thresholds=[.05,.1,.25],primary_threshold=.1,cap_internal=2000,cap_output=500,floor=.001),budget=dict(GPU_seconds=10800,CPU_seconds=7200,artifact_GiB=5,reserve_GiB=10),paired_uncertainty=dict(bootstrap=2000,seed=2026,unit='source parent'),error_precedence='correct-class TP; same-class match below threshold; class-agnostic operating TP implies wrong_class; remaining any raw IoU>=.5 implies competition; any raw IoU>=.1 localization; else no_proposal; cap/filter trace reported separately',test_used=False,val_used=False)
  helpers=[ROOT/'scripts/skin_multicondition_v1/evaluation/evaluator.py',ROOT/'scripts/skin_multicondition_v1/finetune_data.py',ROOT/'scripts/skin_multicondition_v4/data.py',ROOT/'scripts/model_diagnostics_after_v4/gpu.py']
  write_json(CD/'protocol.json',protocol);write_json(RD/'input_manifest.json',dict(protocol=protocol,helper_hashes={str(f):sha(f) for f in helpers},source_image_hashes={r['source']:r['source_sha256'] for r in pool}));write_json(RD/'protocol_lock.json',dict(at=now(),sha256=sha(CD/'protocol.json'),before_selection_and_predictions=True));task(1,'DONE','input_manifest.json; protocol_lock.json')
  inventory=[];unique_small=0
  for a in train['annotations']:
   im=imap[a['image_id']];x,y,w,h=a['bbox'];side=math.sqrt(w*h);full=side*1280/max(im['width'],im['height']);unique_small+=full<8
   inventory.append(dict(parent_id=a['image_id'],annotation_id=a['id'],class_id=a['category_id']-1,source_width=w,source_height=h,source_side=side,full1280_side=full,view='full',sample_id='',window=json.dumps([0,0,im['width'],im['height']]),visible_fraction=1.,scale=1280/max(im['width'],im['height']),tensor_width=w*1280/max(im['width'],im['height']),tensor_height=h*1280/max(im['width'],im['height'])))
  for r in tiles:
   win=r['window'];scale=1280/max(win[2]-win[0],win[3]-win[1])
   for a in r['annotations']:
    orig=ann[a['annotation_id']];im=imap[r['parent_image_id']];x,y,w,h=orig['bbox'];b=a['tile_box'];inventory.append(dict(parent_id=r['parent_image_id'],annotation_id=a['annotation_id'],class_id=a['class_id'],source_width=w,source_height=h,source_side=math.sqrt(w*h),full1280_side=math.sqrt(w*h)*1280/max(im['width'],im['height']),view='tile',sample_id=r['id'],window=json.dumps(win),visible_fraction=a['retained_fraction'],scale=scale,tensor_width=(b[2]-b[0])*scale,tensor_height=(b[3]-b[1])*scale))
  assert unique_small==7816;write_csv(RD/'geometry_inventory.csv',inventory,list(inventory[0]));task(2,'DONE','geometry_inventory.csv; unique source GT versus repeated tile exposures distinguished')
  candidates={};reject=Counter();rejected=[]
  for a in train['annotations']:
   if time.monotonic()>deadline:raise TimeoutError('INCOMPLETE_BUDGET CPU')
   iid=a['image_id'];im=imap[iid];x,y,w,h=a['bbox'];k=a['category_id']-1
   if k not in [4,6,7] and math.sqrt(w*h)>=12:continue
   if min(im['width'],im['height'])<768:reject['source_too_small']+=1;continue
   bx=max(0,min(int(round(x+w/2-384)),im['width']-768));by=max(0,min(int(round(y+h/2-384)),im['height']-768));bwin=[bx,by,bx+768,by+768]
   possible=[r for r in parents[iid] if r['window'][0]<=bx and r['window'][1]<=by and r['window'][2]>=bx+768 and r['window'][3]>=by+768]
   if not possible:reject['no_containing_A']+=1;continue
   A=min(possible,key=lambda r:(((r['window'][0]+r['window'][2])/2-(bx+384))**2+((r['window'][1]+r['window'][3])/2-(by+384))**2,r['id']))
   key=(iid,A['id'],*bwin)
   if key in candidates:continue
   labels,bad=clipped_targets(gts[iid],bwin)
   if bad:reject['B_retained_below_half']+=1;rejected.append(dict(parent_id=iid,A=A['id'],B_window=bwin,bad_annotation_ids=bad,reason='whole-window rejection inherited V4'));continue
   scaleA=1280/max(A['window'][2]-A['window'][0],A['window'][3]-A['window'][1]);gain=(1280/768)/scaleA
   if gain<1.5:reject['scale_gain_below_1_5']+=1;continue
   a_intact={b['annotation_id'] for b in A['annotations'] if b['retained_fraction']>=1-1e-8};common={b['annotation_id'] for b in labels if b['retained_fraction']>=1-1e-8}&a_intact
   if not common:reject['no_intact_common_GT']+=1;continue
   sets={'tiny':{aid for aid in common if math.sqrt(ann[aid]['bbox'][2]*ann[aid]['bbox'][3])*scaleA<8}}
   for cls in [4,6,7]:sets[LABELS[cls]]={aid for aid in common if ann[aid]['category_id']==cls+1}
   candidates[key]=dict(parent_id=iid,A=A,B_window=bwin,B_labels=labels,common=common,sets=sets,gain=gain)
  quotas=protocol['cohorts'];pq=protocol['parent_quotas'];seen={k:set() for k in quotas};parentsets={k:set() for k in pq};parentn=Counter();selected=[];log=[]
  def achieved():return all(len(seen[k])>=v for k,v in quotas.items()) and all(len(parentsets[k])>=v for k,v in pq.items())
  while len(selected)<32 and not achieved():
   best=None;scorebest=-1
   for key,c in sorted(candidates.items()):
    if parentn[c['parent_id']]>=3:continue
    score= sum(min(max(0,v-len(seen[k])),len(c['sets'][k]-seen[k]))/v for k,v in quotas.items())
    score+=sum(min(max(0,pq[k]-len(parentsets[k])),int(bool(c['sets'][k]) and c['parent_id'] not in parentsets[k]))/pq[k] for k in quotas)
    score+=min(max(0,pq['all']-len(parentsets['all'])),int(c['parent_id'] not in parentsets['all']))/pq['all']
    if score>scorebest:best=key;scorebest=score
   if best is None or scorebest<=0:break
   c=candidates.pop(best);selected.append(c);parentn[c['parent_id']]+=1;parentsets['all'].add(c['parent_id'])
   for k in quotas:
    seen[k]|=c['sets'][k]
    if c['sets'][k]:parentsets[k].add(c['parent_id'])
   log.append(dict(pair=len(selected)-1,parent=c['parent_id'],A=c['A']['id'],B=c['B_window'],score=scorebest,unique_counts={k:len(v) for k,v in seen.items()},parents={k:len(v) for k,v in parentsets.items()}))
  canonical={};pairs=[]
  for j,c in enumerate(selected):
   targets=[]
   for aid in sorted(c['common']):
    if aid in canonical:continue
    a=ann[aid];side=math.sqrt(a['bbox'][2]*a['bbox'][3]);scale=1280/max(c['A']['window'][2]-c['A']['window'][0],c['A']['window'][3]-c['A']['window'][1]);t=dict(annotation_id=aid,pair_id=j,parent_id=c['parent_id'],class_id=a['category_id']-1,tiny_A=side*scale<8,full1280_tiny=side*1280/max(imap[c['parent_id']]['width'],imap[c['parent_id']]['height'])<8,side_A=side*scale,side_B=side*1280/768);canonical[aid]=t;targets.append(t)
   pairs.append(dict(pair_id=j,parent_id=c['parent_id'],A=c['A'],B=dict(c['A'],id=f'D2_B_{j}',window=c['B_window'],annotations=c['B_labels'],tile_size=768),scale_gain=c['gain'],canonical_targets=targets))
  coverage=dict(at=now(),status='PASS' if achieved() else 'INSUFFICIENT_COVERAGE',pairs=len(pairs),unique_targets=len(canonical),unique_parent_count=len(parentn),quotas=quotas,counts={k:len(v) for k,v in seen.items()},parent_requirements=pq,parent_counts={k:len(v) for k,v in parentsets.items()},max_pairs_per_parent=max(parentn.values(),default=0),class_support={LABELS[k]:dict(GT=sum(t['class_id']==k for t in canonical.values()),parents=len({t['parent_id'] for t in canonical.values() if t['class_id']==k})) for k in range(8)},rejection_counts=dict(reject))
  write_json(RD/'coverage.json',coverage);write_json(RD/'paired_manifest.json',dict(at=now(),pairs=pairs,canonical_targets=list(canonical.values()),train_only=True));write_json(RD/'selection_log.json',dict(selection=log,rejections=rejected,rule=protocol['selection'],prediction_used=False))
  (RD/'geometry_summary.md').write_text(f'# Geometry inventory\n\n190 train parents;20814 unique GT; {unique_small} GT below8px under historical full1280 convention. {len(inventory)-20814} repeated tile occurrences from928 original valid tiles. Source_side=sqrt(w*h); full side=source_side*1280/max(parent dimensions). Selected tensors must verify actual scale before training.\n\nB uses original768px source crops and rejects any window intersecting a target with retained area<0.5, exactly like V4 tile eligibility. Rejected windows and offending IDs are preserved.\n',encoding='utf8')
  task(3,'DONE' if achieved() else 'BLOCKED','coverage.json; paired_manifest.json; selection_log.json; '+coverage['status'])
  print('D2 COVERAGE',coverage,flush=True)
if __name__=='__main__':main()
