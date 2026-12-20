from collections import defaultdict,Counter
import math
import numpy as np
from .common import *
from .solver import solve
from scripts.skin_multicondition_v1.error_analysis import gt_by_image
from scripts.skin_multicondition_v1.finetune_data import clipped_targets

def main():
 for p in [RD,CD,UD]:p.mkdir(parents=True,exist_ok=True)
 assert not (RD/'paired_manifest.json').exists()
 with session('cpu','shifted_candidate_generation_and_feasibility') as deadline:
  protected=read_json(BASE/'protected_files.json')['hashes']
  for b in ['reports','configs','runs','scripts']:
   root=ROOT/b/'small_lesion_scale_diagnostic'
   for f in root.rglob('*'):
    if f.is_file() and 'shifted_windows_v1' not in f.parts and '__pycache__' not in f.parts and f.suffix!='.pyc':protected[str(f)]=sha(f)
  write_json(RD/'protected_files.json',dict(at=now(),hashes=protected))
  cfg=read_json(ROOT/'configs/small_lesion_scale_diagnostic/protocol.json');cfg.update(at=now(),version='D2_shifted_windows_v1',authorization='User explicitly requested completing remaining D2 after informed of infeasibility; bounded one-factor continuation, earlier results preserved',original_protocol_sha256=sha(ROOT/'configs/small_lesion_scale_diagnostic/protocol.json'),windowB_candidate_rule='Original GT-centered768 window shifted by Cartesian offsets[-368,-320,-256,-192,-128,-64,0,64,128,192,256,320,368] source pixels; clamp to source image; require anchor intact and B within A; nearest containing A then sample_id; no score used',selection='Exact binary quota feasibility/minimum number pairs via installed HiGHS; deterministic sorted candidate pool',recipe_changed='Only B candidate window positions and constrained subset selection; all sizes, quotas, max32/max3, border policy and train recipe unchanged')
  write_json(CD/'protocol.json',cfg);write_json(RD/'protocol_lock.json',dict(at=now(),sha256=sha(CD/'protocol.json'),before_candidate_generation_and_any_inference=True));write_json(RD/'input_manifest.json',dict(protocol=cfg,helper_source_sha256=sha(ROOT/'scripts/small_lesion_scale_diagnostic/qa.py')))
  write_json(RD/'preflight.json',dict(at=now(),GPU=command(['nvidia-smi']),storage=storage(1.6),previous_result=read_json(BASE/'optimized_selection/result.json'),protected_files=len(protected),budget_shared_with_original_D2=True));task(0,'DONE','preflight.json; protected_files.json');task(1,'DONE','separate protocol and original protocol SHA; one-factor geometry amendment')
  train=read_json(DATA/'coco/train.json');assert sha(DATA/'coco/train.json')==cfg['train_sha256'];assert sha(WEIGHTS)==cfg['weights_sha256'];im={i['id']:i for i in train['images']};ann={a['id']:a for a in train['annotations']};gts=gt_by_image(train);pools=defaultdict(list)
  for r in read_jsonl(ROOT/'reports/skin_multicondition_v4/virtual_pool.jsonl'):
   if r['kind']=='tile':pools[r['parent_image_id']].append(r)
  candidates={};seen=set();rejected=Counter()
  for iid in sorted(im):
   meta=im[iid];gg=gts[iid];boxes=np.array([g['box'] for g in gg]);areas=(boxes[:,2]-boxes[:,0])*(boxes[:,3]-boxes[:,1])
   for a in gg:
    x,y,xx,yy=a['box'];w,h=xx-x,yy-y
    if a['cls'] not in [4,6,7] and math.sqrt(w*h)>=12:continue
    for dx in [-368,-320,-256,-192,-128,-64,0,64,128,192,256,320,368]:
     for dy in [-368,-320,-256,-192,-128,-64,0,64,128,192,256,320,368]:
      if min(meta['width'],meta['height'])<768:continue
      bx=max(0,min(int(round((x+xx)/2-384))+dx,meta['width']-768));by=max(0,min(int(round((y+yy)/2-384))+dy,meta['height']-768));bw=[bx,by,bx+768,by+768];key=(iid,*bw)
      if key in seen:continue
      seen.add(key)
      if not (bx<=x and by<=y and bx+768>=xx and by+768>=yy):continue
      eligible=[r for r in pools[iid] if r['window'][0]<=bx and r['window'][1]<=by and r['window'][2]>=bx+768 and r['window'][3]>=by+768]
      if not eligible:rejected['no_A']+=1;continue
      A=min(eligible,key=lambda r:(((r['window'][0]+r['window'][2])/2-(bx+384))**2+((r['window'][1]+r['window'][3])/2-(by+384))**2,r['id']))
      clipw=np.maximum(np.minimum(boxes[:,2],bx+768)-np.maximum(boxes[:,0],bx),0);cliph=np.maximum(np.minimum(boxes[:,3],by+768)-np.maximum(boxes[:,1],by),0);frac=clipw*cliph/areas;intersect=(clipw>0)&(cliph>0)
      if np.any(intersect&(frac<.5)):rejected['border_below_half']+=1;continue
      scale=1280/max(A['window'][2]-A['window'][0],A['window'][3]-A['window'][1])
      if (1280/768)/scale<1.5:continue
      intactA={b['annotation_id'] for b in A['annotations'] if b['retained_fraction']>=1-1e-8};common={gg[k]['ann_id'] for k in np.flatnonzero(intersect&(frac>=1-1e-8))}&intactA
      sets={'tiny':[aid for aid in sorted(common) if math.sqrt(ann[aid]['bbox'][2]*ann[aid]['bbox'][3])*scale<8]}
      for cls in [4,6,7]:sets[LABELS[cls]]=[aid for aid in sorted(common) if ann[aid]['category_id']==cls+1]
      if not any(sets.values()):continue
      candidates[(iid,A['id'],*bw)]=dict(parent_id=iid,A_id=A['id'],B_window=bw,common=sorted(common),sets=sets)
   assert time.monotonic()<deadline-300,'INCOMPLETE_BUDGET CPU'
  # Equivalent candidates for quota solving share parent and every protected/tiny ID set.
  representatives={}
  for key,c in sorted(candidates.items()):
   signature=(c['parent_id'],*(tuple(c['sets'][g]) for g in cfg['cohorts']))
   representatives.setdefault(signature,c)
  cs=list(representatives.values());out=RD/'selection';out.mkdir(exist_ok=True);result=solve(cs,out)
  write_json(RD/'selection_log.json',dict(candidate_rule=cfg['windowB_candidate_rule'],rejected=dict(rejected),candidate_count=len(cs),prediction_used=False,solver=result));task(2,'DONE','original geometry_inventory.csv reused by hash, candidate geometry checked from source boxes')
  if result['outcome']!='FEASIBLE':
   write_json(RD/'handoff.json',dict(at=now(),status='INSUFFICIENT_COVERAGE',solver=result,paired_training_complete=False));task(3,'BLOCKED','Constrained shifted-window pool did not meet quotas');return
  selected=read_json(out/'selected_candidates.json');poolbyid={r['id']:r for pp in pools.values() for r in pp};pairs=[];canonical={};counts={g:set() for g in cfg['cohorts']};parentsets={g:set() for g in cfg['parent_quotas']}
  for j,c in enumerate(selected):
   A=poolbyid[c['A_id']];labels,bad=clipped_targets(gts[c['parent_id']],c['B_window']);assert not bad;B=dict(A,id=f'D2_shift_B_{j}',window=c['B_window'],annotations=labels,tile_size=768);scale=1280/max(A['window'][2]-A['window'][0],A['window'][3]-A['window'][1]);targets=[]
   for aid in c['common']:
    if aid in canonical:continue
    a=ann[aid];side=math.sqrt(a['bbox'][2]*a['bbox'][3]);t=dict(annotation_id=aid,pair_id=j,parent_id=c['parent_id'],class_id=a['category_id']-1,tiny_A=side*scale<8,full1280_tiny=side*1280/max(im[c['parent_id']]['width'],im[c['parent_id']]['height'])<8,side_A=side*scale,side_B=side*1280/768);canonical[aid]=t;targets.append(t)
   pairs.append(dict(pair_id=j,parent_id=c['parent_id'],A=A,B=B,scale_gain=(1280/768)/scale,canonical_targets=targets));parentsets['all'].add(c['parent_id'])
   for g,ids in c['sets'].items():
    counts[g].update(ids)
    if ids:parentsets[g].add(c['parent_id'])
  coverage=dict(at=now(),status='PASS',pairs=len(pairs),unique_targets=len(canonical),unique_parent_count=len(parentsets['all']),quotas=cfg['cohorts'],counts={g:len(v) for g,v in counts.items()},parent_requirements=cfg['parent_quotas'],parent_counts={g:len(v) for g,v in parentsets.items()},max_pairs_per_parent=max(Counter(p['parent_id'] for p in pairs).values()),class_support={LABELS[k]:dict(GT=sum(t['class_id']==k for t in canonical.values()),parents=len({t['parent_id'] for t in canonical.values() if t['class_id']==k})) for k in range(8)})
  assert coverage['pairs']<=32 and coverage['max_pairs_per_parent']<=3;assert all(coverage['counts'][g]>=q for g,q in cfg['cohorts'].items());assert all(coverage['parent_counts'][g]>=q for g,q in cfg['parent_quotas'].items())
  write_json(RD/'coverage.json',coverage);write_json(RD/'paired_manifest.json',dict(at=now(),pairs=pairs,canonical_targets=list(canonical.values()),train_only=True));task(3,'DONE','coverage PASS; constrained selection; all quotas unchanged')
  print('SHIFTED COVERAGE PASS',coverage,flush=True)
if __name__=='__main__':main()
