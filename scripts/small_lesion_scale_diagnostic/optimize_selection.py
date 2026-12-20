"""User-authorized continuation: solve quota feasibility without changing crop/labels."""
import math
from collections import defaultdict,Counter
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import coo_matrix
from .common import *
from scripts.skin_multicondition_v1.error_analysis import gt_by_image
from scripts.skin_multicondition_v1.finetune_data import clipped_targets

def main():
 out=RD/'optimized_selection';out.mkdir(exist_ok=True)
 assert not (out/'result.json').exists(),'Preserve completed feasibility result'
 with session('cpu','constrained_selection'):
  train=read_json(DATA/'coco/train.json');ann={a['id']:a for a in train['annotations']};im={i['id']:i for i in train['images']};gts=gt_by_image(train);pools=defaultdict(list)
  for r in read_jsonl(ROOT/'reports/skin_multicondition_v4/virtual_pool.jsonl'):
   if r['kind']=='tile':pools[r['parent_image_id']].append(r)
  candidates={};rejected=Counter()
  for a in train['annotations']:
   iid=a['image_id'];meta=im[iid];x,y,w,h=a['bbox'];cls=a['category_id']-1
   if cls not in [4,6,7] and math.sqrt(w*h)>=12:continue
   if min(meta['width'],meta['height'])<768:continue
   bx=max(0,min(int(round(x+w/2-384)),meta['width']-768));by=max(0,min(int(round(y+h/2-384)),meta['height']-768));bw=[bx,by,bx+768,by+768]
   eligible=[r for r in pools[iid] if r['window'][0]<=bx and r['window'][1]<=by and r['window'][2]>=bx+768 and r['window'][3]>=by+768]
   if not eligible:continue
   A=min(eligible,key=lambda r:(((r['window'][0]+r['window'][2])/2-(bx+384))**2+((r['window'][1]+r['window'][3])/2-(by+384))**2,r['id']));key=(iid,A['id'],*bw)
   if key in candidates:continue
   labels,bad=clipped_targets(gts[iid],bw)
   if bad:continue
   scale=1280/max(A['window'][2]-A['window'][0],A['window'][3]-A['window'][1])
   if (1280/768)/scale<1.5:continue
   common={b['annotation_id'] for b in labels if b['retained_fraction']>=1-1e-8}&{b['annotation_id'] for b in A['annotations'] if b['retained_fraction']>=1-1e-8}
   if not common:continue
   sets={'tiny':{aid for aid in common if math.sqrt(ann[aid]['bbox'][2]*ann[aid]['bbox'][3])*scale<8}}
   for k in [4,6,7]:sets[LABELS[k]]={aid for aid in common if ann[aid]['category_id']==k+1}
   candidates[key]=dict(parent_id=iid,A=A,B=dict(A,id='pending',window=bw,annotations=labels,tile_size=768),common=sorted(common),sets={k:sorted(v) for k,v in sets.items()})
  cs=[v for k,v in sorted(candidates.items())];jsonl(out/'candidate_manifest.jsonl',cs)
  protocol=read_json(CD/'protocol.json');quotas=protocol['cohorts'];pq=protocol['parent_quotas'];names=list(quotas);n=len(cs);var={};nextvar=n
  def variable(key):
   nonlocal nextvar
   if key not in var:var[key]=nextvar;nextvar+=1
   return var[key]
  memberships=defaultdict(list);parent_members=defaultdict(list)
  for j,c in enumerate(cs):
   parent_members[('all',c['parent_id'])].append(j)
   for group in names:
    for aid in c['sets'][group]:memberships[(group,aid)].append(j)
    if c['sets'][group]:parent_members[(group,c['parent_id'])].append(j)
  for key in memberships:variable(('GT',*key))
  for key in parent_members:variable(('parent',*key))
  rr=[];cc=[];vv=[];lo=[];hi=[]
  def constraint(terms,lower=-np.inf,upper=np.inf):
   row=len(lo)
   for col,val in terms:rr.append(row);cc.append(col);vv.append(val)
   lo.append(lower);hi.append(upper)
  constraint([(j,1) for j in range(n)],upper=32)
  for (group,parent),members in parent_members.items():
   if group=='all':constraint([(j,1) for j in members],upper=3)
   z=variable(('parent',group,parent));constraint([(z,1)]+[(j,-1) for j in members],upper=0)
  for (group,aid),members in memberships.items():
   z=variable(('GT',group,aid));constraint([(z,1)]+[(j,-1) for j in members],upper=0)
  quota_rows={}
  for group,target in quotas.items():
   quota_rows[group]=len(lo);constraint([(variable(('GT',g,aid)),1) for g,aid in memberships if g==group],lower=target)
  for group,target in pq.items():constraint([(variable(('parent',g,iid)),1) for g,iid in parent_members if g==group],lower=target)
  matrix=coo_matrix((vv,(rr,cc)),shape=(len(lo),nextvar)).tocsc();bounds=Bounds(np.zeros(nextvar),np.ones(nextvar));integrality=np.ones(nextvar)
  objective=np.zeros(nextvar);objective[:n]=1
  started=time.monotonic();result=milp(objective,integrality=integrality,bounds=bounds,constraints=LinearConstraint(matrix,np.array(lo),np.array(hi)),options=dict(time_limit=300,mip_rel_gap=0.))
  summary=dict(at=now(),candidate_count=n,candidate_GT_support={g:sum(k[0]==g for k in memberships) for g in names},variables=nextvar,constraints=len(lo),protocol_sha256=sha(CD/'protocol.json'),candidate_manifest_sha256=sha(out/'candidate_manifest.jsonl'),solver='scipy.optimize.milp / installed HiGHS',time_limit=300,seconds=time.monotonic()-started,status=int(result.status),message=result.message,optimal_pair_count=float(result.fun) if result.fun is not None else None,changed='Selection algorithm only; same finite GT-centered candidate generation, source, border policy, quotas, max32/max3; no prediction used')
  if result.x is not None:
   selected=[c for j,c in enumerate(cs) if result.x[j]>.5];write_json(out/'selected_candidates.json',selected);summary['selected_pairs']=len(selected);summary['outcome']='FEASIBLE'
  elif result.status==2:
   # Diagnose the exact upper bound on tiny support while retaining every other quota.
   objective=np.zeros(nextvar)
   for (group,aid) in memberships:
    if group=='tiny':objective[variable(('GT',group,aid))]=-1
   relaxed=np.array(lo);relaxed[quota_rows['tiny']]=0
   upper=milp(objective,integrality=integrality,bounds=bounds,constraints=LinearConstraint(matrix,relaxed,np.array(hi)),options=dict(time_limit=300,mip_rel_gap=0.))
   summary.update(outcome='PROVEN_INFEASIBLE_FOR_LOCKED_CANDIDATES',maximum_tiny_if_optimal=-float(upper.fun) if upper.status==0 else None,upper_bound_on_maximum_tiny=-float(upper.mip_dual_bound) if getattr(upper,'mip_dual_bound',None) is not None else None,relaxed_status=int(upper.status),relaxed_message=upper.message)
   if upper.x is not None:write_json(out/'max_tiny_candidates.json',[c for j,c in enumerate(cs) if upper.x[j]>.5])
  else:summary['outcome']='UNRESOLVED_SOLVER_LIMIT'
  write_json(out/'result.json',summary);print(summary,flush=True)
if __name__=='__main__':main()
