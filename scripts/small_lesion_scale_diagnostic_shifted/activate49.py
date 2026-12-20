"""Activate the exact49-pair proposal explicitly approved by the user."""
import math,shutil
from collections import Counter
from .common import *
from scripts.skin_multicondition_v1.error_analysis import gt_by_image
from scripts.skin_multicondition_v1.finetune_data import clipped_targets
def main():
 assert not (RD/'paired_manifest.json').exists()
 archive=RD/'before_49_authorization';archive.mkdir(exist_ok=True)
 for f in [CD/'protocol.json',RD/'protocol_lock.json',RD/'handoff.json']:
  if f.exists():shutil.copy2(f,archive/f.name)
 cfg=read_json(CD/'protocol.json');cfg.update(at=now(),max_pairs=49,max_pairs_per_parent=3,authorization='Explicit user approval15/11/2026:49 pairs, preserve all quotas/QA/budget and1000 updates each; noV5',plan_sha256=sha(PLAN),paired_schedule='precomputed random permutations of49 pair indices, continuous cycle, exactly2 indices per successful update,1000 updates; identical forA/B',checkpoint='last atomic; milestone400 and1000; no quality early stop or best checkpoint selection',panel_errors='fixed first20 canonical both-wrong targets by annotation ID at1000; also first8 A-wrong/B-right and reverse, no tuning',ramp='native E2ELoss20 epochs, criterion.update once per50 successful updates')
 write_json(CD/'protocol.json',cfg)
 selected=read_json(RD/'pair_limit_feasibility/selected_candidates.json');assert sha(RD/'pair_limit_feasibility/selected_candidates.json')==read_json(RD/'proposal_49_pairs.json')['selected_candidates_sha256']
 train=read_json(DATA/'coco/train.json');ann={a['id']:a for a in train['annotations']};ims={i['id']:i for i in train['images']};gts=gt_by_image(train);pool={r['id']:r for r in read_jsonl(ROOT/'reports/skin_multicondition_v4/virtual_pool.jsonl')};canonical={};pairs=[];counts={g:set() for g in cfg['cohorts']};parentsets={g:set() for g in cfg['parent_quotas']}
 for j,c in enumerate(selected):
  A=pool[c['A_id']];labels,bad=clipped_targets(gts[c['parent_id']],c['B_window']);assert not bad;B=dict(A,id=f'D2_49_B_{j}',window=c['B_window'],annotations=labels,tile_size=768);scale=1280/max(A['window'][2]-A['window'][0],A['window'][3]-A['window'][1]);targets=[]
  for aid in c['common']:
   if aid in canonical:continue
   a=ann[aid];side=math.sqrt(a['bbox'][2]*a['bbox'][3]);t=dict(annotation_id=aid,pair_id=j,parent_id=c['parent_id'],class_id=a['category_id']-1,tiny_A=side*scale<8,full1280_tiny=side*1280/max(ims[c['parent_id']]['width'],ims[c['parent_id']]['height'])<8,side_A=side*scale,side_B=side*1280/768);canonical[aid]=t;targets.append(t)
  pairs.append(dict(pair_id=j,parent_id=c['parent_id'],A=A,B=B,scale_gain=(1280/768)/scale,canonical_targets=targets));parentsets['all'].add(c['parent_id'])
  for g,ids in c['sets'].items():
   counts[g].update(ids)
   if ids:parentsets[g].add(c['parent_id'])
 coverage=dict(at=now(),status='PASS',pairs=len(pairs),unique_targets=len(canonical),unique_parent_count=len(parentsets['all']),quotas=cfg['cohorts'],counts={g:len(v) for g,v in counts.items()},parent_requirements=cfg['parent_quotas'],parent_counts={g:len(v) for g,v in parentsets.items()},max_pairs_per_parent=max(Counter(p['parent_id'] for p in pairs).values()),class_support={LABELS[k]:dict(GT=sum(t['class_id']==k for t in canonical.values()),parents=len({t['parent_id'] for t in canonical.values() if t['class_id']==k})) for k in range(8)})
 assert len(pairs)==49 and coverage['max_pairs_per_parent']<=3
 assert all(coverage['counts'][g]>=q for g,q in cfg['cohorts'].items());assert all(coverage['parent_counts'][g]>=q for g,q in cfg['parent_quotas'].items())
 write_json(RD/'paired_manifest.json',dict(at=now(),pairs=pairs,canonical_targets=list(canonical.values()),train_only=True));write_json(RD/'coverage.json',coverage)
 import numpy as np
 rng=np.random.default_rng(2026);order=[]
 while len(order)<2000:order.extend(rng.permutation(49).tolist())
 write_json(CD/'pair_order.json',dict(seed=2026,updates=[order[i:i+2] for i in range(0,2000,2)]))
 write_json(RD/'protocol_lock.json',dict(at=now(),sha256=sha(CD/'protocol.json'),paired_manifest_sha256=sha(RD/'paired_manifest.json'),pair_order_sha256=sha(CD/'pair_order.json'),before_tensor_QA_and_training=True))
 write_json(RD/'continuation_state.json',dict(at=now(),status='AUTHORIZED_49_PAIRS_QA_PENDING',training_started=False));task(3,'DONE','49-pair authorization; coverage PASS; exact proposal activated')
 print(coverage,flush=True)
if __name__=='__main__':main()
