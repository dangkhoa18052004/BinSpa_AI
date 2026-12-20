from collections import Counter
import numpy as np
import torch
from .common import *
def main():
 assert read_json(RD/'pre_M_decision.json')['decision']=='RUN_M'
 original=read_json(D2C/'pair_order.json')['updates'];counts=np.zeros((49,2),dtype=int);schedule=[]
 for step,(i,j) in enumerate(original):
  choices=[]
  for orientation in [0,1]:
   views=[orientation,1-orientation];trial=counts.copy();trial[i,views[0]]+=1;trial[j,views[1]]+=1;score=int(np.abs(trial[:,0]-trial[:,1]).sum());choices.append((score,orientation,trial,views))
  bestscore=min(c[0] for c in choices);valid=[c for c in choices if c[0]==bestscore];chosen=next((c for c in valid if c[1]==step%2),valid[0]);counts=chosen[2];schedule.append(dict(step=step+1,pairs=[i,j],views=['A' if k==0 else 'B' for k in chosen[3]]))
 assert len(schedule)==1000 and counts.sum()==2000 and counts[:,0].sum()==counts[:,1].sum()==1000
 expected=Counter(i for pair in original for i in pair);assert all(counts[p].sum()==expected[p] for p in range(49))
 write_json(CD/'mixed_order.json',dict(seed=2026,original_pair_order_sha256=sha(D2C/'pair_order.json'),rule=read_json(CD/'protocol.json')['mixed_view_order'],schedule=schedule,pair_counts=counts.tolist()))
 cache=torch.load(D2U/'paired_tensors_uint8.pt',weights_only=False);pairs=read_json(D2R/'paired_manifest.json')['pairs'];classes=Counter();ann_counts=Counter();rows=[]
 for p in range(49):
  for v,arm in enumerate(['A','B']):
   n=int(counts[p,v]);item=cache[2*p+v];cls=item['cls'].flatten().int().tolist()
   for k in cls:classes[(arm,k)]+=n
   for aid in item['ann_id'].tolist():ann_counts[(arm,int(aid))]+=n
   rows.append(dict(pair_id=p,parent_id=pairs[p]['parent_id'],view=arm,inputs=n,GT_per_input=len(cls),GT_exposures=n*len(cls),view_imbalance=int(counts[p,0]-counts[p,1])))
 write_csv(RD/'exposure_audit.csv',rows,list(rows[0]));write_json(RD/'exposure_summary.json',dict(total_inputs=2000,A_inputs=1000,B_inputs=1000,parent_count=len({r['parent_id'] for r in rows}),pair_counts=counts.tolist(),max_pair_imbalance=int(np.abs(counts[:,0]-counts[:,1]).max()),class_exposures={f'{arm}_{LABELS[k]}':n for (arm,k),n in classes.items()},annotation_exposures={f'{arm}_{aid}':n for (arm,aid),n in ann_counts.items()},total_pair_exposure_equals_D2=True,all_visible_labels_kept=True))
 files=[CD/'protocol.json',CD/'mixed_order.json',D2U/'paired_tensors_uint8.pt',D2R/'paired_manifest.json',RD/'pre_M_decision.json']+[Path(__file__).with_name(f) for f in ['mixed_order.py','mixed_train.py','scoring.py','common.py']]
 write_json(RD/'training_lock.json',dict(at=now(),protocol_sha256=sha(CD/'protocol.json'),hashes={str(f):sha(f) for f in files},before_first_M_update=True))
 task(6,'DONE','mixed_order1000x2; exposure_audit; training_lock before first update')
 print('MIXED ORDER LOCKED',counts.sum(),int(np.abs(counts[:,0]-counts[:,1]).max()),flush=True)
if __name__=='__main__':main()
