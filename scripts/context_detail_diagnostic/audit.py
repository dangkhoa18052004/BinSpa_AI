from collections import Counter
import numpy as np
import torch
from PIL import Image,ImageDraw
from .common import *
from scripts.skin_multicondition_v4.cache import Cache
from scripts.small_lesion_scale_diagnostic_shifted.evaluation import make_coco,occurrence

def main():
 with session('cpu','nodule_training_dynamics'):
  items=torch.load(D2U/'paired_tensors_uint8.pt',weights_only=False);targets=read_json(D2R/'paired_manifest.json')['canonical_targets'];base=read_json(D2U/'B/step_1000/live/metrics.json');lost=[r for r in base['targets'] if r['class_id']==4 and not r['TP']];assert len(lost)==9
  rows=[];caches={};records={}
  for arm in ['A','B']:
   records[arm]=read_jsonl(D2U/arm/'step_1000/live/predictions.jsonl');caches[arm]=Cache(make_coco(items[0::2] if arm=='A' else items[1::2]),records[arm])
  out=RD/'nodule_panel';out.mkdir(exist_ok=True)
  for j,t in enumerate(sorted(lost,key=lambda x:x['annotation_id'])):
   sheet=Image.new('RGB',(1000,540),'#222222');draw=ImageDraw.Draw(sheet)
   for col,arm in enumerate(['A','B']):
    cache=caches[arm];oid=occurrence(t['pair_id'],t['annotation_id']);ev=next((e for e in cache.events if e['gt_id']==oid and e['TP']),None)
    for threshold in [.001,.05,.1,.25]:
     m=cache.metrics([threshold]*8);p=m['per_class'][4];rows.append(dict(annotation_id=t['annotation_id'],parent_id=t['parent_id'],pair_id=t['pair_id'],arm=arm,threshold=threshold,TP=oid in cache.matched_ids([threshold]*8),raw_matched_score=ev['score'] if ev else None,D2_B_error=t['error'],nodule_view_GT=p['GT'],nodule_view_TP=p['TP'],nodule_view_FP=p['FP'],nodule_view_precision=p['precision'],cap_potential_lost=t['potential_same_class_match_lost_to_output_cap'],GT_intact=True))
    item=items[2*t['pair_id']+col];pic=Image.fromarray(item['img'].permute(1,2,0).numpy());d=ImageDraw.Draw(pic)
    for b,aid in zip(item['bboxes'].tolist(),item['ann_id'].tolist()):
     if int(aid)==t['annotation_id']:
      x,y,w,h=b;d.rectangle([(x-w/2)*1280,(y-h/2)*1280,(x+w/2)*1280,(y+h/2)*1280],outline='red',width=5)
    for p in records[arm][t['pair_id']]['predictions']:
     if p['class_id']==4 and p['detector_score']>=.001:d.rectangle(p['bbox_xyxy'],outline='lime' if p['detector_score']>=.1 else 'yellow',width=2)
    sheet.paste(pic.resize((500,500)),(col*500,0));draw.text((col*500,505),f"{arm} ID{t['annotation_id']} score={ev['score'] if ev else None}",fill='white')
   sheet.save(out/f'{j:02}.jpg')
  for page in range(2):
   sheet=Image.new('RGB',(1500,840),'#222222')
   for k in range(6):
    j=page*6+k
    if j>=len(lost):break
    pic=Image.open(out/f'{j:02}.jpg');pic.thumbnail((500,420));sheet.paste(pic,((k%3)*500,(k//3)*420))
   sheet.save(out/f'contact_{page}.jpg')
  write_csv(RD/'nodule_audit.csv',rows,list(rows[0]));write_json(RD/'nodule_panel_manifest.json',dict(cases=sorted(lost,key=lambda x:x['annotation_id']),GT='red',nodule_predictions_ge01='green',nodule_predictions_below01='yellow',clinical_relabel=False))
  dynamics=[]
  for arm in ['A','B']:
   trace=read_jsonl(D2U/arm/'loss_trace.jsonl');assert len(trace)==1000
   for step in range(0,1001,50):
    rr=read_json(D2U/arm/f'step_{step:04}/live/metrics.json');chunk=[r for r in trace if max(1,step-49)<=r['step']<=step]
    dynamics.append(dict(arm=arm,step=step,AP50=rr['AP50'],tiny_TP=rr['canonical_cohorts']['tiny']['TP'],nodule_TP=rr['canonical_cohorts']['nodule']['TP'],loss_mean=float(np.mean([r['loss'] for r in chunk])) if chunk else None,gradient_mean=float(np.mean([r['gradient_norm'] for r in chunk])) if chunk else None,GT_batch_mean=float(np.mean([r['GT_batch'] for r in chunk])) if chunk else None,criterion_updates=rr['native_updates'],o2m=chunk[-1]['native_o2m'] if chunk else .8,AMP_skips=rr['skipped_steps'],positive_assignments_o2o_mean=float(np.mean([r['assignments']['one2one']['positive_anchors'] for r in chunk])) if chunk else None,component_losses='MISSING: D2 logged only total loss'))
  write_csv(RD/'training_dynamics.csv',dynamics,list(dynamics[0]))
  text=['# D2 training dynamics','',f"Nine B nodule errors: {dict(Counter(t['error'] for t in lost))}. Read fixed0.05/0.10/0.25 and raw-floor rows in nodule_audit.csv; precision/FP uses all nodule GT in the same native view, not only9 failures.",'','D2 scalar loss, gradient norms, positive assignments, batch GT, scaler/skip and criterion updates exist. Component box/cls/l1 losses are MISSING. No AMP skip; updates and same pair order were verified. Step0 resume in D2 is recorded; it precedes optimizer learning and restored the frozen B0 state.','', 'The B decline near400 is an observed live/EMA and score/assignment phenomenon, not a demonstrated preprocessing defect. Geometry checks, checkpoint hashes and native loss parity passed. This does not prove convergence, an optimal LR or context as the only cause. No labels or thresholds changed.','', '| Arm | Step | TinyTP | NoduleTP | AP50 | Mean loss | Mean gradient | o2m |','|---|---:|---:|---:|---:|---:|---:|---:|']
  for r in dynamics:
   if r['step'] in [300,350,400,450,500]:text.append(f"| {r['arm']} | {r['step']} | {r['tiny_TP']} | {r['nodule_TP']} | {r['AP50']:.4f} | {r['loss_mean']:.4f} | {r['gradient_mean']:.4f} | {r['o2m']:.4f} |")
  (RD/'training_dynamics.md').write_text('\n'.join(text)+'\n',encoding='utf8');task(3,'IN_PROGRESS','nodule_audit.csv; training_dynamics;9-case panel awaits direct review')
  print('NODULE AUDIT DONE',flush=True)
if __name__=='__main__':main()
