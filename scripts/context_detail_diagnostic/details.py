"""Additional diagnostic tables from frozen predictions, never train or tune."""
from collections import Counter
import numpy as np
from .common import *
from .scoring import canvas_coco
from scripts.skin_multicondition_v1.evaluation.evaluator import iou
from scripts.small_lesion_scale_diagnostic_shifted.evaluation import occurrence

def main():
 with session('cpu','detailed_error_provenance'):
  manifest=read_json(D2R/'paired_manifest.json');pairs=manifest['pairs'];geometry={(g['pair_id'],g['arm'],g['annotation_id']):g for g in read_jsonl(D2R/'actual_tensor_geometry.jsonl')};rows=list(csv.DictReader((RD/'nodule_audit.csv').open(encoding='utf8')))
  for row in rows:
   arm=row['arm'];pid=int(row['pair_id']);aid=int(row['annotation_id']);g=geometry[(pid,arm,aid)];preds=read_jsonl(D2U/arm/'step_1000/live/predictions.jsonl')[pid]['predictions'];same=[p for p in preds if p['class_id']==4];over=iou([g['tensor_box']],[p['bbox_xyxy'] for p in same])[0] if same else []
   best=max(range(len(same)),key=lambda j:over[j]) if len(same) else None
   original_match=next(t for t in read_json(D2U/arm/'step_1000/live/metrics.json')['targets'] if t['annotation_id']==aid);row['raw_matched_IoU']=original_match['matched_IoU']
   row.update(best_same_class_IoU=float(over[best]) if best is not None else None,score_of_best_IoU=same[best]['detector_score'] if best is not None else None,matched_class_id=4 if row['raw_matched_score'] not in ['',None] else None,tensor_GT_box=json.dumps(g['tensor_box']),source_GT_box=json.dumps(g['source_box']),visible_fraction=g['visible_fraction'],scale_x=g['scale_x'],scale_y=g['scale_y'],normalized_center_x=(g['tensor_box'][0]+g['tensor_box'][2])/2560,normalized_center_y=(g['tensor_box'][1]+g['tensor_box'][3])/2560,neighbor_GT_count=len(pairs[pid][arm]['annotations'])-1)
  write_csv(RD/'nodule_audit.csv',rows,list(rows[0]))
  coco=canvas_coco(pairs);gt={a['id']:a for a in coco['annotations']};summary=[];individual=[]
  for path in sorted((RD/'canvas').glob('*/metrics.json')):
   m=read_json(path);records={r['image_id']:r for r in read_jsonl(path.parent/'predictions.jsonl')};traces={r['pair_id']:r for r in read_json(path.parent/'merge_trace.json')};counts=Counter()
   for t in m['targets']:
    aid=occurrence(t['pair_id'],t['annotation_id']);x,y,w,h=gt[aid]['bbox'];box=[x,y,x+w,y+h];pid=t['pair_id'];same=[p for p in records[pid]['predictions'] if p['class_id']==t['class_id']];near=iou([box],[p['bbox_xyxy'] for p in same])[0] if same else []
    def contains_good(pp):return bool(pp and np.any(iou([box],[p['bbox_xyxy'] for p in pp])[0]>=.5))
    sup=[r['prediction'] for r in traces[pid]['suppressed'] if r['prediction']['class_id']==t['class_id'] and r['prediction']['detector_score']>=.1];cap=[p for p in traces[pid]['cap_dropped_predictions'] if p['class_id']==t['class_id'] and p['detector_score']>=.1]
    if t['TP']:kind='TP'
    elif t['raw_TP']:kind='score_below01'
    elif contains_good(sup):kind='NMS_removed_potential_correct_box'
    elif contains_good(cap):kind='cap_removed_potential_correct_box'
    elif t['localization_TP']:kind='wrong_class'
    elif len(near) and max(near)>=.1:kind='localization_or_matching_competition'
    else:kind='no_same_class_proposal_at_floor_cap'
    counts[kind]+=1;individual.append(dict(weights=m['weights'],policy=m['policy'],annotation_id=t['annotation_id'],parent_id=t['parent_id'],class_id=t['class_id'],tiny_A=t['tiny_A'],error=kind,raw_matched_score=t['score']))
   summary.extend(dict(weights=m['weights'],policy=m['policy'],error=k,GT=n) for k,n in counts.items())
  write_csv(RD/'error_breakdown.csv',summary,list(summary[0]));write_csv(RD/'target_error_details.csv',individual,list(individual[0]))
 print('ERROR DETAILS DONE',flush=True)
if __name__=='__main__':main()
