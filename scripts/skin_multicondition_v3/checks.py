"""Meaningful pre-GPU invariants for data geometry and 1->8 class transfer."""
import copy
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel
from .common import *
from .train import semantic_transfer,tensor_hash,Sampler,keep_visible_small_boxes
from scripts.skin_multicondition_v1.finetune_data import clipped_targets

def main():
    checks={};torch.set_num_threads(4)
    b0=YOLO(str(WEIGHTS)).model.float();a=DetectionModel(copy.deepcopy(b0.yaml),nc=1,verbose=False)
    audit_a=semantic_transfer(b0,a);checks['A_new_head_1class']=a.model[-1].nc==1
    # Simulate different learned backbone and head; no one-class Detect tensor may enter stageB.
    with torch.no_grad():
        next(a.model[0].parameters()).add_(.125)
        next(a.model[-1].parameters()).add_(.25)
    b=copy.deepcopy(b0);audit_b=semantic_transfer(a,b)
    checks['B_eight_class_head_byte_identical_to_B0']=all(tensor_hash(b.state_dict()[r['name']])==tensor_hash(b0.state_dict()[r['name']]) for r in audit_b['skipped'])
    checks['B_backbone_matches_stageA']=all(tensor_hash(b.state_dict()[r['name']])==tensor_hash(a.state_dict()[r['name']]) for r in audit_b['copied'])
    checks['B_canonical_names']=list(b.names.values())==LABELS
    checks['both_head_branches_retained']=all(hasattr(b.model[-1],attr) for attr in ['cv2','cv3','one2one_cv2','one2one_cv3'])
    copied_names={r['name'] for r in audit_b['copied']};checks['no_Detect_regression_or_class_tensor_copied']=not any(n.startswith(f'model.{len(b.model)-1}.') for n in copied_names)
    for arm in ['A1','C0']:
        rows=read_jsonl(REPORT/f'{arm}_stageA.jsonl');g=torch.Generator().manual_seed(42);sample=list(Sampler(rows,g,'A'))
        checks[arm+'_816_samples']=len(sample)==816 and max(sample)<len(rows)
        state=g.get_state();expected=list(Sampler(rows,g,'A'));g.set_state(state);checks[arm+'_sampler_rng_replay']=expected==list(Sampler(rows,g,'A'))
        checks[arm+'_only_untyped_class']=all(a['class_id']==0 for r in rows for a in r['annotations'])
    rows=read_jsonl(REPORT/'stageB.jsonl');sample=list(Sampler(rows,torch.Generator().manual_seed(42),'B'))
    checks['B_190full_190tile']=sum(rows[i]['kind']=='full' for i in sample)==190 and sum(rows[i]['kind']=='tile' for i in sample)==190
    checks['B_tiny_visible_labels_not_dropped']=all(a['tile_box'][2]>a['tile_box'][0] and a['tile_box'][3]>a['tile_box'][1] for r in rows for a in r['annotations'])
    target=[dict(box=[0,0,10,10],ann_id=1,cls=0),dict(box=[8,8,8.1,8.1],ann_id=2,cls=1)]
    labels,bad=clipped_targets(target,[6,6,12,12]);checks['whole_crop_rejects_partial_target']=bad==[1] and len(labels)==2
    checks['RR_no_split_leakage']=all(r['split']=='train' for r in rows)
    tiny=np.array([[10.],[10.],[10.1],[10.1]])
    checks['full_transform_preserves_visible_subpixel_box']=bool(keep_visible_small_boxes(tiny,tiny)[0])
    cfg=read_json(CONFIG/'protocol.json');checks['fixed_caps_and_profile']=cfg['validation_profile']==dict(head='one2one',imgsz=1280,tile=1920,cap=2000) and cfg['output_cap']==500
    checks['all_pass']=all(checks.values())
    write_json(REPORT/'adapter_tests.json',dict(at=now(),status='PASS' if checks['all_pass'] else 'FAIL',checks=checks,A_transfer=audit_a,B_transfer=audit_b,resume_integration='Pending actual epoch-boundary pilot; CPU generator replay passed'))
    assert checks['all_pass'],checks
    task(9,'IN_PROGRESS','adapter_tests.json: transfer, head, sampler, geometry and caps PASS','Actual pilot resume test required')
    print('V3 ADAPTER TESTS PASS',len(checks)-1,flush=True)

if __name__=='__main__':main()
