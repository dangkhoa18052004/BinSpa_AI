"""Lock a single V3 recipe before candidate outcomes; record human-agent QA."""
import csv
from .common import *

def main():
    assert not (CONFIG/'protocol.json').exists(),'Protocol is immutable once created'
    inventory=read_json(REPORT/'data_inventory.json');assert inventory['acne04_v3_train']>0
    write_json(REPORT/'visual_qa.json',dict(at=now(),reviewer='single execution agent',acne04=dict(status='PASS',overlay='qa/acne04_geometry.png',observations='Sparse, dense and minimum-size source-circle boxes align with lesions in the inspected views; all-image numerical round-trip and EXIF checks passed; clinical correctness not inferred'),memi=dict(status='DEFERRED_TRAIN',overlays=['qa/memi_conversion.png','qa/acnedet_melasma.png'],observations='MEMI masks contain broad connected cheek/forehead regions and many disconnected specks (1 to39 components in reviewed examples). ACNE-DET melasma supervision uses small per-lesion boxes. Component enclosing boxes would merge these targets and include background. No consistent clinical equivalence established; do not invent splitting/erosion or pseudo-labels.',decision='Keep all131 segmentation pairs and group split; no MC/M1 training in V3; explicit ontology condition in plan section7.3. No MEMI test inference or selection.')))
    memi=read_json(REPORT/'memi_preparation.json');memi.update(train_status='DEFERRED_ONTOLOGY_MISMATCH',review='visual_qa.json');write_json(REPORT/'memi_preparation.json',memi)
    sources=list(csv.DictReader((REPORT/'source_register.csv').open(encoding='utf8')))
    for r in sources:
        if r['source']=='MEMI-DS':r['license']='CC BY4.0 verified from official Figshare API version1; source_metadata.json';r['role']='Prepared segmentation masks; detector warmup DEFERRED ontology mismatch'
    write_csv(REPORT/'source_register.csv',sources,list(sources[0]))
    old=read_json(ROOT/'configs/skin_multicondition_v2/protocol.yaml')
    aug=old['augmentation'];aug.update(lr0=.0001,epochs=30,patience=8,save_period=-1,max_det=2000)
    hashes={str(REPORT/f):sha(REPORT/f) for f in ['A1_stageA.jsonl','C0_stageA.jsonl','stageB.jsonl','split_lineage.json','quarantine.csv']}
    hashes.update({str(DATA/'coco/val.json'):sha(DATA/'coco/val.json'),str(DATA/'coco/train.json'):sha(DATA/'coco/train.json')})
    cfg=dict(version='3.0',at=now(),plan_sha256=sha(PLAN),weights=str(WEIGHTS),weights_sha256=sha(WEIGHTS),data_hashes=hashes,
        baseline_sha256=sha(REPORT/'baseline.json'),validation_profile=dict(head='one2one',imgsz=1280,tile=1920,cap=2000),output_cap=500,
        score_floor=.001,overlap=.25,merge='class-aware NMS IoU0.7; head/per-pass/global cap2000 then output500',
        augmentation=aug,micro_batch=2,effective_batch=8,optimizer='AdamW',lr0=.0001,weight_decay=.0005,
        stageA=dict(epochs=15,samples_per_epoch=816,sampler='uniform inferred source/parent then uniform member with replacement',classes=['acne_untyped'],initialization='B0 backbone/neck; new1class whole Detect head; same seed in both arms',selection='last completed epoch EMA; no validation checkpoint selection'),
        stageB=dict(epochs=30,patience=8,samples_per_epoch=380,full_samples=190,tile_samples=190,tile_size=1920,sampler='delivered RR: one full per parent +190 uniform-parent/uniform-tile draws;928 original valid tiles; no V2 weighting/jitter',initialization='complete B0 eight-class head + lastA backbone/neck; exclude entire Detect module from transfer',selection='max common deployment-profile AP50-95 cap500; earliest epoch on tie'),
        transfer='semantic graph module index and type/name audit; copy no Detect tensors, including regression branch',
        calibration=dict(fit='per-class maximum F1 on frozen40image validation',grid=[.25,.35,.5,.7,1.,1.4,2.,3.,4.],clip=[.001,1.],eligible='FP/image<=63.95 AND micro precision>=.40249',selection='max micro recall, tie higher precision then multiplier; no eligible=>FAIL_GATE'),
        gates=dict(FP_max=63.95,precision_min=.40249,recall_gain_min=.02,small_gain_min=.02,acne_macro_gain_min=.02,AP_drop_max=.005,F1_drop_max=.01,group_drop_max=.02,A1_C0_acne_gain_min=.01),
        confirmation=dict(seeds=[42,43,44],run_both_arms=True,enabled='seed42 candidate passes every B0 gate',stability='candidate passes>=2/3 including42; for data value meanA1-C0 acne>=.01 and positive>=2/3',deploy_seed=42),
        bootstrap=dict(repeats=2000,seed=2026,unit='inferred source group; image if unavailable',validation_optimism=True),
        budget=dict(GPU_hours=24,new_GiB=15,reserve_GiB=10,pilot_epochs_per_stage=2,main_pair_seed42=True,conditional_confirmation=True,memi='DEFERRED_ONTOLOGY_MISMATCH'),
        pilot='Two epochs per stage C0 seed42; full scheduler horizon; stageA epoch-boundary interrupt/resume; finite AMP loss and transfer checks. No quality-based hyperparameter tuning.',
        head_branches='Train existing E2ELoss both one2many/one2one; inference frozenone2one',no_active_serving_change=True,no_test_tuning=True)
    write_json(CONFIG/'protocol.json',cfg)
    for stage,names in [('A',['acne_untyped']),('B',LABELS)]:
        write_json(CONFIG/f'data_{stage}.yaml',dict(path=str(DATA),train=str(DATA/'yolo/images/train'),val=str(DATA/'yolo/images/val'),nc=len(names),names=dict(enumerate(names))))
    write_json(REPORT/'protocol_lock.json',dict(at=now(),sha256=sha(CONFIG/'protocol.json'),before_candidate_training=True,allowed_technical_adjustment='Only common microbatch/accumulation after OOM; record before full paired runs; no metric tuning'))
    task(4,'DONE','A1_stageA.jsonl; acne04_geometry.json; visual_qa.json')
    task(6,'DONE','131pairs verified; group split; mask/box QA; train deferred by explicit ontology condition')
    task(8,'DONE','configs/skin_multicondition_v3/protocol.json; protocol_lock.json')
    task(15,'DEFERRED','visual_qa.json: MEMI region masks do not establish consistent per-lesion box equivalence; plan section7.3')
    print('V3 PROTOCOL LOCKED',flush=True)

if __name__=='__main__':main()
