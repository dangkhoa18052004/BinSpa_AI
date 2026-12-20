"""V05 lock the training/data rules after inference and train-only audit."""
import yaml
from .common import *


def main():
    storage_gate();protected_check()
    assert read_json(REPORT/'technical_qa.json')['status']=='PASS'
    selection=read_json(REPORT/'inference_selection.json');assert selection['status']=='COMPLETE'
    assert read_json(REPORT/'data_audit.json')['train_only']
    path=CONFIG/'protocol.yaml';assert not path.exists(),'Do not overwrite training protocol'
    b=read_json(BUNDLE)
    cfg=dict(at=now(),version='2.0',plan_sha256=sha(PLAN),inference_rule_sha256=sha(CONFIG/'inference_protocol.json'),
        weights=b['weights'],weights_sha256=b['weights_sha256'],validation_profile=selection['profile'],
        virtual_manifest=str(REPORT/'virtual_crops.jsonl'),virtual_manifest_sha256=sha(REPORT/'virtual_crops.jsonl'),
        source_data=str(DATA/'data.yaml'),train_annotations_sha256=sha(DATA/'coco/train.json'),
        val_annotations_sha256=sha(DATA/'coco/val.json'),dataset_manifest_sha256=sha(DATA/'manifest.jsonl'),
        augmentation=dict(yaml.safe_load((ROOT/'configs/skin_multicondition_v1/benchmark.yaml').read_text())['yolo_recipe_A']),
        optimizer='AdamW',lr=.00005,weight_decay=.0005,micro_batch=2,effective_batch=8,epochs=30,patience=8,pilot_epochs=2,
        recipes=dict(S=dict(full=190,tile1920=190,tile1280=0),M=dict(full=190,tile1920=95,tile1280=95)),
        sampler='parent uniform first; 95 uniform +95 weighted tile draws each epoch; weights[1,3] conditional within parent',
        weighting='1+2*mean((small + inverse_sqrt_class_frequency_normalized_to_max1 + OOF_FN_flag)/3)',
        tile_augmentation='RR colour/flip; scale=translate=0; no second geometric crop; source labels unchanged',
        crop_policy='Existing valid grid + up to8 priority target centers with8 jitter attempts each, side shifts +/-20%; reject entire crop if any visible target retained<50%',
        retention='best.pt and full-state last.pt only; save_period=-1; validation temporary deleted after use; no pixel cache',
        budget=dict(max_pilots=2,pilot_epochs=2,max_search=3,max_confirmation=2,max_full=5,max_new_GiB=10,reserve_GiB=10),
        capacity=dict(enabled_condition='S/M do not reach aspiration, no unresolved technical failure, local pilot fits',model='yolo26m.pt',lr=.0001,micro_batch=1,effective_batch=8,
                      pretraining='Official Ultralytics COCO pretrained; system comparison, not isolated capacity effect'),
        checkpoint_metric='shared COCO AP50-95 cap500 on frozen validation profile',final_seeds=[43,44],no_classifier_training=True,no_test_tuning=True)
    write_json(path,cfg)
    write_json(REPORT/'protocol_lock.json',dict(at=now(),protocol_sha256=sha(path),virtual_manifest_sha256=sha(REPORT/'virtual_crops.jsonl'),
        source_hashes={str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'scripts/skin_multicondition_v2').glob('*.py')},before_training=True))
    task('V05','DONE','protocol.yaml; protocol_lock.json','Pilot virtual crops and full-state resume')
    print('V05 locked',flush=True)


if __name__=='__main__':main()
