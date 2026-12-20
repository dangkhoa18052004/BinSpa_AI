"""Replay saved pilot checkpoint with the SAME native validation padding profile.

Ultralytics val (rect pad .5) differs from predict (minimal stride padding).
Both results are retained and named; do not substitute predict AP for checkpoint-selection AP.
"""
import argparse
from .common import DATA, REPORT, RUNS, read_json, write_json, jsonl, sha, now, gpu_lock
from .adapters.yolo import CommonValidator
from .evaluation.evaluator import evaluate


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-id',required=True)
    a=p.parse_args()
    run=RUNS/a.run_id
    assert read_json(run/'run_manifest.json')['status']=='COMPLETE'
    out=run/'validation_replay_rect'
    if out.exists():raise RuntimeError('Replay already exists; preserve artifact')
    with gpu_lock(a.run_id+'_val_replay'):
        validator=CommonValidator(save_dir=out,args=dict(model=str(run/'weights/best.pt'),data=str(DATA/'data.yaml'),
                    imgsz=1280,batch=1,device='0',conf=.001,max_det=500,nms=False,quantize=16,
                    workers=0,plots=False,save_json=False,verbose=False,split='val',rect=True))
        validator()
        records=validator.records
        jsonl(out/'predictions.jsonl',records)
        metrics=evaluate(read_json(DATA/'coco/val.json'),records)
        write_json(out/'metrics.json',metrics)
        write_json(REPORT/'pilot/validation_replay.json',dict(at=now(),run_id=a.run_id,artifact_dir=str(out),
            checkpoint_sha256=sha(run/'weights/best.pt'),AP_primary=metrics['AP_primary'],AP50=metrics['dense']['AP50'],
            input_shapes=sorted(validator.input_shapes),predictions_sha256=sha(out/'predictions.jsonl'),
            coordinate_system='original image pixels',profile='native validation rect pad .5; resized long side1280 then extra stride padding',
            rejected=sum(len(r.get('rejected_predictions',[])) for r in records),
            reason='Saved fp16/fused weights may differ numerically from in-training fp32 EMA with autocast; predict uses another padding profile.'))
        print(metrics['AP_primary'])


if __name__=='__main__':main()
