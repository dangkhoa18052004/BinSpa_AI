"""Check exact full-S1 parity on all frozen raw proposals, before thresholds."""
import numpy as np
import torch
from .common import *
from .runtime import select
from scripts.post_pilot_inference_audit_v1.engine import unpack

def main():
    torch.set_num_threads(4) # CPU research evaluator convention, no GPU job.
    assert not (RF/'selector_parity.json').exists()
    coco=read_json(DATA/'coco/val.json');rows=[]
    for s in SEEDS:
        expected={r['image_id']:r for r in read_jsonl(research_records(s))}
        for im in coco['images']:
            iid=im['id']
            with np.load(raw_dir(s)/f'{iid}.npz',allow_pickle=False) as z:main=unpack(z)
            with np.load(ROOT/f'runs/post_pilot_inference_audit_v1/P1/B0/{iid}.npz',allow_pickle=False) as z:b0=unpack(z)[:int(z['n0_pred'])]
            r,meta=select(main,b0,im['width'],im['height'],iid)
            assert r==expected[iid],(s,iid)
            assert meta['quota_B0']==63 and meta['quota_main']==437 and meta['bypasses_shared_cap2000']
            rows.append(dict(seed=s,image_id=iid,selected=len(r['predictions']),class_source_identity_order_box_score_exact=True))
    write_json(RF/'selector_parity.json',dict(at=now(),status='PASS_EXACT_ALL_PROPOSALS',images_per_seed=40,comparisons=len(rows),
        tests_full_prethreshold_output=True,selected_raw_identity_order_score_geometry_exact=True,uses_GT=False,
        calls_same_runtime_selector=True,validation_raw_for_test_only=True,heldfold_thresholds_used=False))
    print('FULL_PRETHRESHOLD_SELECTOR_PARITY_PASS',len(rows))

if __name__=='__main__':main()
