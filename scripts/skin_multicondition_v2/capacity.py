"""Conditional local YOLO26m preflight; official pretrained weights, no new recipe search."""
import argparse
import torch
import ultralytics
from ultralytics.utils.downloads import attempt_download_asset
from .common import *


def main():
    p=argparse.ArgumentParser();p.add_argument('--data-recipe',choices=['S','M'],required=True);a=p.parse_args()
    result=dict(at=now(),data_recipe=a.data_recipe,status='SKIPPED_WITH_REASON',
        limitation='Official COCO initialization differs from v1 fine-tuned YOLO26s; this is a system comparison, not isolated architecture capacity')
    try:
        storage_gate()
        root=ROOT/'.cache/skin_multicondition_v2/pretrained';root.mkdir(parents=True,exist_ok=True)
        path=root/'yolo26m.pt';asset=attempt_download_asset(str(path),repo='ultralytics/assets',release='v8.4.0')
        assert Path(asset).resolve()==path.resolve()
        ckpt=torch.load(path,map_location='cpu',weights_only=False);model=ckpt.get('ema') or ckpt['model']
        assert len(model.names)==80 and getattr(model.model[-1],'one2one_cv2',None) is not None
        assert all(torch.isfinite(p).all() for p in model.parameters())
        result.update(status='READY',weights=str(path),weights_sha256=sha(path),bytes=path.stat().st_size,
            source='https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26m.pt',framework=ultralytics.__version__,
            original_classes=80,checkpoint_version=ckpt.get('version'),checkpoint_date=ckpt.get('date'),parameters=sum(p.numel() for p in model.parameters()),
            input=1280,micro_batch=1,effective_batch=8,pilot_epochs=2,training_epochs=30,patience=8,lr=.0001)
    except Exception as exc:result.update(reason='Local capacity preflight/download unavailable; no cloud or dependency update',error=str(exc))
    write_json(REPORT/'capacity_trial.json',result);print('Capacity',result['status'],flush=True)


if __name__=='__main__':main()
