"""Read-only batch1 latency and save/load parity checks on a completed pilot's val set."""
import argparse
import time
import numpy as np
import torch
from PIL import Image, ImageOps
from .adapters.yolo import YoloAdapter
from .common import DATA, REPORT, RUNS, read_json, write_json, sha, now, gpu_lock
from .evaluation.evaluator import validate_predictions


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-id',required=True)
    args=p.parse_args()
    run=RUNS/args.run_id
    manifest=read_json(run/'run_manifest.json')
    assert manifest['status']=='COMPLETE'
    weights=run/'weights/best.pt'
    coco=read_json(DATA/'coco/val.json')
    images=coco['images']
    with gpu_lock(args.run_id+'_latency'):
        adapter=YoloAdapter(weights)
        # Explicit decode -> RGB PIL -> predictor. Same inference policy; includes file IO/decode in E2E.
        def inference(item):
            with Image.open(DATA/item['file_name']) as im:
                source=ImageOps.exif_transpose(im).convert('RGB')
            return adapter.model.predict(source,device='0',imgsz=1280,conf=.001,max_det=500,nms=False,
                                         rect=True,half=True,batch=1,verbose=False)[0]
        for i in range(5):inference(images[i])
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        end_to_end,forward,shapes=[],[],[]
        start=[]
        def before(module,inputs):
            torch.cuda.synchronize()
            shapes.append(list(inputs[0].shape))
            start.append(time.perf_counter())
        def after(module,inputs,output):
            torch.cuda.synchronize()
            forward.append((time.perf_counter()-start.pop())*1000)
        native=adapter.model.predictor.model.model
        h1=native.register_forward_pre_hook(before)
        h2=native.register_forward_hook(after)
        for repeat in range(3):
            for item in images:
                torch.cuda.synchronize();t0=time.perf_counter()
                inference(item)
                torch.cuda.synchronize()
                end_to_end.append((time.perf_counter()-t0)*1000)
        h1.remove();h2.remove()
        # Same checkpoint loaded again in a separate adapter must give identical predictions.
        pairs=[(i['id'],DATA/i['file_name']) for i in images[:3]]
        a=adapter.predict(pairs)
        reloaded=YoloAdapter(weights)
        b=reloaded.predict(pairs)
        max_delta=0.
        for x,y in zip(a,b):
            assert len(x['predictions'])==len(y['predictions'])
            for xp,yp in zip(x['predictions'],y['predictions']):
                assert xp['class_id']==yp['class_id']
                max_delta=max(max_delta,float(np.max(np.abs(np.array(xp['bbox_xyxy'])-yp['bbox_xyxy']))),
                              abs(xp['detector_score']-yp['detector_score']))
        assert max_delta<1e-5
        stat=lambda v:dict(p50_ms=float(np.percentile(v,50)),p95_ms=float(np.percentile(v,95)),n=len(v))
        report=dict(at=now(),run_id=args.run_id,checkpoint_sha256=sha(weights),split='val',images=40,repeats=3,warmup=5,
            device=torch.cuda.get_device_name(0),dtype='fp16',batch=1,model_only=stat(forward),end_to_end=stat(end_to_end),
            input_shapes=sorted(set(tuple(s) for s in shapes)),
            peak_allocated_gb=torch.cuda.max_memory_allocated()/1024**3,
            peak_reserved_gb=torch.cuda.max_memory_reserved()/1024**3,
            save_load_parity=dict(images=3,max_numeric_delta=max_delta,passed=True),
            notes='E2E includes local disk read, PIL EXIF/RGB, preprocess, forward, postprocess; excludes HTTP/UI. CUDA synchronized. Two adapters remain loaded for parity peak.')
        write_json(REPORT/'pilot/latency.json',report)
        print(report)


if __name__=='__main__':main()
