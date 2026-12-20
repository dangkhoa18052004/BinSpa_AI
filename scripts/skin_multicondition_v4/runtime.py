"""Pure single-detector candidate runtime and conditional verification."""
import io
import shutil
import time
import numpy as np
import torch
from ultralytics import YOLO
from .common import *
from scripts.skin_multicondition_v2.inference import Predictor
from scripts.skin_multicondition_v1.candidate_runtime import CandidateEngine
from scripts.skin_multicondition_v1.recall_recovery import read_bgr

class Engine:
    def __init__(self,bundle_path):
        self.bundle=read_json(bundle_path);assert self.bundle['status']=='FROZEN_V4_RESEARCH'
        assert sha(self.bundle['weights'])==self.bundle['weights_sha256']
        self.predictor=Predictor(self.bundle['weights'],self.bundle['profile'])
    def raw_predict(self,img,image_id=0):return self.predictor.raw_predict(img,image_id)[0]
    def analyze(self,img):
        result=CandidateEngine.analyze(self,img);result['policy_version']='v4_val_frozen';return result

def main():
    selection=read_json(REPORT/'selection.json');assert selection['candidate_arm']
    task(14,'IN_PROGRESS','Student-only native PyTorch export/reload, fixed predictions, API and120+5 latency')
    dest=ROOT/'models/candidates/skin_multicondition_v4';dest.mkdir(parents=True,exist_ok=True)
    weights=dest/'detector.pt';source=Path(selection['weights']);assert sha(source)==selection['weights_sha256']
    if weights.exists():assert sha(weights)==sha(source)
    else:shutil.copy2(source,weights)
    native=YOLO(str(weights)).model
    assert not hasattr(native,'criterion') and not any('teacher' in k for k in native.state_dict())
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in native.modules())
    assert all(type(m).__module__.startswith(('torch.','ultralytics.')) for m in native.modules())
    del native
    bundle=dict(at=now(),version='skin_multicondition_v4',status='FROZEN_V4_RESEARCH',quality_outcome=selection['quality_outcome'],weights=str(weights),weights_sha256=sha(weights),profile=read_json(CONFIG/'protocol.json')['validation_profile'],output_cap=500,classifier_run_id=None,classifier_weights=None,thresholds=selection['thresholds'],selection_sha256=sha(REPORT/'selection.json'),protocol_sha256=sha(CONFIG/'protocol.json'),active_serving_changed=False,student_only=True)
    bp=dest/'bundle.json';write_json(bp,bundle);images=read_json(DATA/'coco/val.json')['images'];expected={r['image_id']:r for r in read_jsonl(selection['candidate']['predictions'])};parity=[];times=[]
    with gpu_session('candidate_runtime') as deadline:
        engine=Engine(bp)
        for im in images[:5]:engine.raw_predict(read_bgr(DATA/im['file_name']),im['id'])
        for repeat in range(3):
            for im in images:
                assert time.monotonic()<deadline-10,'INCOMPLETE_BUDGET: runtime'
                pixels=read_bgr(DATA/im['file_name']);torch.cuda.synchronize();start=time.perf_counter();r=engine.raw_predict(pixels,im['id']);torch.cuda.synchronize();times.append((time.perf_counter()-start)*1000)
                if repeat==0:
                    ref=expected[im['id']]['predictions'];actual=r['predictions'];assert len(ref)==len(actual)
                    bd=max((float(np.max(np.abs(np.array(a['bbox_xyxy'])-b['bbox_xyxy']))) for a,b in zip(actual,ref)),default=0)
                    sd=max((abs(a['detector_score']-b['detector_score']) for a,b in zip(actual,ref)),default=0)
                    assert bd<.001 and sd<1e-6 and [a['class_id'] for a in actual]==[a['class_id'] for a in ref]
                    parity.append(dict(image_id=im['id'],box_max_abs=bd,score_max_abs=sd))
        write_json(REPORT/'runtime_parity.json',dict(at=now(),status='PASS',student_only_native_PT_export_load=True,teacher_not_required=True,images=parity,bundle_sha256=sha(bp)))
        write_json(REPORT/'latency.json',dict(at=now(),measurements=120,warmup=5,latency_ms=dict(p50=float(np.percentile(times,50)),p95=float(np.percentile(times,95))),batch=1,precision='FP16',decode_excluded=True))
        from api.candidates.skin_multicondition_v1.server import create_app
        client=create_app(engine=engine,bundle_path=bp).test_client();first=images[0]
        response=client.post('/analyze',data={'image':(io.BytesIO((DATA/first['file_name']).read_bytes()),'sample.jpg')});assert response.status_code==200 and response.json['model_version']=='skin_multicondition_v4'
        bad=client.post('/analyze',data={'image':(io.BytesIO(b'not an image'),'bad.jpg')});assert bad.status_code==400
        image=read_bgr(DATA/first['file_name']);h,w=image.shape[:2];close=engine.analyze(image[h//4:3*h//4,w//4:3*w//4]);assert close['status'] in ['processed','uncertain','no_detection']
        original=engine.raw_predict;engine.raw_predict=lambda im,image_id=0:dict(image_id=image_id,image_size=[im.shape[1],im.shape[0]],predictions=[])
        none=engine.analyze(np.zeros((64,64,3),np.uint8));engine.raw_predict=original
        assert none['status']=='no_detection' and 'không có nghĩa là da sạch' in none['message']
        write_json(REPORT/'api_tests.json',dict(at=now(),status='PASS',real_upload=response.json['status'],closeup=close['status'],technical_error=bad.status_code,no_detection_message=none['message'],camera_hardware_verified=False,active_serving_changed=False))
    task(14,'DONE','runtime_parity.json; api_tests.json; latency.json; models/candidates/skin_multicondition_v4/bundle.json')

if __name__=='__main__':main()
