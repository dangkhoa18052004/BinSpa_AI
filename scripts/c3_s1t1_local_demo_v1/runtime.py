"""GPU runtime: frozen native decoders, routing, full-NMS S1 and full-fit T1.

CPU search/evaluation modules must never be imported here: some deliberately
disable CUDA or checkpoint loading in their own CPU-only processes.
"""
import atexit
import gc
import os
import subprocess
import threading
import numpy as np
import psutil
import torch
from .common import *
from scripts.c3_s1t1_seed_stability_v1.adapter import Adapter
from scripts.c3_s1t1_seed_stability_v1.engine import seed as set_seed
from scripts.nb2_rfdetr_context_v1.infer_01 import Predictor as HistoricalPredictor
from scripts.post_pilot_inference_audit_v1.engine import PassPredictor,flatten,merge_trace,record
from scripts.c3_inference_policy_v1.selector import source_budget

class GPUInUse(RuntimeError):pass

class RFDetector(HistoricalPredictor):
    def __init__(self,s,entry):
        set_seed(s);self.adapter=Adapter(read_json(ROOT/entry['recipe'])['recipe'],s)
        self.model=self.adapter.build(False).cuda().eval();set_seed(s)
        ck=torch.load(ROOT/entry['checkpoint'],map_location='cpu',weights_only=False)
        assert ck['seed']==s and ck['epoch']==60 and ck['weights_kind']=='EMA'
        self.model.load_state_dict(ck['model'],strict=True)

def select(main,b0,width,height,image_id=0):
    # raw_index assignment is before routing, matching frozen research traces.
    aa=[dict(p,source='NB2',raw_index=i) for i,p in enumerate(main)]
    bb=[dict(p,source='B0',raw_index=i) for i,p in enumerate(b0)]
    routed=[p for p in aa if p['class_id']!=4]+[p for p in bb if p['class_id']==4]
    keep,unused_cap,unused_top=merge_trace(routed)
    chosen,metadata=source_budget(routed,keep,1)
    result=record(image_id,width,height,routed,chosen)
    assert len(result['predictions'])<=500
    assert all((p['source']=='B0')==(p['class_id']==4) for p in result['predictions'])
    metadata.update(raw_NB2=len(main),raw_B0=len(b0),routed=len(routed),post_NMS=len(keep),selected=len(chosen))
    return result,metadata

class Engine:
    def __init__(self,bundle_path=CF/'bundle.json'):
        self.bundle_path=Path(bundle_path);self.bundle=read_json(bundle_path);self.bundle_sha256=sha(bundle_path)
        b=self.bundle;assert b['research_only'] and b['labels']==LABELS and set(b['models'])=={'2026','43','44'}
        assert b['inference']['routing']=={'NB2':[0,1,2,3,5,6,7],'B0':[4]}
        assert (b['inference']['quota_B0'],b['inference']['quota_NB2'],b['inference']['output_cap'])==(63,437,500)
        assert b['inference']['prequota_shared_cap'] is None and b['threshold_policy']['profile']=='FULL_VAL40_T1_NEW_IMAGE_RESEARCH'
        assert b['threshold_policy']['upload_time_fit'] is False
        assert sha(ROOT/b['B0']['checkpoint'])==b['B0']['checkpoint_sha256']==B0_SHA
        for entry in b['models'].values():
            assert len(entry['thresholds'])==8 and all(np.isfinite(entry['thresholds']))
            assert entry['fit_images']==40 and entry['held_images']==0 and entry['fit_feasible']
            assert entry['thresholds'][4]==b['threshold_policy']['fixed_nodule_threshold']
            assert sha(ROOT/entry['checkpoint'])==entry['checkpoint_sha256']
            assert sha(ROOT/entry['threshold_source'])==entry['threshold_source_sha256']
        for p,h in b['frozen_source_hashes'].items():assert sha(ROOT/p)==h,p
        self.lock=threading.RLock();self.rf=None;self.bo=None;self.loaded_seed=None;self.owner=None
        atexit.register(self.close)

    def acquire(self):
        if self.owner:return
        UF.mkdir(parents=True,exist_ok=True);p=UF/'gpu_owner.json'
        if p.exists():
            old=read_json(p)
            try:live=psutil.pid_exists(old['pid']) and abs(psutil.Process(old['pid']).create_time()-old['process_created'])<.1
            except psutil.NoSuchProcess:live=False
            if live:raise GPUInUse('Một demo C3 khác đang giữ GPU. Dùng phiên đang chạy hoặc dừng phiên đó trước.')
            p.rename(UF/f'gpu_owner_stale_{time.time_ns()}.json')
        legacy=ROOT/'runs/skin_multicondition_v1/gpu.lock'
        if legacy.exists():
            old=read_json(legacy)
            try:live=psutil.pid_exists(old['pid']) and abs(psutil.Process(old['pid']).create_time()-old['process_created'])<.1
            except psutil.NoSuchProcess:live=False
            if live:raise GPUInUse('GPU đang được một pipeline nghiên cứu khác sử dụng.')
        query=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True)
        background=[]
        for line in query.splitlines():
            if line.strip():
                try:pid=int(line.split(',')[0])
                except ValueError:raise GPUInUse('Không xác minh được trạng thái GPU.')
                if pid==os.getpid():continue
                try:name=psutil.Process(pid).name().lower()
                except psutil.NoSuchProcess:continue
                except psutil.AccessDenied:name=line.split(',',1)[1].strip().replace('\\','/').rsplit('/',1)[-1].lower()
                # Windows WDDM includes desktop composition / OBS as C+G in this
                # query. They are not competing AI jobs; retain and report them.
                if name in {'obs64.exe','obs-browser-page.exe','dwm.exe'}:
                    background.append(dict(pid=pid,name=name));continue
                raise GPUInUse('GPU đang được một tiến trình tính toán khác sử dụng. Hãy thử lại khi job đó kết thúc.')
        self.background_GPU_processes=background
        self.owner=dict(pid=os.getpid(),process_created=psutil.Process().create_time(),at=now(),task=VERSION)
        try:
            with p.open('x',encoding='utf8') as f:json.dump(self.owner,f)
        except FileExistsError:
            self.owner=None;raise GPUInUse('GPU vừa được phiên demo khác giữ.')

    def close(self):
        with self.lock:
            self.rf=None;self.bo=None;self.loaded_seed=None
            p=UF/'gpu_owner.json'
            if self.owner and p.exists() and read_json(p)==self.owner:p.unlink()
            self.owner=None

    def load(self,s):
        if s not in SEEDS:raise ValueError('Seed không hợp lệ.')
        if self.loaded_seed==s and self.rf is not None:return 0.
        self.acquire();t=time.perf_counter()
        if not torch.cuda.is_available():raise RuntimeError('Demo cần GPU CUDA trong môi trường RF-DETR đã cài.')
        if self.bo is None:self.bo=PassPredictor(ROOT/self.bundle['B0']['checkpoint'])
        self.rf=None;gc.collect();torch.cuda.empty_cache()
        self.rf=RFDetector(s,self.bundle['models'][str(s)]);self.loaded_seed=s
        torch.cuda.synchronize();return (time.perf_counter()-t)*1000

    @torch.inference_mode()
    def analyze(self,image,s=2026,image_id=0,trace=False):
        with self.lock:
            load_ms=self.load(s);set_seed(s)
            torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
            h,w=image.shape[:2]
            main_passes=self.rf.passes(image,image_id)
            # B0 always runs online, not from frozen validation raw cache.
            b0_passes,events,grid=self.bo.predict_image(image,image_id,include_detail=False)
            selector_record,metadata=select(flatten(main_passes),flatten(b0_passes),w,h,image_id)
            entry=self.bundle['models'][str(s)];theta=entry['thresholds'];predictions=[]
            for i,p in enumerate(selector_record['predictions']):
                k=p['class_id']
                if p['detector_score']>=theta[k]:
                    predictions.append(dict(bbox_xyxy=p['bbox_xyxy'],class_id=k,label=LABELS[k],label_vi=VI[k],
                        score=p['detector_score'],source=p['source'],threshold=theta[k],tile_id=p['tile_id'],selector_index=i))
            torch.cuda.synchronize();inference_ms=(time.perf_counter()-start)*1000
            result=dict(status='processed' if predictions else 'no_predictions_above_threshold',research_only=True,statement=STATEMENT,
                seed=s,model=entry['name'],model_sha256=entry['checkpoint_sha256'],bundle_sha256=self.bundle_sha256,
                threshold_profile=entry['threshold_profile'],thresholds=theta,threshold_fit_images=40,threshold_held_images=0,
                threshold_note='T1 fit toàn VAL40 cho ảnh mới; không dùng ngưỡng held-fold. Chưa xác nhận độc lập.',
                image_size=[w,h],predictions=predictions,counts={LABELS[k]:sum(p['class_id']==k for p in predictions) for k in range(8)},
                selector=metadata,passes=dict(NB2=len(main_passes),B0=len(b0_passes)),
                timing=dict(model_load_ms=load_ms,inference_ms=inference_ms),
                VRAM=dict(peak_reserved_bytes=torch.cuda.max_memory_reserved(),peak_allocated_bytes=torch.cuda.max_memory_allocated()),
                warnings=['Ứng dụng đồ họa nền có thể ảnh hưởng thời gian đo.'] if getattr(self,'background_GPU_processes',[]) else [])
            if trace:result['_trace']=dict(selector_record=selector_record,NB2=flatten(main_passes),B0=flatten(b0_passes),B0_decode_events=events)
            return result

    def metadata(self):
        return dict(research_only=True,statement=STATEMENT,bundle_sha256=self.bundle_sha256,loaded_seed=self.loaded_seed,
            threshold_profile='FULL_VAL40_T1_NEW_IMAGE_RESEARCH',threshold_fit_images=40,independent_confirmation=False,
            models=[{k:e[k] for k in ['seed','name','checkpoint_sha256','threshold_profile','fit_images','held_images']} for e in self.bundle['models'].values()],
            labels=[dict(id=k,label=LABELS[k],label_vi=VI[k]) for k in range(8)])
