"""RF-DETR FP32 native proposals, P0 source geometry, fixed two-detector routing.

Keeps query logits/boxes and native top-k indices, pass proposals and all merge
indices. B0 raw cache is reused; system latency is measured with online B0.
"""
import gc
import math
import numpy as np
import torch
import torch.nn.functional as F
from .common import *
from .adapter import Adapter
from .engine import seed
from .main_01 import verify_lock,used_before_main
from scripts.nb1_parent_context_v1.data import resize_view
from scripts.post_pilot_inference_audit_v1.grid import p0_windows
from scripts.post_pilot_inference_audit_v1.engine import merge_trace,record,pack,PassPredictor,flatten
from scripts.c2_ft2_b0_routing_v1.route import b0_raw,ft2_raw,routed,strip
from scripts.skin_multicondition_v1.recall_recovery import read_bgr,to_parent
from scripts.skin_multicondition_v1.adapters.records import canonical_record

OUT=RF/'continuation_01'
RUN=UF/'continuation_01'

class Predictor:
    def __init__(self):
        seed();self.adapter=Adapter(read_json(CF/'effective_config.json')['recipe'])
        self.model=self.adapter.build(False).cuda().eval();seed()
        ck=torch.load(RUN/'train/final_EMA.pt',map_location='cpu',weights_only=False)
        assert ck['epoch']==60 and ck['weights_kind']=='EMA'
        self.model.load_state_dict(ck['model'],strict=True)

    @torch.no_grad()
    def passes(self,image,iid,save=None):
        h,w=image.shape[:2];passes=[];raw={}
        for tid,window in enumerate(p0_windows(w,h)):
            small,(sx,sy)=resize_view(image,window)
            ih,iw=small.shape[:2];H,W=math.ceil(ih/32)*32,math.ceil(iw/32)*32
            x=torch.from_numpy(np.ascontiguousarray(small[:,:,::-1].transpose(2,0,1))).cuda().float()/255
            padded=F.pad(x,(0,W-iw,0,H-ih),value=114/255)[None]
            out=self.model(self.adapter._samples(padded))
            logits=out['pred_logits'];boxes=out['pred_boxes']
            clean=dict(pred_logits=logits[...,:8],pred_boxes=boxes)
            native=self.adapter.postprocess(clean,torch.tensor([[H,W]],device='cuda'))[0]
            _,_,query=self.adapter.postprocess._select_topk(clean['pred_logits'])
            bb=native['boxes'].float().cpu().numpy();bb[:,[0,2]]/=sx;bb[:,[1,3]]/=sy
            cropw,croph=window[2]-window[0],window[3]-window[1]
            bb[:,[0,2]]=bb[:,[0,2]].clip(0,cropw);bb[:,[1,3]]=bb[:,[1,3]].clip(0,croph)
            scores=native['scores'].float().cpu().tolist();labels=native['labels'].cpu().tolist()
            cr=canonical_record(iid,[cropw,croph],bb.tolist(),scores,labels)
            preds=[dict(p,bbox_xyxy=to_parent(p['bbox_xyxy'],window[:2],(w,h)),tile_id=tid,source='NB2') for p in cr['predictions'] if p['detector_score']>=.001]
            passes.append(dict(tile_id=tid,window=list(window),view='full' if tid==0 else 'tile1920',predictions=preds,
                native_topk=len(scores),rejected=len(cr['rejected_predictions']),input_shape=[1,3,H,W],scale=[sx,sy]))
            if save:
                raw[f'logits_{tid}']=logits[0].float().cpu().numpy()
                raw[f'normalized_boxes_{tid}']=boxes[0].float().cpu().numpy()
                raw[f'native_query_{tid}']=query[0].cpu().numpy()
                raw[f'native_class_{tid}']=native['labels'].cpu().numpy()
                raw[f'native_score_{tid}']=native['scores'].float().cpu().numpy()
                raw[f'input_shape_{tid}']=np.array([H,W,ih,iw],np.int32)
        if save:
            save.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(save,**pack(passes),**raw)
        return passes

def combine(main,b0,iid,w,h):
    selected=[p for p in main if p['class_id'] in PRIMARY]+[p for p in b0 if p['class_id'] in B0_CLASSES]
    keep,cap,top=merge_trace(selected)
    return record(iid,w,h,selected,top),dict(selected=selected,NMS=keep,cap2000=cap,top500=top)

def metrics_ms(values):
    return dict(p50=float(np.percentile(values,50)),p95=float(np.percentile(values,95)),mean=float(np.mean(values)),n=len(values))

def main():
    verify_lock();assert read_json(OUT/'training_summary.json')['status']=='COMPLETE'
    assert not (OUT/'inference_summary.json').exists(),'inference already completed'
    t=time.perf_counter();ct=time.process_time()
    elapsed_main=read_json(OUT/'training_summary.json')['total_main_seconds']
    remaining=21600-used_before_main()-elapsed_main
    coco=read_json(DATA/'coco/val.json');images=sorted(coco['images'],key=lambda x:x['id'])
    p=Predictor();records=[];systems=[];traces=[];lat=[]
    for im in images:
        assert time.perf_counter()-t<remaining-300,'INCOMPLETE_RESOURCE: inference budget'
        iid=im['id'];image=read_bgr(DATA/im['file_name']);h,w=image.shape[:2]
        torch.cuda.synchronize();it=time.perf_counter()
        passes=p.passes(image,iid,RUN/f'raw/NB2/{iid}.npz');preds=flatten(passes)
        keep,cap,top=merge_trace(preds);records.append(record(iid,w,h,preds,top))
        rec,tr=combine(preds,b0_raw(iid),iid,w,h);systems.append(rec)
        tr.update(image_id=iid,NB2_passes=[{k:v for k,v in ps.items() if k!='predictions'} for ps in passes],detector_NMS=keep,detector_cap2000=cap,detector_top500=top)
        traces.append(tr);torch.cuda.synchronize();lat.append((time.perf_counter()-it)*1000)
        print('INFERENCE',iid,'passes',len(passes),'raw',len(preds),'top',len(rec['predictions']),flush=True)
    jsonl(OUT/'predictions/NB2.jsonl',records);jsonl(OUT/'predictions/NB2-system.jsonl',systems)
    jsonl(OUT/'merge_trace.jsonl',traces)
    write_json(OUT/'inference_summary.json',dict(at=now(),status='PASS',images=len(records),raw_logits_and_proposals_saved=True,
        candidate_sha256=sha(RUN/'train/final_EMA.pt'),native_queries=300,native_topk=500,system_topk=500,system_detectors=2,
        detector_seconds_so_far=time.perf_counter()-t,FP32_no_TF32=True,B0_raw_cache_reused=True))
    # Actual two-detector latency (same image decode, online full+P0 passes for both).
    b0=PassPredictor(ROOT/'models/candidates/skin_multicondition_v1_rr1/detector.pt')
    times=[];peak0=torch.cuda.max_memory_reserved();torch.cuda.reset_peak_memory_stats()
    for j,im in enumerate(images[:5]+images):
        assert time.perf_counter()-t<remaining-120,'INCOMPLETE_RESOURCE: latency budget'
        torch.cuda.synchronize();st=time.perf_counter()
        image=read_bgr(DATA/im['file_name']);h,w=image.shape[:2]
        a=flatten(p.passes(image,im['id']));bp,_,_=b0.predict_image(image,im['id'],include_detail=False)
        rec,_=combine(a,flatten(bp),im['id'],w,h)
        torch.cuda.synchronize();ms=(time.perf_counter()-st)*1000
        if j>=5:times.append(ms)
    nb2_peak=torch.cuda.max_memory_reserved()
    # Release candidate before the separate C2 baseline benchmark; never3 detectors in a system.
    del p;gc.collect();torch.cuda.empty_cache()
    ft2=PassPredictor(ROOT/'runs/ft2_shifted_context_v1/train/final_EMA.pt')
    ctimes=[];torch.cuda.reset_peak_memory_stats()
    for j,im in enumerate(images[:5]+images):
        assert time.perf_counter()-t<remaining-30,'INCOMPLETE_RESOURCE: C2 latency budget'
        torch.cuda.synchronize();st=time.perf_counter()
        image=read_bgr(DATA/im['file_name']);h,w=image.shape[:2]
        ap,_,_=ft2.predict_image(image,im['id'],include_detail=False);bp,_,_=b0.predict_image(image,im['id'],include_detail=False)
        sel,keep,cap,top=routed(flatten(ap),flatten(bp));_rec=record(im['id'],w,h,sel,top)
        torch.cuda.synchronize();ms=(time.perf_counter()-st)*1000
        if j>=5:ctimes.append(ms)
    write_json(OUT/'latency.json',dict(at=now(),status='MEASURED',scope='40 val images,5 warmups per system,batch1,CUDA sync,decode+resize+both detectors+route/NMS/cap; thresholds not timed',
        NB2_system_ms=metrics_ms(times),C2_system_ms=metrics_ms(ctimes),NB2_system_measurements_ms=times,C2_system_measurements_ms=ctimes,
        NB2_peak_reserved_bytes=nb2_peak,C2_peak_reserved_bytes=torch.cuda.max_memory_reserved(),GPU_session_seconds=time.perf_counter()-t,
        CPU_process_seconds=time.process_time()-ct,precision=dict(NB2='FP32 no TF32',B0='FP16 fused one2one',FT2='FP16 fused one2one'),
        training_peak_not_inference=peak0,threshold_policy='fixed per-fold thresholds applied later on CPU',old_latency_reused=False))
    print('INFERENCE_COMPLETE',time.perf_counter()-t,flush=True)

if __name__=='__main__':main()
