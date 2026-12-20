"""Bounded I0-I3 profiles, explicit head mode/NMS caps and common evaluation."""
import gc
import time
from collections import Counter
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect.predict import DetectionPredictor
from ultralytics.utils import nms,ops
from .common import *
from scripts.skin_multicondition_v1.adapters.records import canonical_record
from scripts.skin_multicondition_v1.recall_recovery import read_bgr,tile_windows,to_parent,merge_predictions,capped,choose_point,operating,coverage
from scripts.skin_multicondition_v1.error_analysis import classify_errors
from scripts.skin_multicondition_v1.evaluation.evaluator import coco_metrics,validate_predictions


class AuditedPredictor(DetectionPredictor):
    def postprocess(self,preds,img,orig_imgs,**kwargs):
        raw=preds[0] if isinstance(preds,(tuple,list)) else preds
        e2e=bool(getattr(self.model,'end2end',False))
        self.last_audit=dict(end2end=e2e,raw_shape=list(raw.shape),pre_NMS_cap=100000)
        if not e2e:
            assert raw.shape[-1]<100000,'Pre-NMS candidates would be truncated'
            self.last_audit['above_floor']=int((raw[:,4:].amax(1)>.001).sum())
        filtered=nms.non_max_suppression(preds,self.args.conf,.7,self.args.classes,False,max_det=self.args.max_det,
            nc=0,max_time_img=60.,max_nms=100000,max_wh=7680,end2end=e2e)
        if not isinstance(orig_imgs,list):orig_imgs=ops.convert_torch2numpy_batch(orig_imgs)
        return self.construct_results(filtered,img,orig_imgs)


class Predictor:
    def __init__(self,weights,profile):
        self.profile=profile;self.model=YOLO(str(weights));assert list(self.model.names.values())==LABELS
        self.model.model.set_head_attr(max_det=profile['cap'])
        self.parameters=sum(p.numel() for p in self.model.model.parameters())

    def raw_predict(self,img,image_id=0):
        h,w=img.shape[:2];p=self.profile
        windows=[(0,0,w,h)]+(tile_windows(w,h,p['tile']) if p['tile'] else [])
        preds=[];traces=[]
        for tid,(x0,y0,x1,y1) in enumerate(windows):
            r=self.model.predict(img[y0:y1,x0:x1],predictor=AuditedPredictor,imgsz=p['imgsz'],conf=.001,max_det=p['cap'],
                nms=p['head']=='one2many',iou=.7,agnostic_nms=False,rect=True,half=True,device='0',batch=1,verbose=False)[0]
            audit=dict(self.model.predictor.last_audit)
            assert audit['end2end']==(p['head']=='one2one'),'Wrong detection head selected'
            rec=canonical_record(image_id,[x1-x0,y1-y0],r.boxes.xyxy.cpu().tolist(),r.boxes.conf.cpu().tolist(),r.boxes.cls.cpu().tolist())
            preds.extend(dict(q,bbox_xyxy=to_parent(q['bbox_xyxy'],(x0,y0),(w,h)),tile_id=tid) for q in rec['predictions'])
            traces.append(dict(tile_id=tid,window=[x0,y0,x1,y1],count=len(rec['predictions']),**audit))
        before=len(preds)
        if p['tile']:preds,_=merge_predictions(preds,p['cap'])
        return dict(image_id=image_id,image_size=[w,h],predictions=sorted(preds,key=lambda q:-q['detector_score'])[:500]),dict(passes=traces,before_merge=before,after_merge=len(preds))

    def predict(self,im):return self.raw_predict(read_bgr(DATA/im['file_name']),im['id'])


def metrics(records,base,baseline=False):
    coco=read_json(DATA/'coco/val.json')
    point,grid=(dict(base['point']),[]) if baseline else choose_point(coco,records,base['FP_budget'])
    ap=coco_metrics(coco,validate_predictions(coco,records,500),500)
    result=dict(point=point,grid=grid,AP500=ap,proposal=coverage(coco,records),keep=False)
    if point:
        gt,fp=classify_errors(coco,records,point['thresholds'])
        result.update(GT_errors=dict(Counter(g['kind'] for g in gt)),FP_errors=dict(Counter(p['kind'] for p in fp)),
            total_FN=point['counts']['GT']-point['counts']['TP'],no_kept_box_IoU01=sum(g['kind']=='missed' for g in gt),
            size_recall={s:sum(g['kind']=='TP' for g in gt if g['size']==s)/sum(g['size']==s for g in gt) for s in sorted({g['size'] for g in gt})},
            per_image={str(im['id']):dict(GT=sum(g['image_id']==im['id'] for g in gt),TP=sum(g['image_id']==im['id'] and g['kind']=='TP' for g in gt)) for im in coco['images']})
        point['macro_precision']=float(np.mean([c['precision'] for c in point['per_class'].values()]))
        point['micro_F1']=2*point['counts']['TP']/(2*point['counts']['TP']+point['counts']['FP']+result['total_FN'])
        result['keep']=(point['micro_recall']>=base['point']['micro_recall']+.02 and ap['AP50_95']>=base['AP500']['AP50_95']-.005
            and point['macro_F1']>=base['point']['macro_F1']-.01 and all(point['group_recall'][g]>=base['point']['group_recall'][g]-.02 for g in GROUPS))
        result['recall_gain']=point['micro_recall']-base['point']['micro_recall']
        result['aspiration_met']=result['recall_gain']>=.05 and result['size_recall']['lt8px']>=base['size_recall']['lt8px']+.10
    return result


def measure(weights,profile,out,base,baseline=False):
    out.mkdir(parents=True,exist_ok=True);images=read_json(DATA/'coco/val.json')['images']
    torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();predictor=Predictor(weights,profile)
    for im in images[:5]:predictor.predict(im)
    records=[];traces=[];times=[]
    for rep in range(3):
        for im in images:
            torch.cuda.synchronize();start=time.perf_counter();r,t=predictor.predict(im);torch.cuda.synchronize()
            times.append((time.perf_counter()-start)*1000)
            if rep==0:records.append(r);traces.append(dict(image_id=im['id'],**t))
        print(now(),out.name,'repeat',rep+1,flush=True)
    extra=dict(latency_ms=dict(p50=float(np.percentile(times,50)),p95=float(np.percentile(times,95))),
        measurements=120,warmup=5,peak_reserved_gb=torch.cuda.max_memory_reserved()/1024**3,
        parameters=predictor.parameters,mean_passes=float(np.mean([len(t['passes']) for t in traces])))
    del predictor;gc.collect();torch.cuda.empty_cache()
    if baseline:
        expected=capped(read_jsonl(base['predictions']),500)
        for r,e in zip(records,expected):
            assert r['image_id']==e['image_id'] and len(r['predictions'])==len(e['predictions'])
            for a,b in zip(r['predictions'],e['predictions']):
                assert a['class_id']==b['class_id'] and abs(a['detector_score']-b['detector_score'])<1e-6
                assert np.allclose(a['bbox_xyxy'],b['bbox_xyxy'],atol=.001,rtol=0)
    jsonl(out/'predictions.jsonl',records);jsonl(out/'passes.jsonl',traces)
    report=dict(at=now(),status='COMPLETE',weights=str(weights),weights_sha256=sha(weights),profile=profile,
                predictions_sha256=sha(out/'predictions.jsonl'),**extra,**metrics(records,base,baseline))
    write_json(out/'metrics.json',report);return report


def main():
    storage_gate();protected_check();cfg=read_json(CONFIG/'inference_protocol.json')
    assert sha(CONFIG/'inference_protocol.json')==read_json(REPORT/'inference_protocol_lock.json')['config_sha256']
    base=read_json(REPORT/'baseline.json');eligible=read_json(REPORT/'head_audit.json')['one2many_eligible'];details={}
    task('V03','IN_PROGRESS','profiles/','I0-I3 inference; one GPU owner')
    with gpu_lock('skin_multicondition_v2_I0_I3'):
        for name,profile in cfg['profiles'].items():
            path=REPORT/'profiles'/name/'metrics.json'
            if path.exists():details[name]=read_json(path);continue
            if profile['head']=='one2many' and not eligible:
                write_json(path,dict(status='SKIPPED_WITH_REASON',reason='No verified trained one-to-many head'));continue
            details[name]=measure(cfg['weights'],profile,path.parent,base,name=='I0')
    table=[dict(profile=n,recall=d['point']['micro_recall'] if d['point'] else None,macro_F1=d['point']['macro_F1'] if d['point'] else None,
        AP500=d['AP500']['AP50_95'],FP_per_image=d['point']['FP_per_image'] if d['point'] else None,p95=d['latency_ms']['p95'],keep=d['keep']) for n,d in details.items() if d.get('status')=='COMPLETE']
    write_csv(REPORT/'inference_comparison.csv',table,list(table[0]))
    good=[(n,d) for n,d in details.items() if d.get('keep')]
    if good:
        best=max(d['point']['micro_recall'] for _,d in good)
        selected=min([(n,d) for n,d in good if d['point']['micro_recall']>=best-.01],key=lambda nd:(nd[1]['latency_ms']['p95'],nd[1]['mean_passes'],nd[1]['parameters']))[0]
    else:selected='I0'
    write_json(REPORT/'inference_selection.json',dict(at=now(),status='COMPLETE',selected=selected,profile=cfg['profiles'][selected],
        aspiration_met=details[selected].get('aspiration_met',False),training_needed=not details[selected].get('aspiration_met',False),
        outcome='IMPROVED_CANDIDATE' if good else 'NOT_IMPROVED',rule_sha256=sha(CONFIG/'inference_protocol.json')))
    task('V03','IN_PROGRESS','inference_comparison.csv; inference_selection.json','Actual-image and close-lesion QA before finalizing V03')
    print('V03 measured; selected',selected,flush=True)


if __name__=='__main__':main()
