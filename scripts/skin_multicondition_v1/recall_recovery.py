"""Plan v1.2 RR00-RR03: bounded validation-only inference experiments.

Separate artifacts and configuration; never modifies benchmark recipes or reads test.
python -m scripts.skin_multicondition_v1.recall_recovery --prepare
python -m scripts.skin_multicondition_v1.recall_recovery --infer
python -m scripts.skin_multicondition_v1.recall_recovery --analyze
"""
import argparse
import copy
import time
from collections import Counter, defaultdict

import cv2
import numpy as np
from PIL import Image, ImageOps

from .common import ROOT, CONFIG, DATA, REPORT, RUNS, LABELS, GROUPS, now, sha, read_json, read_jsonl, write_json, write_csv, jsonl, gpu_lock
from .evaluation.evaluator import iou, fit_thresholds, matched_events, coco_metrics, validate_predictions
from .error_analysis import gt_by_image, size_bin, classify_errors

RR=REPORT/'recall_recovery_v1'
CFG=CONFIG/'recall_recovery_v1.yaml'  # JSON is a YAML subset
GRID=[.25,.35,.5,.7,1.,1.4,2.,3.,4.]


def windows(length, size, overlap=.25):
    if length<=size: return [(0,length)]
    step=max(1,round(size*(1-overlap)))
    starts=list(range(0,length-size+1,step))
    if starts[-1]!=length-size: starts.append(length-size)
    return [(s,s+size) for s in starts]


def tile_windows(width,height,size):
    return [(x0,y0,x1,y1) for y0,y1 in windows(height,size) for x0,x1 in windows(width,size)
            if (x0,y0,x1,y1)!=(0,0,width,height)]


def to_parent(box, origin, size):
    x,y=origin; w,h=size
    return np.clip(np.asarray(box,float)+[x,y,x,y],[0,0,0,0],[w,h,w,h]).tolist()


def merge_predictions(preds,cap,threshold=.7):
    """Class-aware NMS after all passes reach the original image coordinates."""
    import torch
    from torchvision.ops import batched_nms
    if not preds: return [],0
    kept=batched_nms(torch.tensor([p['bbox_xyxy'] for p in preds],dtype=torch.float32),
                     torch.tensor([p['detector_score'] for p in preds],dtype=torch.float32),
                     torch.tensor([p['class_id'] for p in preds]),threshold).tolist()
    return [preds[i] for i in kept[:cap]],len(kept)


def capped(records,cap):
    return [dict(r,predictions=sorted(r['predictions'],key=lambda p:-p['detector_score'])[:cap]) for r in records]


def read_bgr(path):
    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert('RGB'))[:,:,::-1].copy()


def coverage(coco,records):
    gts=gt_by_image(coco); ims={i['id']:i for i in coco['images']}
    counts={str(t):Counter() for t in [.1,.3,.5,.75]}; den=Counter()
    for r in records:
        gt=gts[r['image_id']]; ps=sorted(r['predictions'],key=lambda p:-p['detector_score'])
        ov=iou([p['bbox_xyxy'] for p in ps],[g['box'] for g in gt])
        for j,g in enumerate(gt):
            keys=['all',LABELS[g['cls']],size_bin(g['box'],ims[r['image_id']])]
            den.update(keys)
            for t in counts:
                if len(ps) and ov[:,j].max()>=float(t): counts[t].update(keys)
        for t in counts:
            used=set()
            for row in ov:
                ids=[j for j,v in enumerate(row) if v>=float(t) and j not in used]
                if ids: used.add(max(ids,key=lambda j:row[j]))
            counts[t]['one_to_one']+=len(used)
    return dict(gt=dict(den),coverage={t:{k:count[k]/n for k,n in den.items()} for t,count in counts.items()},
                class_agnostic_one_to_one_recall={t:count['one_to_one']/den['all'] for t,count in counts.items()})


def operating(coco,records,thresholds):
    per={}; total=Counter()
    for k,name in enumerate(LABELS):
        ev,n,_=matched_events(coco,records,k,thresholds)
        tp=sum(v for _,v in ev); fp=len(ev)-tp
        per[name]=dict(TP=tp,FP=fp,FN=n-tp,GT=n,recall=tp/n if n else None,
                       precision=tp/(tp+fp) if tp+fp else 0.,F1=2*tp/(n+len(ev)) if n else None)
        total.update(TP=tp,FP=fp,GT=n)
    valid=lambda key,ids:float(np.mean([per[LABELS[k]][key] for k in ids if per[LABELS[k]][key] is not None]))
    return dict(thresholds=list(thresholds),per_class=per,micro_recall=total['TP']/total['GT'],
                precision=total['TP']/max(1,total['TP']+total['FP']),macro_recall=valid('recall',range(8)),
                macro_F1=valid('F1',range(8)),FP_per_image=total['FP']/len(coco['images']),
                group_recall={g:valid('recall',ids) for g,ids in GROUPS.items()},counts=dict(total))


def choose_point(coco,records,budget,baseline=False):
    th=fit_thresholds(coco,records,'val')
    rows=[dict(multiplier=f,**operating(coco,records,np.clip(np.array(th)*f,.001,1).tolist())) for f in ([1.] if baseline else GRID)]
    good=[r for r in rows if r['FP_per_image']<=budget+1e-10]
    return (max(good,key=lambda r:(r['micro_recall'],r['precision'],r['multiplier'])) if good else None),rows


def prepare():
    RR.mkdir(parents=True,exist_ok=True)
    if (RR/'protocol.json').exists():
        assert sha(CFG)==read_json(RR/'protocol.json')['config_sha256']
        print('RR protocol already locked'); return
    import yaml
    cfg=yaml.safe_load((CONFIG/'classifier_branch.yaml').read_text())
    rid=cfg['detector']['deploy_run_id']; run=RUNS/rid
    coco=read_json(DATA/'coco/val.json'); counts=Counter(a['image_id'] for a in coco['annotations'])
    ranked=[max(counts,key=counts.get),min(counts,key=counts.get)]
    for c in [6,7,1]:
        candidates=[a for a in coco['annotations'] if a['category_id']==c]
        ranked.append(max(candidates,key=lambda a:a['area'])['image_id'])
    qa=list(dict.fromkeys(ranked))
    for iid in sorted(counts,key=lambda i:(-counts[i],i)):
        if len(qa)>=5: break
        if iid not in qa: qa.append(iid)
    profiles={f'B{i}':dict(imgsz=s,tile=t,cap=c) for i,s,t,c in [(0,1280,None,500),(1,1280,None,1000),
              (2,1280,None,2000),(3,1600,None,'C*'),(4,2048,None,'C*'),(5,1280,1920,'C*'),(6,1280,1280,'C*')]}
    config=dict(version='1.2',at=now(),detector_run_id=rid,weights=str(run/'weights/best.pt'),profiles=profiles,
                score_floor=.001,overlap=.25,merge='class-aware NMS IoU 0.7 cross-pass; no per-pass extra NMS',
                threshold_grid=GRID,keep=dict(min_recall_gain=.02,max_AP500_drop=.005,max_macro_F1_drop=.01,max_group_recall_drop=.02),
                aspiration=dict(recall_gain=.05,small_recall_gain=.10),tie_recall=.01,bootstrap=dict(repeats=1000,seed=2026,unit='inferred group'),
                warmup=5,repeats=3,batch=1,half=True,rect=True,qa_image_ids=qa,
                fine_tune_budget=dict(pilots=2,pilot_epochs=2,recipes=2,seeds=[42,43,44],max_full_runs=4,epochs=30,patience=8),
                classifier_new_runs=0,test_read=False,plan_sha256=sha(ROOT/'docs/AGENT_EXECUTION_PLAN_SKIN_MULTICONDITION_V1.md'))
    write_json(CFG,config)
    native=run/f"val_epoch_{read_json(run/'run_manifest.json')['best_epoch']}.jsonl"
    records=read_jsonl(native)
    audit=dict(at=now(),source=str(native),sha256=sha(native),images=len(records),
               counts=[len(r['predictions']) for r in records],saturated_images=sum(len(r['predictions'])==500 for r in records),
               median_min_score=float(np.median([min(p['detector_score'] for p in r['predictions']) for r in records])),
               proposal=coverage(coco,records))
    write_json(RR/'native_cap_audit.json',audit)
    write_json(RR/'protocol.json',dict(config=config,config_sha256=sha(CFG),weights_sha256=sha(run/'weights/best.pt'),
               val_coco_sha256=sha(DATA/'coco/val.json'),manifest_sha256=sha(DATA/'manifest.jsonl'),
               source_files={str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'scripts/skin_multicondition_v1/recall_recovery.py',ROOT/'venv/Lib/site-packages/ultralytics/nn/modules/head.py']},
               rule_note='Post-P16 development rules, not original benchmark rules. Validation reused; not clinical criteria.'))
    (RR/'preflight.md').write_text('RR00: user plan v1.2 adopted. Original benchmark and P19 artifacts preserved.\n'
        'P20 depends on RR06. One GPU owner; classifier probability export may run during CPU preparation.\n'
        'Native head uses max_det in two-stage top-k; predictor also receives cap. No dependency changes.\n'
        'Images decoded with Pillow EXIF transpose -> RGB -> BGR; YOLO rect FP16 letterbox, bilinear resize, stride padding.\n'
        'No test inference. Config and source hashes recorded before RR inference results.\n',encoding='utf-8')
    print('RR00 protocol locked',qa,flush=True)


class Predictor:
    def __init__(self,weights,profile):
        from ultralytics import YOLO
        self.model=YOLO(str(weights)); self.profile=profile
        assert list(self.model.names.values())==LABELS
        self.model.model.set_head_attr(max_det=profile['cap'])
        self.shape=[]
        shape=self.shape
        # A bound self method captures YOLO's predictor lock during upstream deepcopy.
        # Capture only the shape list; never the owning Predictor/YOLO instance.
        def capture(module,args):
            if args and hasattr(args[0],'shape'): shape[:]=list(args[0].shape[-2:])
        self.model.model.register_forward_pre_hook(capture)

    def predict(self,im):
        from .adapters.records import canonical_record
        p=self.profile; img=read_bgr(DATA/im['file_name']); h,w=img.shape[:2]
        assert [w,h]==[im['width'],im['height']]
        tiles=[(0,0,w,h)]+(tile_windows(w,h,p['tile']) if p['tile'] else [])
        passes=[]; preds=[]
        for tid,(x0,y0,x1,y1) in enumerate(tiles):
            r=self.model.predict(img[y0:y1,x0:x1],imgsz=p['imgsz'],conf=.001,max_det=p['cap'],nms=False,rect=True,
                                 half=True,device='0',batch=1,verbose=False)[0]
            rec=canonical_record(im['id'],[x1-x0,y1-y0],r.boxes.xyxy.cpu().tolist(),r.boxes.conf.cpu().tolist(),r.boxes.cls.cpu().tolist())
            ps=[dict(q,bbox_xyxy=to_parent(q['bbox_xyxy'],(x0,y0),(w,h)),tile_id=tid) for q in rec['predictions']]
            gain=min(p['imgsz']/(y1-y0),p['imgsz']/(x1-x0))
            rw,rh=round((x1-x0)*gain),round((y1-y0)*gain)
            ih,iw=self.shape
            passes.append(dict(tile_id=tid,parent_image_id=im['id'],origin=[x0,y0],crop_xyxy=[x0,y0,x1,y1],
                input_hw=list(self.shape),scale=gain,padding_xy=[round((iw-rw)/2-.1),round((ih-rh)/2-.1)],
                head_cap=int(self.model.model.model[-1].max_det),raw_count=len(r.boxes),valid_count=len(ps),
                rejected=rec['rejected_predictions'],predictions=ps))
            preds.extend(ps)
        merged,after=(merge_predictions(preds,p['cap']) if p['tile'] else (preds,len(preds)))
        return dict(image_id=im['id'],image_size=[w,h],predictions=merged),dict(image_id=im['id'],passes=passes,
                    before_merge=len(preds),after_merge=after,after_global_cap=len(merged))


def infer():
    import torch
    cfg=read_json(CFG); protocol=read_json(RR/'protocol.json')
    assert sha(CFG)==protocol['config_sha256'] and sha(cfg['weights'])==protocol['weights_sha256']
    assert (REPORT/'aux_selection.json').exists(), 'P19 must finish before RR01'
    write_json(RR/'implementation_lock.json',dict(at=now(),config_sha256=sha(CFG),
               source_sha256=sha(ROOT/'scripts/skin_multicondition_v1/recall_recovery.py'),
               geometry_tests_sha256=sha(REPORT/'rr_core_tests.log'),
               merge_implementation='torchvision.ops.batched_nms CPU float32; class-aware IoU .7'))
    images=read_json(DATA/'coco/val.json')['images']; cstar=1000
    (RR/'profiles').mkdir(exist_ok=True); (RR/'predictions').mkdir(exist_ok=True)
    with gpu_lock('recall_recovery_B0_B6'):
        for name,p0 in cfg['profiles'].items():
            out=RR/'profiles'/f'{name}.json'
            if out.exists() and read_json(out)['status'] in ['COMPLETE','SKIPPED_WITH_REASON']:
                info=read_json(out)
                if name=='B2' and info['status']=='COMPLETE': cstar=2000
                continue
            if name=='B2' and not read_json(RR/'profiles/B1.json')['saturated_images']:
                write_json(out,dict(status='SKIPPED_WITH_REASON',reason='B1 never saturates cap 1000')); continue
            p=dict(p0,cap=cstar if p0['cap']=='C*' else p0['cap'])
            print(now(),name,'start',p,flush=True)
            try:
                torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
                predictor=Predictor(cfg['weights'],p)
                for im in images[:cfg['warmup']]: predictor.predict(im)
                recs=[]; traces=[]; times=[]
                for rep in range(cfg['repeats']):
                    for im in images:
                        torch.cuda.synchronize(); start=time.perf_counter()
                        rec,trace=predictor.predict(im)
                        torch.cuda.synchronize(); times.append((time.perf_counter()-start)*1000)
                        if rep==0: recs.append(rec); traces.append(trace)
                    print(now(),name,'repeat',rep+1,flush=True)
                validate_predictions(read_json(DATA/'coco/val.json'),recs,p['cap'])
                if name=='B0':
                    old={r['image_id']:r for r in read_jsonl(RUNS/cfg['detector_run_id']/'val_predictions_predict_profile.jsonl')}
                    differences=[]
                    for r in recs:
                        a=r['predictions']; b=old[r['image_id']]['predictions']
                        assert len(a)==len(b) and [q['class_id'] for q in a]==[q['class_id'] for q in b], 'B0 proposal order differs from P19'
                        differences.append(dict(image_id=r['image_id'],box_max_abs=float(np.max(np.abs(np.array([q['bbox_xyxy'] for q in a])-np.array([q['bbox_xyxy'] for q in b])))),
                                                score_max_abs=max(abs(x['detector_score']-y['detector_score']) for x,y in zip(a,b))))
                    write_json(RR/'B0_P19_parity.json',dict(images=differences,at=now()))
                    assert all(d['box_max_abs']<.01 and d['score_max_abs']<1e-4 for d in differences), 'B0 numerical parity failed'
                predpath=RR/'predictions'/f'{name}.jsonl'; jsonl(predpath,recs)
                jsonl(RR/'predictions'/f'{name}_passes.jsonl',traces)
                info=dict(status='COMPLETE',at=now(),profile=p,predictions_sha256=sha(predpath),config_sha256=sha(CFG),
                          saturated_images=sum(len(r['predictions'])==p['cap'] for r in recs),
                          latency_ms=dict(p50=float(np.percentile(times,50)),p95=float(np.percentile(times,95))),
                          warmup=5,repeats=3,measurements=len(times),batch=1,peak_reserved_gb=torch.cuda.max_memory_reserved()/1024**3,
                          mean_passes=float(np.mean([len(t['passes']) for t in traces])),decode='Pillow EXIF transpose -> RGB -> BGR')
                write_json(out,info)
                if name=='B2': cstar=2000
                # Break the hook reference cycle before the next model; retain only one GPU model.
                predictor.model.model._forward_pre_hooks.clear(); del predictor
                import gc
                gc.collect(); torch.cuda.empty_cache()
            except torch.cuda.OutOfMemoryError:
                write_json(out,dict(status='SKIPPED_WITH_REASON' if name=='B4' else 'FAILED',reason='CUDA OOM',at=now(),profile=p))
                if name!='B4': raise
                predictor.model.model._forward_pre_hooks.clear(); del predictor
                import gc
                gc.collect(); torch.cuda.empty_cache()
    print('RR inference complete',flush=True)


def analyze():
    coco=read_json(DATA/'coco/val.json'); cfg=read_json(CFG); summary=[]
    b0=read_jsonl(RR/'predictions/B0.jsonl')
    base=operating(coco,b0,fit_thresholds(coco,b0,'val')); budget=base['FP_per_image']
    baseap=coco_metrics(coco,validate_predictions(coco,b0,500),500)['AP50_95']
    for name in cfg['profiles']:
        path=RR/'profiles'/f'{name}.json'
        if not path.exists() or read_json(path)['status']!='COMPLETE': continue
        info=read_json(path); records=read_jsonl(RR/'predictions'/f'{name}.jsonl')
        assert sha(RR/'predictions'/f'{name}.jsonl')==info['predictions_sha256']
        ap500=coco_metrics(coco,validate_predictions(coco,capped(records,500),500),500)
        for cap in [c for c in [500,1000,2000] if c<=info['profile']['cap']]:
            rs=capped(records,cap)
            point,grid=choose_point(coco,rs,budget,baseline=name=='B0')
            ap=ap500 if cap==500 else coco_metrics(coco,validate_predictions(coco,rs,cap),cap)
            cov=coverage(coco,rs)
            detail=dict(profile=name,cap=cap,FP_budget=budget,point=point,grid=grid,AP500=ap500,AP_deploy=ap,proposal=cov,provenance=info)
            row=dict(profile=name,cap=cap,AP500=ap500['AP50_95'],AP_deploy=ap['AP50_95'],AP50=ap['AP50'],
                     p50_ms=info['latency_ms']['p50'],p95_ms=info['latency_ms']['p95'],mean_passes=info['mean_passes'],
                     peak_reserved_gb=info['peak_reserved_gb'],meets_keep_rule=False)
            if point:
                gain=point['micro_recall']-base['micro_recall']
                drop=max(base['group_recall'][g]-point['group_recall'][g] for g in GROUPS)
                good=gain>=.02 and ap500['AP50_95']>=baseap-.005 and point['macro_F1']>=base['macro_F1']-.01 and drop<=.02
                row.update(**{k:point[k] for k in ['micro_recall','macro_recall','precision','macro_F1','FP_per_image']},
                           recall_gain=gain,max_group_recall_drop=drop,meets_keep_rule=good)
                gt,fp=classify_errors(coco,rs,point['thresholds'])
                detail.update(gt_error_counts=dict(Counter(g['kind'] for g in gt)),fp_error_counts=dict(Counter(f['kind'] for f in fp)),
                              size_recall={s:sum(g['kind']=='TP' for g in gt if g['size']==s)/sum(g['size']==s for g in gt) for s in {g['size'] for g in gt}},
                              per_image={str(im['id']):dict(GT=sum(g['image_id']==im['id'] for g in gt),TP=sum(g['image_id']==im['id'] and g['kind']=='TP' for g in gt)) for im in coco['images']})
            detail['row']=row
            write_json(RR/'profiles'/f'{name}_cap{cap}_metrics.json',detail)
            summary.append(row); print(name,cap,row,flush=True)
    fields=list(dict.fromkeys(k for r in summary for k in r))
    write_csv(RR/'inference_comparison.csv',summary,fields)
    candidates=[r for r in summary if r['meets_keep_rule']]
    if candidates:
        top=max(r['micro_recall'] for r in candidates)
        chosen=min([r for r in candidates if top-r['micro_recall']<=.01],key=lambda r:(r['p95_ms'],r['mean_passes'],r['cap']))
    else: chosen=next(r for r in summary if r['profile']=='B0')
    write_json(RR/'inference_selection.json',dict(at=now(),selected=chosen,FP_budget=budget,
               quality_outcome='IMPROVED_CANDIDATE' if candidates else 'NOT_IMPROVED',
               fine_tune_decision='PENDING_RR03_QA',test_read=False))
    write_json(RR/'cap_audit.json',dict(at=now(),rows=[r for r in summary if r['profile'] in ['B0','B1','B2']],
               native_audit='native_cap_audit.json',head_implementation='set_head_attr(max_det) and predictor max_det both set; pass traces include actual head cap and output counts'))


if __name__=='__main__':
    p=argparse.ArgumentParser(); g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--prepare',action='store_true'); g.add_argument('--infer',action='store_true'); g.add_argument('--analyze',action='store_true')
    a=p.parse_args()
    if a.prepare: prepare()
    elif a.infer: infer()
    else: analyze()
