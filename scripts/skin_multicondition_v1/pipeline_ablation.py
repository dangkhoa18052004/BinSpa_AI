"""P19: whole-image val comparison, detector-only vs detector + each classifier (classifier_branch.yaml).

python -m scripts.skin_multicondition_v1.pipeline_ablation --probs <classifier_run_id> [...]   # GPU: classify every val detection
python -m scripts.skin_multicondition_v1.pipeline_ablation --compare <classifier_run_id> [...] # CPU: fusion, thresholds, keep rule
python -m scripts.skin_multicondition_v1.pipeline_ablation --latency <classifier_run_id>        # GPU: end-to-end latency
Detector proposals are fixed (deploy YOLO run, predict profile). Fusion: class=argmax p, score=sqrt(det*p).
Thresholds are refit on val for every pipeline incl. detector-only. Test is never read.
"""
import argparse
from contextlib import nullcontext
import csv
import time

import cv2
import numpy as np
import torch
import yaml

from .common import DATA, CONFIG, REPORT, RUNS, LABELS, GROUPS, now, sha, read_json, read_jsonl, write_json, gpu_lock
from .build_crops import crop_square, side_of
from .evaluation.evaluator import evaluate, fit_thresholds
from .train_classifier import build_model, MEAN, STD


def protocol():
    return yaml.safe_load((CONFIG/'classifier_branch.yaml').read_text(encoding='utf-8'))


def detector_records(cfg):
    path=RUNS/cfg['detector']['deploy_run_id']/'val_predictions_predict_profile.jsonl'
    return path,read_jsonl(path)


def load_classifier(run_id, device='cuda'):
    ck=torch.load(RUNS/run_id/'best.pt',map_location='cpu',weights_only=False)   # our own checkpoint
    if ck['labels']!=LABELS:
        raise ValueError('label order mismatch')
    m,_=build_model(ck['arch'],'IMAGENET1K_V1',pretrained=False)
    m.load_state_dict(ck['model']); m.eval().to(device).to(memory_format=torch.channels_last)
    return m


@torch.no_grad()
def classify_boxes(model, img_rgb, boxes, device='cuda', batch=64):
    out=[]
    for i in range(0,len(boxes),batch):
        crops=[]
        for b in boxes[i:i+batch]:
            arr,_=crop_square(img_rgb,(b[0]+b[2])/2,(b[1]+b[3])/2,side_of(b))
            crops.append(torch.from_numpy(arr).permute(2,0,1))
        x=torch.stack(crops).to(device).float().div_(255)
        x=((x-MEAN.to(device))/STD.to(device)).contiguous(memory_format=torch.channels_last)
        with torch.autocast('cuda',dtype=torch.float16):
            out.append(torch.softmax(model(x).float(),1).cpu())
    return torch.cat(out).numpy() if out else np.zeros((0,len(LABELS)),np.float32)


def compute_probs(cfg, run_id, lock=True):
    dpath,records=detector_records(cfg)
    manifest=read_json(RUNS/run_id/'run_manifest.json')
    if manifest['status']!='COMPLETE':
        raise ValueError('classifier must be complete before ablation')
    images={i['id']:i for i in read_json(DATA/'coco/val.json')['images']}
    with gpu_lock(f'probs_{run_id}') if lock else nullcontext():
        model=load_classifier(run_id)
        probs=[]
        for r in records:
            if not r['predictions']:
                continue
            img=cv2.cvtColor(cv2.imread(str(DATA/images[r['image_id']]['file_name'])),cv2.COLOR_BGR2RGB)
            probs.append(classify_boxes(model,img,[p['bbox_xyxy'] for p in r['predictions']]))
    probs=np.concatenate(probs).astype(np.float32)
    np.save(RUNS/run_id/'val_detection_probs.npy',probs)
    write_json(RUNS/run_id/'val_detection_probs.json',dict(at=now(),rows=len(probs),detector_run_id=cfg['detector']['deploy_run_id'],
                                                           detector_predictions_sha256=sha(dpath),checkpoint_sha256=sha(RUNS/run_id/'best.pt'),
                                                           protocol_sha256=sha(CONFIG/'classifier_branch.yaml'),
                                                           sha256=sha(RUNS/run_id/'val_detection_probs.npy')))
    print(run_id,'probs',probs.shape)


def fuse(records, probs):
    if probs.shape!=(sum(len(r['predictions']) for r in records),len(LABELS)) or not np.isfinite(probs).all():
        raise ValueError('probabilities must be finite and align with every proposal')
    out,k=[],0
    for r in records:
        preds=[]
        for p in r['predictions']:
            q=probs[k]; k+=1
            c=int(q.argmax())
            preds.append(dict(p,class_id=c,label=LABELS[c],detector_score=float(np.sqrt(p['detector_score']*q[c])),
                              raw_detector_score=p['detector_score'],raw_detector_class=p['class_id'],classifier_prob=float(q[c])))
        out.append(dict(r,predictions=preds))
    assert k==len(probs)
    return out


def summary(coco, records):
    th=fit_thresholds(coco,records,'val')
    m=evaluate(coco,[dict(r,predictions=[{k:v for k,v in p.items() if k in ('bbox_xyxy','class_id','label','detector_score')}
                                          for p in r['predictions']]) for r in records],th)
    return dict(thresholds=th,macro_F1=m['macro_F1'],AP_primary=m['AP_primary'],AP50=m['dense']['AP50'],FP_per_image=m['FP_per_image'],
                group_recall={g:m['groups'][g]['recall'] for g in GROUPS},group_F1={g:m['groups'][g]['F1'] for g in GROUPS},
                per_class_F1={k:v['F1'] for k,v in m['per_class'].items()})


def compare(cfg, run_ids):
    coco=read_json(DATA/'coco/val.json')
    dpath,records=detector_records(cfg)
    keep=cfg['comparison']['keep_rule']
    base=summary(coco,records)
    rows=[dict(pipeline='detector_only',classifier_run_id='',clf='',recipe='',seed='',**{k:base[k] for k in ('macro_F1','AP_primary','AP50','FP_per_image')},
               macro_F1_gain=0.,**{f'recall_{g}':base['group_recall'][g] for g in GROUPS},max_group_recall_drop=0.,meets_keep_rule='')]
    details={'detector_only':base}
    for rid in run_ids:
        man=read_json(RUNS/rid/'run_manifest.json')
        meta=read_json(RUNS/rid/'val_detection_probs.json')
        if meta['sha256']!=sha(RUNS/rid/'val_detection_probs.npy') or meta['detector_run_id']!=cfg['detector']['deploy_run_id']:
            raise RuntimeError(f'{rid}: stale probabilities')
        if meta.get('detector_predictions_sha256')!=sha(dpath) or meta.get('checkpoint_sha256')!=sha(RUNS/rid/'best.pt'):
            raise RuntimeError(f'{rid}: changed proposals or checkpoint')
        s=summary(coco,fuse(records,np.load(RUNS/rid/'val_detection_probs.npy')))
        drop=max(base['group_recall'][g]-s['group_recall'][g] for g in GROUPS)
        gain=s['macro_F1']-base['macro_F1']
        rows.append(dict(pipeline='detector+classifier',classifier_run_id=rid,clf=man['clf'],recipe=man['recipe'],seed=man['seed'],
                         **{k:s[k] for k in ('macro_F1','AP_primary','AP50','FP_per_image')},macro_F1_gain=gain,
                         **{f'recall_{g}':s['group_recall'][g] for g in GROUPS},max_group_recall_drop=drop,
                         val_crop_macro_F1=man.get('val_macro_F1'),
                         meets_keep_rule=gain>=keep['min_end_to_end_macro_F1_gain'] and drop<=keep['max_group_recall_drop']))
        details[rid]=s
    fields=sorted({k for r in rows for k in r},key=lambda k:list(rows[-1]).index(k) if k in rows[-1] else 99)
    with (REPORT/'pipeline_ablation.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    write_json(REPORT/'pipeline_ablation.json',dict(at=now(),split='val',test_read=False,detector_predictions=str(dpath),
                                                     detector_predictions_sha256=sha(dpath),protocol_sha256=sha(CONFIG/'classifier_branch.yaml'),
                                                     keep_rule=keep,rows=rows,details=details))
    for r in rows:
        print(f"{r['pipeline']:20s} {r['clf']:3s} {r['recipe']} {r['seed']} macroF1 {r['macro_F1']:.4f} gain {r['macro_F1_gain']:+.4f} "
              f"AP {r['AP_primary']:.4f} drop {r['max_group_recall_drop']:+.4f} keep {r['meets_keep_rule']}")


def latency(cfg, run_id, repeats=3, warmup=5):
    from .adapters.yolo import YoloAdapter
    coco=read_json(DATA/'coco/val.json')
    sel=read_json(REPORT/'pipeline_ablation.json')['details'][run_id]
    min_det=min(sel['thresholds'])**2      # fused score sqrt(det*p) >= t needs det >= t^2
    with gpu_lock(f'latency_{run_id}'):
        det=YoloAdapter(RUNS/cfg['detector']['deploy_run_id']/'weights/best.pt')
        clf=load_classifier(run_id)
        items=[(i['id'],DATA/i['file_name']) for i in coco['images']]
        t_det,t_full,n_cls=[],[],[]
        torch.cuda.reset_peak_memory_stats()
        for k,(iid,path) in enumerate(items[:warmup]+items*repeats):
                torch.cuda.synchronize(); t0=time.perf_counter()
                rec=det.predict([(iid,path)])[0]
                torch.cuda.synchronize(); t1=time.perf_counter()
                img=cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB)
                ps=[p for p in rec['predictions'] if p['detector_score']>=min_det]
                boxes=[p['bbox_xyxy'] for p in ps]
                probs=classify_boxes(clf,img,boxes)
                fused=fuse([dict(rec,predictions=ps)],probs)[0]
                kept=[p for p in fused['predictions'] if p['detector_score']>=sel['thresholds'][p['class_id']]]
                torch.cuda.synchronize(); t2=time.perf_counter()
                if k<warmup:
                    continue
                t_det.append((t1-t0)*1e3); t_full.append((t1-t0+t2-t1)*1e3); n_cls.append(len(boxes))
    pct=lambda a:dict(p50=float(np.percentile(a,50)),p95=float(np.percentile(a,95)))
    out=dict(at=now(),classifier_run_id=run_id,batch=1,measurements=len(t_det),detector_only_ms=pct(t_det),
             detector_plus_classifier_ms=pct(t_full),classified_boxes_per_image=pct(n_cls),min_detector_score_classified=min_det,
             note='detector timing = YoloAdapter.predict incl. image decode; classifier adds a second decode, crops and batched inference',
             device=torch.cuda.get_device_name())
    out.update(warmup=warmup,repeats=repeats,peak_reserved_gb=torch.cuda.max_memory_reserved()/1024**3,
               includes_fusion_and_thresholds=True,checkpoint_sha256=sha(RUNS/run_id/'best.pt'))
    write_json(REPORT/f'pipeline_latency_{run_id}.json',out)
    print(out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--probs',nargs='+'); g.add_argument('--compare',nargs='+'); g.add_argument('--latency')
    a=p.parse_args()
    cfg=protocol()
    if a.probs:
        with gpu_lock('P19_classifier_probabilities'):
            for rid in a.probs:
                meta_path=RUNS/rid/'val_detection_probs.json'
                if meta_path.exists():
                    meta=read_json(meta_path)
                    dpath,_=detector_records(cfg)
                    if (meta.get('detector_predictions_sha256')==sha(dpath)
                        and meta.get('checkpoint_sha256')==sha(RUNS/rid/'best.pt')
                        and meta.get('sha256')==sha(RUNS/rid/'val_detection_probs.npy')):
                        print(rid,'verified cached probabilities',flush=True)
                        continue
                compute_probs(cfg,rid,lock=False)
                torch.cuda.empty_cache()
    elif a.compare:
        compare(cfg,a.compare)
    else:
        latency(cfg,a.latency)


if __name__=='__main__':
    main()
