"""P16: validation error analysis of the selected detector; decides classifier / tiling / data next steps.

python -m scripts.skin_multicondition_v1.error_analysis
Val only (test never read). Operating point = per-class max-F1 thresholds fitted on val (locked rule).
Error taxonomy at IoU 0.5 (TIDE-like, simplified):
  GT side : TP | wrong_class (another-class kept box IoU>=.5) | localization (same-class kept box .1<=IoU<.5)
            | wrong_class_and_loc (other-class kept box .1<=IoU<.5) | missed (no kept box IoU>=.1)
  FP side : duplicate | wrong_class | localization | background (IoU<.1 to every GT; may be a missing label)
Oracle bounds (upper limits, not achievable results):
  oracle_class  : every prediction overlapping a GT at IoU>=.5 takes that GT's class -> ceiling of an ideal
                  proposal re-classifier (C1-C4 branch).
  oracle_no_bg  : background FPs removed -> ceiling of an ideal reject classifier.
  proposal recall at score floor: GTs with any-class box IoU>=.5 among all <=500 predictions; misses here cannot
                  be recovered by any classifier on proposals.
"""
import argparse
from collections import Counter, defaultdict

import cv2
import numpy as np

from .common import DATA, REPORT, RUNS, LABELS, GROUPS, now, sha, read_json, read_jsonl, write_json
from .evaluation.evaluator import evaluate, fit_thresholds, iou

GT_KINDS=['TP','wrong_class','localization','wrong_class_and_loc','missed']
FP_KINDS=['duplicate','wrong_class','localization','background']
# GT size in pixels of the 1280-long-side model input (what the detector actually sees).
SIZE_BINS=[(0,8,'lt8px'),(8,16,'8_16px'),(16,32,'16_32px'),(32,1e9,'ge32px')]


def gt_by_image(coco):
    out=defaultdict(list)
    for a in coco['annotations']:
        x,y,w,h=a['bbox']
        out[a['image_id']].append(dict(box=[x,y,x+w,y+h],cls=a['category_id']-1,ann_id=a['id']))
    return out


def size_bin(box, im):
    s=1280/max(im['width'],im['height'])
    side=np.sqrt(max(box[2]-box[0],0)*max(box[3]-box[1],0))*s
    return next(n for lo,hi,n in SIZE_BINS if lo<=side<hi)


def classify_errors(coco, records, thresholds):
    gts=gt_by_image(coco)
    images={i['id']:i for i in coco['images']}
    gt_rows,fp_rows,proposal_hits=[],[],0
    for r in records:
        im=images[r['image_id']]
        gt=gts[r['image_id']]
        allp=r['predictions']
        kept=sorted([p for p in allp if p['detector_score']>=thresholds[p['class_id']]],key=lambda p:-p['detector_score'])
        gboxes=[g['box'] for g in gt]
        # Same-class greedy matching per class, identical to the evaluator's per-class matching.
        matched_gt,tp_pred=set(),set()
        for k in range(8):
            pk=[(i,p) for i,p in enumerate(kept) if p['class_id']==k]
            gk=[j for j,g in enumerate(gt) if g['cls']==k]
            if not pk or not gk:
                continue
            ov=iou([p['bbox_xyxy'] for _,p in pk],[gt[j]['box'] for j in gk])
            used=set()
            for a,(i,p) in enumerate(pk):
                cand=[b for b in range(len(gk)) if b not in used and ov[a,b]>=.5]
                if cand:
                    b=max(cand,key=lambda b:ov[a,b]); used.add(b); matched_gt.add(gk[b]); tp_pred.add(i)
        ov_all=iou([p['bbox_xyxy'] for p in kept],gboxes) if kept and gt else np.zeros((len(kept),len(gt)))
        ov_any=iou([p['bbox_xyxy'] for p in allp],gboxes) if allp and gt else np.zeros((len(allp),len(gt)))
        for j,g in enumerate(gt):
            col=ov_all[:,j] if len(kept) else np.zeros(0)
            same=np.array([p['class_id']==g['cls'] for p in kept],bool)
            if j in matched_gt: kind='TP'
            elif (col[~same]>=.5).any() if len(col) else False: kind='wrong_class'
            elif (col[same]>=.1).any() if len(col) else False: kind='localization'
            elif (col[~same]>=.1).any() if len(col) else False: kind='wrong_class_and_loc'
            else: kind='missed'
            hit_any=bool(len(allp)) and bool((ov_any[:,j]>=.5).any())
            proposal_hits+=hit_any
            gt_rows.append(dict(image_id=r['image_id'],cls=g['cls'],kind=kind,size=size_bin(g['box'],im),proposal_any_score=hit_any))
        for i,p in enumerate(kept):
            if i in tp_pred:
                continue
            row=ov_all[i] if len(gt) else np.zeros(0)
            same=np.array([g['cls']==p['class_id'] for g in gt],bool)
            if len(row) and (row[same]>=.5).any(): kind='duplicate'
            elif len(row) and (row[~same]>=.5).any(): kind='wrong_class'
            elif len(row) and (row>=.1).any(): kind='localization'
            else: kind='background'
            fp_rows.append(dict(image_id=r['image_id'],cls=p['class_id'],kind=kind,score=p['detector_score']))
    return gt_rows,fp_rows


def oracle_class(coco, records):
    gts=gt_by_image(coco)
    out=[]
    for r in records:
        gt=gts[r['image_id']]
        preds=[dict(p) for p in r['predictions']]
        if preds and gt:
            ov=iou([p['bbox_xyxy'] for p in preds],[g['box'] for g in gt])
            for i,p in enumerate(preds):
                j=int(ov[i].argmax())
                if ov[i,j]>=.5:
                    p['class_id']=gt[j]['cls']; p['label']=LABELS[p['class_id']]
        out.append(dict(r,predictions=preds))
    return out


def oracle_no_background(coco, records, thresholds):
    gts=gt_by_image(coco)
    out=[]
    for r in records:
        gt=[g['box'] for g in gts[r['image_id']]]
        preds=r['predictions']
        if preds and gt:
            ov=iou([p['bbox_xyxy'] for p in preds],gt).max(1)
            preds=[p for p,o in zip(preds,ov) if o>=.1]
        elif not gt:
            preds=[]
        out.append(dict(r,predictions=preds))
    return out


def image_quality(coco):
    q={}
    for im in coco['images']:
        img=cv2.imread(str(DATA/im['file_name']),cv2.IMREAD_GRAYSCALE)
        s=1280/max(img.shape)
        img=cv2.resize(img,(round(img.shape[1]*s),round(img.shape[0]*s)),interpolation=cv2.INTER_AREA)
        q[im['id']]=dict(luminance=float(img.mean()),contrast=float(img.std()),sharpness=float(cv2.Laplacian(img,cv2.CV_64F).var()))
    return q


def spearman(x, y):
    rx,ry=np.argsort(np.argsort(x)),np.argsort(np.argsort(y))
    return float(np.corrcoef(rx,ry)[0,1]) if len(x)>2 else None


def summarize(coco, records):
    thresholds=fit_thresholds(coco,records,'val')
    base=evaluate(coco,records,thresholds)
    gt_rows,fp_rows=classify_errors(coco,records,thresholds)
    oc=oracle_class(coco,records); oc_m=evaluate(coco,oc,fit_thresholds(coco,oc,'val'))
    nb=oracle_no_background(coco,records,thresholds); nb_m=evaluate(coco,nb,fit_thresholds(coco,nb,'val'))
    n=len(gt_rows)
    gt_frac={k:sum(r['kind']==k for r in gt_rows)/n for k in GT_KINDS}
    fp_frac={k:sum(r['kind']==k for r in fp_rows)/max(len(fp_rows),1) for k in FP_KINDS}
    per_class={}
    for k,name in enumerate(LABELS):
        rows=[r for r in gt_rows if r['cls']==k]; fps=[r for r in fp_rows if r['cls']==k]
        per_class[name]=dict(gt=len(rows),**{f'gt_{x}':sum(r['kind']==x for r in rows) for x in GT_KINDS},
                             proposal_recall_any_score=sum(r['proposal_any_score'] for r in rows)/len(rows) if rows else None,
                             fp=len(fps),**{f'fp_{x}':sum(r['kind']==x for r in fps) for x in FP_KINDS},
                             threshold=thresholds[k],AP50=base['per_class'][name]['AP50'],F1=base['per_class'][name]['F1'],
                             oracle_class_AP50=oc_m['per_class'][name]['AP50'],oracle_class_F1=oc_m['per_class'][name]['F1'])
    by_size={}
    for _,_,b in SIZE_BINS:
        rows=[r for r in gt_rows if r['size']==b]
        by_size[b]=dict(gt=len(rows),recall_at_operating_point=sum(r['kind']=='TP' for r in rows)/len(rows) if rows else None,
                        missed_fraction=sum(r['kind']=='missed' for r in rows)/len(rows) if rows else None,
                        proposal_recall_any_score=sum(r['proposal_any_score'] for r in rows)/len(rows) if rows else None)
    group_recall={g:dict(recall=base['groups'][g]['recall'],oracle_class_recall=oc_m['groups'][g]['recall']) for g in GROUPS}
    return dict(thresholds=thresholds,AP_primary=base['AP_primary'],AP50=base['dense']['AP50'],macro_F1=base['macro_F1'],
                FP_per_image=base['FP_per_image'],gt_total=n,fp_total=len(fp_rows),gt_error_fraction=gt_frac,fp_error_fraction=fp_frac,
                proposal_recall_any_score=sum(r['proposal_any_score'] for r in gt_rows)/n,
                oracle_class=dict(AP_primary=oc_m['AP_primary'],AP50=oc_m['dense']['AP50'],macro_F1=oc_m['macro_F1'],
                                  macro_F1_gain=oc_m['macro_F1']-base['macro_F1']),
                oracle_no_background=dict(AP_primary=nb_m['AP_primary'],macro_F1=nb_m['macro_F1'],macro_F1_gain=nb_m['macro_F1']-base['macro_F1']),
                per_class=per_class,by_size=by_size,groups=group_recall,confusion=base['confusion'],
                _gt_rows=gt_rows,_fp_rows=fp_rows)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    sel=read_json(REPORT/'detector_selection.json')
    lock=read_json(REPORT/'gates/benchmark_lock.json')
    coco=read_json(DATA/'coco/val.json')
    arch=next(a for a in sel['architectures'] if a['model']==sel['winner']['model'])
    seeds={}
    for s in arch['seeds']:
        path=RUNS/s['run_id']/f"val_epoch_{s['best_epoch']}.jsonl"
        seeds[s['seed']]=dict(run_id=s['run_id'],predictions=str(path.relative_to(RUNS.parent.parent)).replace('\\','/'),
                              predictions_sha256=sha(path),**summarize(coco,read_jsonl(path)))
    deploy=seeds[sel['winner']['deploy_seed']]
    # Domain / image-condition analysis on the deploy seed: per-image recall vs simple photometric statistics.
    quality=image_quality(coco)
    per_image=defaultdict(lambda:Counter())
    for r in deploy['_gt_rows']:
        per_image[r['image_id']]['gt']+=1; per_image[r['image_id']]['tp']+=r['kind']=='TP'
    for r in deploy['_fp_rows']:
        per_image[r['image_id']]['fp']+=1
    groups={m['image_id']:m['group_id'] for m in read_jsonl(DATA/'manifest.jsonl')}
    img_rows=[dict(image_id=i,group_id=groups.get(i),gt=c['gt'],recall=c['tp']/c['gt'] if c['gt'] else None,fp=c['fp'],**quality[i])
              for i,c in sorted(per_image.items())]
    with_gt=[r for r in img_rows if r['recall'] is not None]
    domain=dict(images=len(img_rows),source_datasets=sorted({m['source_dataset'] for m in read_jsonl(DATA/'manifest.jsonl') if m['split']=='val'}),
                spearman_recall_vs={k:spearman([r[k] for r in with_gt],[r['recall'] for r in with_gt]) for k in ('luminance','contrast','sharpness','gt')},
                recall_quartiles=[float(x) for x in np.percentile([r['recall'] for r in with_gt],[0,25,50,75,100])],
                worst_images=sorted(with_gt,key=lambda r:r['recall'])[:5])
    stable={k:dict(mean=float(np.mean([s['gt_error_fraction'][k] for s in seeds.values()])),
                   min=float(min(s['gt_error_fraction'][k] for s in seeds.values())),max=float(max(s['gt_error_fraction'][k] for s in seeds.values())))
            for k in GT_KINDS}
    gains=[s['oracle_class']['macro_F1_gain'] for s in seeds.values()]
    keep=lock['selection']['classifier_keep']
    gt_f=deploy['gt_error_fraction']
    # Decision per plan section 12; thresholds are written here before any classifier is trained.
    classifier_ceiling_ok=min(gains)>=keep['min_end_to_end_macro_F1_gain']
    wrong_cls=gt_f['wrong_class']+gt_f['wrong_class_and_loc']
    decision=dict(
        classifier_branch='ACTIVATE' if classifier_ceiling_ok and wrong_cls>=0.05 else 'SKIP',
        classifier_reason=(f"oracle re-classification macro-F1 gain {min(gains):.3f}–{max(gains):.3f} across seeds vs keep rule "
                           f"{keep['min_end_to_end_macro_F1_gain']}; GT with right location but wrong class {wrong_cls:.1%}. "
                           'An ideal classifier is an upper bound; a real one recovers only part of it.'),
        missed_fraction=gt_f['missed'],proposal_recall_any_score=deploy['proposal_recall_any_score'],
        # Smallest lesions vs the best-recalled size bin (first draft compared against ge32px, itself weak;
        # corrected after the first run, recorded in decisions.jsonl; descriptive, not a locked selection rule).
        tiling_or_input='RECOMMEND_AS_SEPARATE_EXPERIMENT' if deploy['by_size']['lt8px']['gt'] and
            deploy['by_size']['lt8px']['recall_at_operating_point']<0.5*max(v['recall_at_operating_point'] or 0
                for b,v in deploy['by_size'].items() if b!='lt8px') else 'NOT_INDICATED',
        background_fp_fraction=deploy['fp_error_fraction']['background'],
        reject_classifier='NOT_PRIORITISED: background FPs cannot be told apart from possibly missing labels (annotation completeness unverified)')
    for s in seeds.values():
        s.pop('_gt_rows'); s.pop('_fp_rows')
    out=dict(task='P16',at=now(),split='val',test_read=False,detector=dict(model=arch['model'],recipe=arch['recipe'],deploy_seed=sel['winner']['deploy_seed']),
             taxonomy=dict(gt=GT_KINDS,fp=FP_KINDS,size_bins_model_input_px=[b[2] for b in SIZE_BINS]),
             seeds=seeds,error_fraction_stability_across_seeds=stable,domain=domain,decision=decision,
             classifier_keep_rule=keep)
    write_json(REPORT/'error_analysis.json',out)
    d=deploy
    print('deploy seed',sel['winner']['deploy_seed'],'AP',round(d['AP_primary'],4),'macroF1',round(d['macro_F1'],4),'FP/img',round(d['FP_per_image'],1))
    print('GT fractions',{k:round(v,3) for k,v in d['gt_error_fraction'].items()},'proposal recall any score',round(d['proposal_recall_any_score'],3))
    print('FP fractions',{k:round(v,3) for k,v in d['fp_error_fraction'].items()},'n_fp',d['fp_total'])
    print('oracle class',{k:round(v,4) for k,v in d['oracle_class'].items()},'oracle no bg',{k:round(v,4) for k,v in d['oracle_no_background'].items()})
    print('gains across seeds',[round(g,4) for g in gains])
    print('by size',{k:{a:(round(b,3) if isinstance(b,float) else b) for a,b in v.items()} for k,v in d['by_size'].items()})
    for k,v in d['per_class'].items():
        print(f"{k:18s} gt={v['gt']:4d} TP={v['gt_TP']:4d} wc={v['gt_wrong_class']:3d} loc={v['gt_localization']:3d} wcl={v['gt_wrong_class_and_loc']:3d} "
              f"miss={v['gt_missed']:4d} prop={v['proposal_recall_any_score']:.2f} F1={v['F1']:.3f} oF1={v['oracle_class_F1']:.3f} fp={v['fp']} bg={v['fp_background']}")
    print('domain',domain['spearman_recall_vs'],domain['recall_quartiles'])
    print('decision',decision)


if __name__=='__main__':
    main()
