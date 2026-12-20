"""P17: crop manifests for the classifier branch (classifier_branch.yaml `crops`).

python -m scripts.skin_multicondition_v1.build_crops --part gt      # train GT jitter crops (no GPU, no OOF needed)
python -m scripts.skin_multicondition_v1.build_crops --part oof     # train OOF-proposal crops (after the 3 OOF runs)
python -m scripts.skin_multicondition_v1.build_crops --part val     # val proposal crops from the main detector
python -m scripts.skin_multicondition_v1.build_crops --part qa      # counts, lineage and leakage checks
Crops come from original-resolution images; each crop inherits the image's split and group. Test is never read.
"""
import argparse
from collections import Counter

import cv2
import numpy as np
import yaml

from .common import DATA, CONFIG, REPORT, RUNS, LABELS, now, sha, read_json, read_jsonl, write_json, jsonl
from .evaluation.evaluator import iou

OUT=DATA/'crops_v1'
PAD=114


def protocol():
    return yaml.safe_load((CONFIG/'classifier_branch.yaml').read_text(encoding='utf-8'))


def crop_square(img, cx, cy, side, size=224):
    """Square crop centred at (cx,cy), padded with PAD outside the image, resized to size x size."""
    h,w=img.shape[:2]
    x0,y0=int(round(cx-side/2)),int(round(cy-side/2))
    s=int(round(side))
    out=np.full((s,s,3),PAD,np.uint8)
    sx0,sy0,sx1,sy1=max(x0,0),max(y0,0),min(x0+s,w),min(y0+s,h)
    if sx1>sx0 and sy1>sy0:
        out[sy0-y0:sy1-y0,sx0-x0:sx1-x0]=img[sy0:sy1,sx0:sx1]
    interp=cv2.INTER_AREA if s>size else cv2.INTER_LINEAR
    return cv2.resize(out,(size,size),interpolation=interp),[x0,y0,x0+s,y0+s]


def side_of(box, factor=2.0, min_side=64):
    return max(factor*max(box[2]-box[0],box[3]-box[1]),min_side)


def gt_lists(split):
    coco=read_json(DATA/'coco'/f'{split}.json')
    gts={}
    for a in coco['annotations']:
        x,y,w,h=a['bbox']
        gts.setdefault(a['image_id'],[]).append(dict(box=[x,y,x+w,y+h],cls=a['category_id']-1,ann_id=a['id']))
    return coco,gts


def impure(box, cls, gts, exclude=None, thr=0.3):
    other=[g['box'] for g in gts if g['cls']!=cls and g['ann_id']!=exclude]
    return bool(other) and float(iou([box],other).max())>=thr


def write_crop(img, split, crop_id, cx, cy, side):
    arr,cbox=crop_square(img,cx,cy,side)
    path=OUT/split/f'{crop_id}.jpg'
    cv2.imwrite(str(path),arr,[cv2.IMWRITE_JPEG_QUALITY,95])
    return cbox,path


def build_gt(meta):
    rng=np.random.default_rng(42)
    coco,gts=gt_lists('train')
    rows=[]
    (OUT/'train').mkdir(parents=True,exist_ok=True)
    for im in sorted(coco['images'],key=lambda i:i['id']):
        img=cv2.imread(str(DATA/im['file_name']),cv2.IMREAD_COLOR)
        assert img.shape[1]==im['width'] and img.shape[0]==im['height']
        for g in gts.get(im['id'],[]):
            if impure(g['box'],g['cls'],gts[im['id']],exclude=g['ann_id']):
                rows.append(dict(crop_id=None,split='train',image_id=im['id'],group_id=meta[im['id']],source='gt_jitter',ann_id=g['ann_id'],
                                 label=g['cls'],status='ignored_impure'))
                continue
            b=g['box']; cx,cy=(b[0]+b[2])/2,(b[1]+b[3])/2; base=side_of(b)
            for v in range(2):
                side=base*rng.uniform(.85,1.15)
                dx,dy=rng.uniform(-.1,.1,2)*side
                cid=f"gt_{g['ann_id']}_{v}"
                cbox,_=write_crop(img,'train',cid,cx+dx,cy+dy,side)
                rows.append(dict(crop_id=cid,split='train',image_id=im['id'],group_id=meta[im['id']],source='gt_jitter',ann_id=g['ann_id'],
                                 label=g['cls'],box=b,crop_box=cbox,status='used'))
    return rows


def proposal_rows(split, records, gts_all, images, meta, source, floor):
    rows=[]
    (OUT/split).mkdir(parents=True,exist_ok=True)
    for r in records:
        im=images[r['image_id']]
        gts=gts_all.get(r['image_id'],[])
        preds=[p for p in r['predictions'] if p['detector_score']>=floor]
        if not preds or not gts:
            continue
        ov=iou([p['bbox_xyxy'] for p in preds],[g['box'] for g in gts])
        img=None
        for i,p in enumerate(preds):
            j=int(ov[i].argmax())
            if ov[i,j]<.5:
                continue
            g=gts[j]
            base=dict(split=split,image_id=r['image_id'],group_id=meta[r['image_id']],source=source,ann_id=g['ann_id'],label=g['cls'],
                      box=p['bbox_xyxy'],det_class=p['class_id'],det_score=p['detector_score'],iou=float(ov[i,j]))
            if impure(p['bbox_xyxy'],g['cls'],gts):
                rows.append(dict(base,crop_id=None,status='ignored_impure')); continue
            if img is None:
                img=cv2.imread(str(DATA/im['file_name']),cv2.IMREAD_COLOR)
            b=p['bbox_xyxy']
            cid=f"{source}_{r['image_id']}_{i}"
            cbox,_=write_crop(img,split,cid,(b[0]+b[2])/2,(b[1]+b[3])/2,side_of(b))
            rows.append(dict(base,crop_id=cid,crop_box=cbox,status='used'))
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--part',choices=['gt','oof','val','qa'],required=True)
    a=p.parse_args()
    cfg=protocol()
    manifest=read_jsonl(DATA/'manifest.jsonl')
    meta={m['image_id']:m['group_id'] for m in manifest}
    split_of={m['image_id']:m['split'] for m in manifest}
    floor=0.05
    if a.part=='gt':
        if (OUT/'gt_jitter.jsonl').exists(): raise RuntimeError('gt crops exist; never overwrite')
        rows=build_gt(meta)
        jsonl(OUT/'gt_jitter.jsonl',rows)
    elif a.part=='oof':
        if (OUT/'oof_proposal.jsonl').exists(): raise RuntimeError('oof crops exist; never overwrite')
        coco,gts=gt_lists('train'); images={i['id']:i for i in coco['images']}
        folds=read_json(DATA/'oof/folds.json')
        rows=[]
        for k,f in enumerate(folds['folds']):
            run=next(r for r in RUNS.glob(f'skin_multicondition_v1_yolo26s_A_s42_oof{k}_*') if read_json(r/'run_manifest.json')['status']=='COMPLETE')
            m=read_json(run/'run_manifest.json')
            assert sorted(m['held_out_images'])==sorted(f['images']) and sha(run/'oof_predictions.jsonl')==m['oof_predictions_sha256']
            recs=read_jsonl(run/'oof_predictions.jsonl')
            assert {r['image_id'] for r in recs}==set(f['images'])
            rows+=[dict(x,oof_run_id=run.name) for x in proposal_rows('train',recs,gts,images,meta,'oof_proposal',floor)]
        jsonl(OUT/'oof_proposal.jsonl',rows)
    elif a.part=='val':
        if (OUT/'val_proposal.jsonl').exists(): raise RuntimeError('val crops exist; never overwrite')
        coco,gts=gt_lists('val'); images={i['id']:i for i in coco['images']}
        run=RUNS/cfg['detector']['deploy_run_id']
        recs=read_jsonl(run/'val_predictions_predict_profile.jsonl')
        rows=[dict(x,detector_run_id=run.name) for x in proposal_rows('val',recs,gts,images,meta,'val_proposal',floor)]
        jsonl(OUT/'val_proposal.jsonl',rows)
    else:
        parts={n:read_jsonl(OUT/f'{n}.jsonl') for n in ('gt_jitter','oof_proposal','val_proposal')}
        qa=dict(at=now(),protocol_sha256=sha(CONFIG/'classifier_branch.yaml'),parts={})
        for n,rows in parts.items():
            used=[r for r in rows if r['status']=='used']
            for r in used:
                if split_of[r['image_id']]!=r['split']:
                    raise RuntimeError(f'split leak {r}')
                if not (OUT/r['split']/f"{r['crop_id']}.jpg").exists():
                    raise FileNotFoundError(r['crop_id'])
            qa['parts'][n]=dict(used=len(used),ignored_impure=sum(r['status']=='ignored_impure' for r in rows),
                                images=len({r['image_id'] for r in used}),splits=sorted({r['split'] for r in used}),
                                class_counts={LABELS[k]:v for k,v in sorted(Counter(r['label'] for r in used).items())},
                                detector_class_agrees=(sum(r['det_class']==r['label'] for r in used)/len(used)) if used and 'det_class' in used[0] else None,
                                sha256=sha(OUT/f'{n}.jsonl'))
        tr={r['image_id'] for n in ('gt_jitter','oof_proposal') for r in parts[n] if r['status']=='used'}
        va={r['image_id'] for r in parts['val_proposal'] if r['status']=='used'}
        trg={meta[i] for i in tr}; vag={meta[i] for i in va}
        qa.update(train_val_image_overlap=len(tr&va),train_val_group_overlap=len(trg&vag),test_images_used=sum(split_of[i]=='test' for i in tr|va))
        if qa['train_val_image_overlap'] or qa['test_images_used']:
            raise RuntimeError('leakage')
        write_json(OUT/'crops_qa.json',qa)
        write_json(REPORT/'crops_qa.json',qa)
        print(qa)
        return
    print(a.part,'rows',len(rows),'used',sum(r['status']=='used' for r in rows),Counter(r['label'] for r in rows if r['status']=='used'))


if __name__=='__main__':
    main()
