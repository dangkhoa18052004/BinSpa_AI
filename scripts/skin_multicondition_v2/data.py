"""V04 train-only audit, OOF hard flags and virtual crop metadata (no pixel cache)."""
from collections import Counter,defaultdict
import numpy as np
from .common import *
from scripts.skin_multicondition_v1.error_analysis import gt_by_image,size_bin,classify_errors
from scripts.skin_multicondition_v1.finetune_data import clipped_targets
from scripts.skin_multicondition_v1.recall_recovery import tile_windows


def target_window(box,w,h,tile,rng):
    sidew,sideh=min(tile,w),min(tile,h)
    cx,cy=(box[0]+box[2])/2,(box[1]+box[3])/2
    x=int(np.clip(round(cx-sidew/2+rng.uniform(-.2,.2)*sidew),0,w-sidew))
    y=int(np.clip(round(cy-sideh/2+rng.uniform(-.2,.2)*sideh),0,h-sideh))
    return (x,y,x+sidew,y+sideh)


def main():
    coco=read_json(DATA/'coco/train.json');gts=gt_by_image(coco);images={i['id']:i for i in coco['images']}
    lineage={r['image_id']:r for r in read_jsonl(DATA/'manifest.jsonl')};assert len(images)==190
    frequencies=Counter(g['cls'] for gs in gts.values() for g in gs)
    rare={k:np.sqrt(min(frequencies.values())/frequencies[k]) for k in range(8)}
    oof=[];provenance=[];folds=read_json(DATA/'oof/folds.json')['folds']
    for fold in range(3):
        path=next((ROOT/'runs/skin_multicondition_v1').glob(f'*_oof{fold}_*/oof_predictions.jsonl'))
        records=read_jsonl(path);held={r['image_id'] for r in records};assert held==set(folds[fold]['images'])
        train_paths=(DATA/f'oof/fold{fold}_train.txt').read_text().splitlines()
        trained={int(Path(p).stem) for p in train_paths};assert not held&trained
        assert all(lineage[i]['split']=='train' for i in held)
        oof+=records;provenance.append(dict(fold=fold,path=str(path),sha256=sha(path),held_out_images=len(held),training_images=len(trained),disjoint=True))
    assert {r['image_id'] for r in oof}==set(images) and len(oof)==190
    errors,_=classify_errors(coco,oof,[.05]*8);by_image=defaultdict(list)
    for e in errors:by_image[e['image_id']].append(e)
    flags={};image_stats={}
    for iid,gs in gts.items():
        assert len(gs)==len(by_image[iid])
        for g,e in zip(gs,by_image[iid]):
            assert g['cls']==e['cls'];b=g['box'];im=images[iid]
            assert np.isfinite(b).all() and 0<=b[0]<b[2]<=im['width'] and 0<=b[1]<b[3]<=im['height']
            flags[g['ann_id']]=dict(small=size_bin(b,im)=='lt8px',rare=float(rare[g['cls']]),hard=e['kind']!='TP',kind=e['kind'])
        image_stats[iid]=dict(gt=len(gs),small=sum(flags[g['ann_id']]['small'] for g in gs),
                             hard=sum(flags[g['ann_id']]['hard'] for g in gs),classes=sorted({g['cls'] for g in gs}))
    # Recalculate all old exclusions; preserve their original reason and distinguish empty from truncation.
    excluded=read_jsonl(DATA/'recall_recovery_v1/excluded.jsonl');audit=[];affected=Counter();sizes=Counter()
    for old in excluded:
        iid=old['parent_image_id'];rows,bad=clipped_targets(gts[iid],old['window'])
        reason='target_retained_below_half' if bad else 'empty_unverified_negative' if not rows else 'unexpected_valid'
        assert reason==old['reason']
        for g in gts[iid]:
            if g['ann_id'] in bad:affected[LABELS[g['cls']]]+=1;sizes[size_bin(g['box'],images[iid])]+=1
        audit.append(dict(parent_image_id=iid,reason=reason,visible_targets=len(rows),truncated_targets=len(bad),
                          parent_GT=len(gts[iid]),window=old['window']))
    assert len(audit)==872
    # 20 targeted images, then 10 disjoint random train images, all fixed seed2026.
    selected=[]
    for k in sorted(frequencies,key=frequencies.get):
        candidates=[i for i in images if k in image_stats[i]['classes'] and i not in selected]
        if candidates:selected.append(max(candidates,key=lambda i:image_stats[i]['hard']))
    for key,reverse in [('gt',False),('gt',True),('small',True),('hard',True)]:
        for i in sorted(images,key=lambda i:(image_stats[i][key],i),reverse=reverse):
            if i not in selected:selected.append(i);break
    for i in sorted(images,key=lambda i:(-image_stats[i]['hard'],-image_stats[i]['small'],i)):
        if len(selected)>=20:break
        if i not in selected:selected.append(i)
    rng=np.random.default_rng(2026);random_ids=rng.choice(sorted(set(images)-set(selected)),10,replace=False).tolist()
    review=[dict(image_id=i,split='train',selection='targeted_OOF_small_rare_density' if j<20 else 'random_seed2026',
        source_path=lineage[i]['source_path'],source_sha256=lineage[i]['sha256'],GT=image_stats[i]['gt'],small=image_stats[i]['small'],
        hard_OOF=image_stats[i]['hard'],classes=';'.join(LABELS[k] for k in image_stats[i]['classes']),
        review_status='SOURCE_LABELS_RETAINED_EXPERT_REVIEW_PENDING',clinical_label_changed=False) for j,i in enumerate(selected+random_ids)]
    write_csv(REPORT/'label_review.csv',review,list(review[0]))
    # Freeze a finite virtual pool. Existing grid plus jittered target-centered windows; reject entire invalid crop.
    virtual=[];rejected=Counter();rng=np.random.default_rng(2026)
    for iid,im in images.items():
        specs=[('full',0,(0,0,im['width'],im['height']))]
        targets=sorted(gts[iid],key=lambda g:-(flags[g['ann_id']]['small']+flags[g['ann_id']]['rare']+flags[g['ann_id']]['hard']))[:8]
        for side in [1920,1280]:
            windows=set(tile_windows(im['width'],im['height'],side))
            for g in targets:
                for _ in range(8):
                    window=target_window(g['box'],im['width'],im['height'],side,rng)
                    boxes,bad=clipped_targets(gts[iid],window)
                    if not bad and any(b['annotation_id']==g['ann_id'] for b in boxes):windows.add(window);break
            specs += [('tile',side,window) for window in sorted(windows)]
        for kind,side,window in specs:
            boxes,bad=clipped_targets(gts[iid],window)
            if kind=='tile' and (bad or not boxes):rejected[(side,'truncated' if bad else 'empty')]+=1;continue
            weight=1+2*float(np.mean([(flags[b['annotation_id']]['small']+flags[b['annotation_id']]['rare']+flags[b['annotation_id']]['hard'])/3 for b in boxes]))
            assert 1<=weight<=3
            virtual.append(dict(id=f'{kind}_{iid}_{side}_{len(virtual)}',parent_image_id=iid,group_id=lineage[iid]['group_id'],split='train',kind=kind,tile_size=side,
                source=str(DATA/im['file_name']),source_sha256=lineage[iid]['sha256'],window=list(window),annotations=boxes,weight=weight))
    jsonl(REPORT/'virtual_crops.jsonl',virtual);jsonl(REPORT/'excluded_tile_audit.jsonl',audit)
    write_json(REPORT/'hard_train_flags.json',dict(at=now(),provenance=provenance,flags=flags,
        score_floor=.05,IoU=.5,note='Existing group-held-out train predictions; models selected on original validation. Sampling evidence only, not independent evaluation of v2.'))
    result=dict(at=now(),status='PASS_TECHNICAL_SOURCE_LABELS_RETAINED',train_images=190,train_GT=sum(frequencies.values()),
        class_counts={LABELS[k]:v for k,v in frequencies.items()},geometry_issues=0,expert_review_pending=True,source_labels_changed=False,
        review_images=30,review_classes=sorted({c for i in selected+random_ids for c in image_stats[i]['classes']}),
        old_excluded_reasons=dict(Counter(r['reason'] for r in audit)),truncated_target_class_occurrences=dict(affected),truncated_target_size_occurrences=dict(sizes),
        affected_parents=len({r['parent_image_id'] for r in audit}),
        new_virtual_counts={str(s):sum(r['tile_size']==s for r in virtual) for s in [0,1920,1280]},
        new_rejected={str(k):v for k,v in rejected.items()},virtual_manifest_sha256=sha(REPORT/'virtual_crops.jsonl'),
        pixel_cache_bytes=0,full_images_copied=0,train_only=True,OOF_provenance=provenance,
        weighting='parent uniform first; tile 50% uniform + 50% weighted, weight=1+2*mean((small+normalized inverse-sqrt rarity+OOF_FN)/3), bounded[1,3]')
    write_json(REPORT/'data_audit.json',result)
    (REPORT/'excluded_tile_analysis.md').write_text('# V2 excluded tile audit\n\n'+str(result['old_excluded_reasons'])+
        '\n\nCounts distinguish empty/unverified negative windows from windows with any target retained below50%. Truncated targets by class: '+str(dict(affected))+
        '\n\nOccurrences can repeat across overlapping windows; they are not unique lost lesions. No claim that all872 excluded windows are useful training examples. Whole-crop rejection retained; source labels unchanged.\n',encoding='utf-8')
    task('V04','IN_PROGRESS','data_audit.json; label_review.csv; excluded_tile_analysis.md','Review 30-image technical contact sheet; clinical labels remain unverified')
    print(result['new_virtual_counts'],result['old_excluded_reasons'],flush=True)


if __name__=='__main__':main()
