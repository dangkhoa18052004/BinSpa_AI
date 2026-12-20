"""Train-only tile pool with whole-tile rejection for truncated source targets."""
from collections import Counter
import cv2
import numpy as np

from .common import DATA, LABELS, now, sha, read_json, read_jsonl, write_json, jsonl
from .error_analysis import gt_by_image
from .recall_recovery import RR, tile_windows, read_bgr

POOL=DATA/'recall_recovery_v1'


def clipped_targets(gts,window):
    x0,y0,x1,y1=window; rows=[]; truncated=[]
    for g in gts:
        b=np.asarray(g['box'],float)
        clip=np.maximum(b[:2],[x0,y0]).tolist()+np.minimum(b[2:],[x1,y1]).tolist()
        w,h=clip[2]-clip[0],clip[3]-clip[1]
        if w<=0 or h<=0: continue
        retained=w*h/((b[2]-b[0])*(b[3]-b[1]))
        if retained<.5: truncated.append(g['ann_id'])
        rows.append(dict(annotation_id=g['ann_id'],class_id=g['cls'],original_box=b.tolist(),
                         tile_box=[clip[0]-x0,clip[1]-y0,clip[2]-x0,clip[3]-y0],retained_fraction=retained))
    return rows,truncated


def main():
    eligibility=read_json(RR/'finetune_eligibility.json')
    assert eligibility['status']=='ACTIVATED', 'Fine tuning must be justified before creating train pool'
    tile=1920 if eligibility['candidate_tile']=='B5' else 1280
    coco=read_json(DATA/'coco/train.json'); gts=gt_by_image(coco)
    meta={r['image_id']:r for r in read_jsonl(DATA/'manifest.jsonl')}
    assert not POOL.exists(), 'Preserve existing tile pool; verify and reuse instead of rebuilding'
    (POOL/'images/train').mkdir(parents=True); (POOL/'labels/train').mkdir(parents=True)
    records=[]; excluded=[]
    for im in coco['images']:
        iid=im['id']; m=meta[iid]; assert m['split']=='train'
        image=read_bgr(DATA/im['file_name'])
        windows=[(0,0,im['width'],im['height'])]+tile_windows(im['width'],im['height'],tile)
        for n,win in enumerate(windows):
            boxes,bad=clipped_targets(gts[iid],win)
            if n and (bad or not boxes):
                excluded.append(dict(parent_image_id=iid,window=win,truncated_annotation_ids=bad,reason='target_retained_below_half' if bad else 'empty_unverified_negative')); continue
            stem=f"{'full' if n==0 else 'tile'}_{iid}_{n}"; path=POOL/'images/train'/f'{stem}.png'
            x0,y0,x1,y1=win; cv2.imwrite(str(path),image[y0:y1,x0:x1])
            w,h=x1-x0,y1-y0; lines=[]
            for b in boxes:
                x,y,xx,yy=b['tile_box']; lines.append(f"{b['class_id']} {(x+xx)/2/w:.10f} {(y+yy)/2/h:.10f} {(xx-x)/w:.10f} {(yy-y)/h:.10f}")
            (POOL/'labels/train'/f'{stem}.txt').write_text('\n'.join(lines)+'\n')
            records.append(dict(id=stem,parent_image_id=iid,group_id=m['group_id'],split='train',kind='full' if n==0 else 'tile',
                file=str(path),source_sha256=im.get('sha256',sha(DATA/im['file_name'])),window=win,annotations=boxes))
    jsonl(POOL/'manifest.jsonl',records); jsonl(POOL/'excluded.jsonl',excluded)
    (POOL/'train.txt').write_text('\n'.join(r['file'].replace('\\','/') for r in records)+'\n')
    (POOL/'val.txt').write_text('\n'.join(str(DATA/i['file_name']).replace('\\','/') for i in read_json(DATA/'coco/val.json')['images'])+'\n')
    write_json(POOL/'data.yaml',dict(path=str(POOL),train=str(POOL/'train.txt'),val=str(POOL/'val.txt'),names=dict(enumerate(LABELS)),nc=8))
    tiles=[r for r in records if r['kind']=='tile']; assert tiles,'No eligible nonempty tiles; cannot run this recipe'
    qa=dict(at=now(),tile_size=tile,parents=len(coco['images']),full_images=sum(r['kind']=='full' for r in records),
            tiles=len(tiles),tile_parents=len({r['parent_image_id'] for r in tiles}),excluded_tiles=len(excluded),
            tile_class_counts=dict(Counter(LABELS[a['class_id']] for r in tiles for a in r['annotations'])),
            sampler='Each epoch: one full sample per 190 parents + 190 tiles. Tile parent uniform over eligible parents, then tile uniform. Shuffle combined samples. No weighting by number of tiles.',
            augmentation='Full images inherit recipe A. Tiles use same colour/flip but translate=scale=0 to avoid second geometric crop.',
            test_used=False,val_used_for_training=False,manifest_sha256=sha(POOL/'manifest.jsonl'))
    write_json(POOL/'qa.json',qa); write_json(RR/'finetune_pool_qa.json',qa); print(qa,flush=True)


if __name__=='__main__': main()
