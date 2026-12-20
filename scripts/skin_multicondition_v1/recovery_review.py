"""RR03 evidence and deterministic review samples, separate from inference implementation."""
from collections import Counter, defaultdict
import numpy as np
from PIL import Image, ImageDraw

from .common import DATA, REPORT, LABELS, now, read_json, read_jsonl, write_json, write_csv
from .error_analysis import classify_errors, gt_by_image, size_bin
from .recall_recovery import RR, CFG, capped, read_bgr


def bootstrap(base,candidate):
    manifest={str(r['image_id']):r for r in read_jsonl(DATA/'manifest.jsonl')}
    groups=defaultdict(list)
    for iid in base: groups[manifest[iid]['group_id']].append(iid)
    ids=sorted(groups); rng=np.random.default_rng(2026); vals=[]
    for _ in range(1000):
        sampled=rng.choice(ids,len(ids),replace=True)
        den=sum(base[i]['GT'] for g in sampled for i in groups[g])
        vals.append(sum(candidate[i]['TP']-base[i]['TP'] for g in sampled for i in groups[g])/den)
    ci=np.percentile(vals,[2.5,97.5]).tolist()
    return dict(unit='inferred group, not verified patient',groups=len(ids),repeats=1000,seed=2026,
                recall_delta_CI95=ci,contains_zero=ci[0]<=0<=ci[1],note='Conditional on val-fitted thresholds; does not remove selection optimism')


def main():
    selection=read_json(RR/'inference_selection.json'); choice=selection['selected']; cfg=read_json(CFG)
    coco=read_json(DATA/'coco/val.json'); ims={i['id']:i for i in coco['images']}
    key=f"{choice['profile']}_cap{choice['cap']}"
    detail=read_json(RR/'profiles'/f'{key}_metrics.json'); base=read_json(RR/'profiles/B0_cap500_metrics.json')
    write_json(RR/'inference_bootstrap.json',bootstrap(base['per_image'],detail['per_image']))
    profiles=[]
    for p in (RR/'profiles').glob('*_metrics.json'):
        d=read_json(p)
        if d['profile'] in ['B5','B6'] and d['point']: profiles.append(d)
    best_tile=max(profiles,key=lambda d:d['point']['micro_recall']) if profiles else None
    cov_gain=None
    if best_tile:
        ref='B2' if best_tile['cap']==2000 else 'B1' if best_tile['cap']==1000 else 'B0'
        reference=read_json(RR/'profiles'/f"{ref}_cap{best_tile['cap']}_metrics.json")
        cov_gain=best_tile['proposal']['coverage']['0.5']['lt8px']-reference['proposal']['coverage']['0.5']['lt8px']
    aspiration=choice.get('recall_gain',0)>=.05 and detail['size_recall']['lt8px']-base['size_recall']['lt8px']>=.10
    decision=dict(at=now(),technical_geometry_tests='17 tests PASS; rr_core_tests.log',
                  candidate_tile=best_tile['profile'] if best_tile else None,tile_small_coverage_gain_same_cap=cov_gain,
                  aspiration_reached=aspiration,trigger_a=(cov_gain is not None and cov_gain>=.05 and not aspiration),
                  trigger_b='PENDING_VISUAL_QA',status='PENDING_VISUAL_QA',
                  note='Only source annotation visibility/geometry can be reviewed by agent; no clinical relabeling.')
    write_json(RR/'finetune_eligibility.json',decision)
    records=capped(read_jsonl(RR/'predictions'/f"{choice['profile']}.jsonl"),choice['cap'])
    gtrows,fprows=classify_errors(coco,records,detail['point']['thresholds']); gts=gt_by_image(coco)
    samples=[]; buckets=defaultdict(list); pos=0
    for r in records:
        for g in gts[r['image_id']]:
            e=gtrows[pos]; pos+=1
            assert e['image_id']==r['image_id'] and e['cls']==g['cls']
            if e['kind']=='TP': continue
            bucket=(g['cls'],'FN_small' if e['size']=='lt8px' else 'FN_large')
            buckets[bucket].append(dict(image_id=r['image_id'],annotation_id=g['ann_id'],class_id=g['cls'],
                                       bbox=g['box'],error_kind=e['kind'],review_kind=bucket[1],source='GT',status='review_candidate'))
    recmap={r['image_id']:r for r in records}
    for fp in fprows:
        candidates=[p for p in recmap[fp['image_id']]['predictions'] if p['class_id']==fp['cls'] and p['detector_score']==fp['score']]
        if not candidates: continue
        p=candidates[0]
        kind='FP_unannotated' if fp['kind']=='background' else 'FP_merge_or_class'
        buckets[(fp['cls'],kind)].append(dict(image_id=fp['image_id'],annotation_id=-1,class_id=fp['cls'],
            bbox=p['bbox_xyxy'],error_kind=fp['kind'],review_kind=kind,source='prediction',status='review_candidate_not_confirmed_negative'))
    # Fixed round-robin selection by class/error/ID, maximum 80; no medical labels changed.
    for values in buckets.values(): values.sort(key=lambda r:(r['image_id'],r['annotation_id']))
    for index in range(80):
        for bucket in sorted(buckets):
            if index<len(buckets[bucket]) and len(samples)<80: samples.append(buckets[bucket][index])
    fields=['image_id','annotation_id','class_id','bbox','error_kind','review_kind','source','status']
    write_csv(RR/'label_review_candidates.csv',samples,fields)
    out=RR/'qa'; out.mkdir(exist_ok=True)
    recmap={r['image_id']:r for r in records}
    previews=[]
    for iid in cfg['qa_image_ids']:
        im=ims[iid]; image=Image.fromarray(read_bgr(DATA/im['file_name'])[:,:,::-1]); image.thumbnail((850,850)); draw=ImageDraw.Draw(image)
        sx,sy=image.width/im['width'],image.height/im['height']
        for g in gts[iid]: draw.rectangle([g['box'][0]*sx,g['box'][1]*sy,g['box'][2]*sx,g['box'][3]*sy],outline='lime',width=1)
        for p in recmap[iid]['predictions']:
            if p['detector_score']>=detail['point']['thresholds'][p['class_id']]:
                b=p['bbox_xyxy']; draw.rectangle([b[0]*sx,b[1]*sy,b[2]*sx,b[3]*sy],outline='red',width=1)
        canvas=Image.new('RGB',(850,900),'white'); canvas.paste(image,(0,35)); ImageDraw.Draw(canvas).text((8,8),f"Val {iid} / {key}: GT green; kept predictions red",fill='black')
        canvas.save(out/f'{iid}.jpg'); previews.append(canvas)
    montage=Image.new('RGB',(850*len(previews),900),'white')
    for i,im in enumerate(previews): montage.paste(im,(850*i,0))
    montage.save(out/'overview.jpg')
    # Review crops preserve original pixels before resizing; show one annotated target per panel.
    sheet=Image.new('RGB',(8*240,10*270),'white'); draw=ImageDraw.Draw(sheet); cache={}
    for i,s in enumerate(samples):
        iid=s['image_id']
        if iid not in cache: cache[iid]=Image.fromarray(read_bgr(DATA/ims[iid]['file_name'])[:,:,::-1])
        b=s['bbox']; side=max(128,4*max(b[2]-b[0],b[3]-b[1])); cx=(b[0]+b[2])/2; cy=(b[1]+b[3])/2
        x0,y0=round(cx-side/2),round(cy-side/2); side=round(side)
        crop=cache[iid].crop((x0,y0,x0+side,y0+side)).resize((240,240))
        d=ImageDraw.Draw(crop); d.rectangle([(b[0]-x0)*240/side,(b[1]-y0)*240/side,(b[2]-x0)*240/side,(b[3]-y0)*240/side],outline='lime',width=2)
        x,y=(i%8)*240,(i//8)*270; sheet.paste(crop,(x,y)); draw.text((x+2,y+240),f"{iid} ann{s['annotation_id']} c{s['class_id']} {s['review_kind']}",fill='black')
    sheet.save(out/'review_candidates.jpg')
    text=['# RR03 remaining errors','',f"Selected inference candidate: {key}.",
          f"GT error counts: {detail['gt_error_counts']}",f"FP error counts: {detail['fp_error_counts']}",
          f"Size recall: {detail['size_recall']}",f"Fine-tune trigger A: {decision['trigger_a']}; small-lesion coverage gain at matched cap: {cov_gain}.",
          'Visual QA pending. Contact-sheet targets are source annotations; none are clinically relabeled.',
          'FP counts use source annotation completeness, which is unverified.']
    (RR/'remaining_errors.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    (RR/'baseline_error_analysis.md').write_text('# RR01 baseline errors\n\n'
        f"Predict-profile B0, per-class val max-F1 thresholds, FP budget {base['FP_budget']} per image.\n"
        f"GT errors: {base['gt_error_counts']}\nFP errors: {base['fp_error_counts']}\n"
        f"Size recall (fixed 1280 cohorts): {base['size_recall']}\n"
        'Full class/group/coverage counts are in profiles/B0_cap500_metrics.json. Native-val P16 remains unchanged.\n',encoding='utf-8')
    print('RR03 evidence ready; visual QA required',decision,flush=True)


if __name__=='__main__': main()
