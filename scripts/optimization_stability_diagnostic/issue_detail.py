"""Concrete matching-boundary example for the sole changed canonical M canvas target."""
import numpy as np
from PIL import Image, ImageDraw
from .common import *
from scripts.context_detail_diagnostic.scoring import canvas_coco
from scripts.skin_multicondition_v4.cache import Cache
from scripts.skin_multicondition_v1.evaluation.evaluator import iou
from scripts.small_lesion_scale_diagnostic_shifted.evaluation import occurrence


def main():
    with session('cpu','matching_boundary_minimal_example'):
        manifest=read_json(D2R/'paired_manifest.json');t=read_json(RD/'panel_manifest.json')['runtime_cases'][0]
        pid=t['pair_id'];oid=occurrence(pid,t['annotation_id']);pair=manifest['pairs'][pid]
        coco=canvas_coco([pair]);box=next(a['tile_box'] for a in pair['A']['annotations'] if a['annotation_id']==t['annotation_id'])
        detail={};records={}
        for mode in ['rebuild_cache','loaded_cache']:
            allrec=read_jsonl(RD/'runtime_cache_reproduction/canvas'/f'M1000_{mode}_AplusB'/'predictions.jsonl')
            r=allrec[pid];records[mode]=r;cache=Cache(coco,[r]);events={e['prediction_index']:e for e in cache.events}
            near=[]
            for j,p in enumerate(r['predictions']):
                if p['class_id']!=t['class_id']:continue
                overlap=float(iou([box],[p['bbox_xyxy']])[0,0])
                if overlap>=.3:
                    near.append(dict(index=j,score=p['detector_score'],bbox=p['bbox_xyxy'],IoU_to_target=overlap,
                        origin_view=p['origin_view'],origin_index=p['origin_index'],matched_gt=events[j]['gt_id'],matched_this_target=events[j]['gt_id']==oid))
            detail[mode]=sorted(near,key=lambda p:(not p['matched_this_target'],-p['score']))
        write_json(RD/'matching_boundary_example.json',dict(target=t,target_canvas_box=box,occurrence_id=oid,models=detail))
        # Only the SAME prediction origin that matches at operating threshold on the reference.
        chosen=next(p for p in detail['rebuild_cache'] if p['matched_this_target'] and p['score']>=.1)
        from scripts.skin_multicondition_v1.recall_recovery import read_bgr
        assert sha(pair['A']['source'])==pair['A']['source_sha256']
        original=Image.fromarray(read_bgr(pair['A']['source'])[:,:,::-1].copy()).crop(tuple(pair['A']['window']))
        x,y,xx,yy=box;side=max(100,2.5*max(xx-x,yy-y));cx=(x+xx)/2;cy=(y+yy)/2
        left=max(0,min(original.width-side,cx-side/2));top=max(0,min(original.height-side,cy-side/2));crop=(int(left),int(top),int(left+side),int(top+side))
        sheet=Image.new('RGB',(1000,560),'#222222');d=ImageDraw.Draw(sheet)
        for col,mode in enumerate(['rebuild_cache','loaded_cache']):
            p=next(p for p in records[mode]['predictions'] if p['origin_view']==chosen['origin_view'] and p['origin_index']==chosen['origin_index'])
            pic=original.copy();draw=ImageDraw.Draw(pic);draw.rectangle(box,outline='red',width=2);draw.rectangle(p['bbox_xyxy'],outline='lime',width=1)
            pic=pic.crop(crop).resize((500,500));sheet.paste(pic,(500*col,0))
            overlap=float(iou([box],[p['bbox_xyxy']])[0,0]);d.text((col*500+5,510),f"{mode} ID {t['annotation_id']} IoU {overlap:.8f}",fill='white');d.text((col*500+5,530),f"same origin {chosen['origin_view']}/{chosen['origin_index']}, same score {p['detector_score']}",fill='white')
        sheet.save(RD/'panel_runtime_issue/issue_zoom.jpg')
    print('MATCHING BOUNDARY EVIDENCE SAVED')


if __name__=='__main__':main()
