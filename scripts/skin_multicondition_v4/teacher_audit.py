import torch
import numpy as np
from PIL import Image,ImageDraw
from .common import *
from .data import dataset,batch_for
from .kd import Teacher,load_model,forward_features,gt_boxes

def main():
    task(4,'IN_PROGRESS','Fixed training subset, decoded one2one teacher, B0 thresholds')
    torch.set_num_threads(4)
    ds=dataset(False);subset=read_json(CONFIG/'teacher_subset.json')['ids'];rows=[];total={k:0 for k in PROTECTED};gt={k:0 for k in PROTECTED};shapes=None
    with gpu_session('teacher_audit'):
        teacher=Teacher('cuda');outdir=REPORT/'teacher_overlays';outdir.mkdir(exist_ok=True)
        for index,r in enumerate(ds.rows):
            if r['kind']!='full' or r['parent_image_id'] not in subset:continue
            batch=batch_for(ds,[dict(pool_index=index,augmentation_seed=0)],'cuda')
            with torch.autocast('cuda',dtype=torch.float16):features,rois,classes,idx,hits,pred=teacher(batch)
            shapes=[list(f.shape) for f in features]
            counts={k:int((classes==k).sum()) for k in PROTECTED};support={k:int((batch['cls']==k).sum()) for k in PROTECTED}
            for k in PROTECTED:total[k]+=counts[k];gt[k]+=support[k]
            rows.append(dict(parent_id=r['parent_image_id'],matched=counts,GT=support,annotation_ids=batch['ann_id'][idx].tolist(),cap_hits=hits,decoded_shape=list(pred.shape)))
            if sum(counts.values()) and len(list(outdir.glob('*.jpg')))<8:
                pixels=(batch['img'][0].detach().cpu().permute(1,2,0).numpy()*255).astype('uint8');im=Image.fromarray(pixels);draw=ImageDraw.Draw(im)
                for box,k in zip(rois[:,1:].cpu().tolist(),classes.cpu().tolist()):draw.rectangle(box,outline={4:'red',6:'cyan',7:'yellow'}[k],width=2)
                im.resize((768,768)).save(outdir/f"train_{r['parent_image_id']}.jpg")
        immutable=teacher.verify()
        audit=read_json(REPORT/'architecture_loss_audit.json');audit.update(observed_feature_shapes=shapes,observed_strides=[1280/s[-1] for s in shapes],teacher_decoding='local Detect.forward(end2end=True) + postprocess, verified Bx2000x6')
        write_json(REPORT/'architecture_loss_audit.json',audit)
    result=dict(at=now(),status='PASS' if all(total.values()) else 'BLOCKED_RECIPE',subset=subset,GT=gt,matched=total,rows=rows,teacher_state_sha256=immutable,weights_sha256=sha(WEIGHTS),subset_sha256=sha(CONFIG/'teacher_subset.json'),thresholds=THRESHOLDS,IoU=.5,cap=2000,aligned=True)
    write_json(REPORT/'teacher_coverage.json',result);task(4,'DONE' if result['status']=='PASS' else 'BLOCKED','teacher_coverage.json; teacher_overlays/')
    print(result['status'],total,flush=True)
    assert result['status']=='PASS','BLOCKED_RECIPE: at least one protected class has no valid teacher ROI'

if __name__=='__main__':main()
