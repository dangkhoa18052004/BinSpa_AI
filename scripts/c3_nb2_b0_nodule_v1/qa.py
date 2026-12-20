"""CPU-only synthetic checks for the configured routing, shared cap and tiny metrics."""
from .common import *
from .run import select,merge,historical_search,Cache
from .tiny import tiny_ap,operating_tiny
import torch

def pred(cid,score,box,source='NB2',index=0):
    return dict(class_id=cid,label=LABELS[cid],detector_score=score,bbox_xyxy=box,tile_id=0,source=source,raw_index=index)

def main():
    assert_locked();assert not (RF/'qa_checks.json').exists()
    with session('synthetic_CPU_QA') as check:
        raw=dict(NB2=[pred(0,.9,[0,0,10,10]),pred(4,.9,[20,20,30,30]),pred(7,.9,[40,40,50,50])],
            FT2=[pred(0,.9,[0,0,10,10],'FT2')],B0=[pred(4,.8,[20,20,30,30],'B0'),pred(7,.8,[40,40,50,50],'B0')])
        c3=select(raw,'C3');b=select(raw,'NB2_control')
        assert [(p['source'],p['class_id']) for p in c3]==[('NB2',0),('NB2',7),('B0',4)]
        assert [(p['source'],p['class_id']) for p in b]==[('NB2',0),('B0',4),('B0',7)]
        im=dict(id=99999,width=1280,height=1280)
        many=[pred(0,.9,[float((j%23)*40),float((j//23)*40),float((j%23)*40+10),float((j//23)*40+10)],index=j) for j in range(501)]
        many.append(pred(4,.1,[1100,1100,1120,1120],'B0'))
        rec,tr=merge(im['id'],im,many)
        assert len(rec['predictions'])==500 and not any(p['class_id']==4 for p in rec['predictions'])
        coco=dict(images=[im],categories=[dict(id=k+1,name=lab) for k,lab in enumerate(LABELS)],annotations=[
            dict(id=1,image_id=im['id'],category_id=1,bbox=[10,10,6,6],area=36,iscrowd=0),
            dict(id=2,image_id=im['id'],category_id=1,bbox=[40,40,12,12],area=144,iscrowd=0),
            dict(id=3,image_id=im['id'],category_id=1,bbox=[60,60,8,8],area=64,iscrowd=0)])
        rr=[dict(image_id=im['id'],image_size=[1280,1280],predictions=[pred(0,.9,[10,10,16,16]),pred(0,.9,[40,40,52,52]),pred(0,.9,[60,60,68,68]),pred(0,.8,[80,80,86,86])])]
        ap=tiny_ap(coco,rr);cache=Cache(coco,rr);th={im['id']:[.5]*8};tiny=operating_tiny(cache,th,[im['id']])
        assert ap['GT']==1 and ap['AP50_95']>=1-1e-12
        assert tiny['GT']==tiny['TP']==tiny['FP_predicted_tiny']==1 and tiny['precision']==.5
        result=historical_search.search(coco,rr,cache,cache,[im['id']],[],RF/'qa/synthetic_fixed_search',{4:.22814941})
        assert result['thresholds'][4]==.22814941 and result['fixed_thresholds']=={4:.22814941}
        assert not torch.cuda.is_initialized();check()
        write_json(RF/'qa_checks.json',dict(at=now(),status='PASS',synthetic_only=True,routing_exact=True,global_cap_shared_no_B0_quota=True,
            tiny_8px_boundary_excluded=True,tiny_operating_precision_formula=True,inherited_search_fixed4_only=True,CUDA_initialized=False,checkpoint_loads=0))
        print('CPU_QA_PASS',flush=True)

if __name__=='__main__':main()
