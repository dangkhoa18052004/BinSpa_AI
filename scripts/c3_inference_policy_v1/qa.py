"""Meaningful CPU selector/constraint tests with synthetic proposals only."""
from .common import *
from .backend import *
from .selector import source_budget,identity
from .search import additional,T1,diagnostics
import copy
import inspect

def pred(i,source,score=.8,cid=0):
    x=(i%60)*20;y=(i//60)*20
    return dict(source=source,raw_index=i,class_id=cid,label=LABELS[cid],detector_score=score,bbox_xyxy=[x,y,x+8,y+8],tile_id=0)

def main():
    assert_locked();assert not (RF/'selector_tests.json').exists()
    with session('CPU_synthetic_selector_and_constraints_QA') as check:
        checks={};p=[pred(i,'NB2',.9) for i in range(1000)]+[pred(i,'B0',.1,4) for i in range(200)]
        before=copy.deepcopy(p);keep=list(range(len(p)))
        a,meta=source_budget(p,keep,1);b,_=source_budget(p,keep,1)
        assert a==b and len(a)==500 and meta['selected_B0']==63 and meta['selected_main']==437 and p==before
        assert len(set(identity(p[i]) for i in a))==500
        checks['deterministic_ties_identity_scores']=True
        a,meta=source_budget(p,keep,2);assert meta['selected_B0']==125 and meta['selected_main']==375
        checks['exact_quotas_C3_C2']=True
        p=[pred(i,'NB2') for i in range(700)]+[pred(i,'B0',.1,4) for i in range(5)]
        a,m=source_budget(p,list(range(len(p))),2);assert m['selected_B0']==5 and m['selected_main']==495 and m['unused_budget_redistributed']==120
        p=[pred(i,'NB2') for i in range(10)]+[pred(i,'B0',.1,4) for i in range(600)]
        a,m=source_budget(p,list(range(len(p))),1);assert m['selected_B0']==490 and m['selected_main']==10 and len(a)==500
        p=[pred(i,'NB2') for i in range(10)]+[pred(i,'B0',.1,4) for i in range(7)]
        a,m=source_budget(p,list(range(len(p))),1);assert len(a)==17
        checks['unused_budget_both_directions_and_under500']=True
        p=[pred(i,'NB2',.9) for i in range(2500)]+[pred(i,'B0',.1,4) for i in range(10)]
        keep,cap,old=merge_trace(p);new,m=source_budget(p,keep,1)
        repeated=merge_trace(p);assert (keep,cap,old)==repeated
        assert not any(p[i]['source']=='B0' for i in cap) and sum(p[i]['source']=='B0' for i in new)==10
        assert any(i not in set(cap) for i in new)
        checks['S1_uses_full_NMS_not_cap2000']=True
        routed=select(dict(NB2=[pred(0,'NB2',cid=0),pred(1,'NB2',cid=4),pred(2,'NB2',cid=7)],FT2=[],B0=[pred(0,'B0',cid=4),pred(1,'B0',cid=7)]),'C3')
        selected,_=source_budget(routed,list(range(len(routed))),1)
        assert all((routed[i]['source']=='B0')==(routed[i]['class_id']==4) for i in selected)
        checks['source_class_routing_preserved']=True
        assert set(inspect.signature(source_budget).parameters)=={'predictions','nms_indices','number_B0_classes'}
        rejected=False
        try:source_budget([pred(1,'B0'),pred(1,'B0')],[0,1],1)
        except AssertionError:rejected=True
        assert rejected
        checks['no_GT_or_threshold_input_duplicate_identity_rejected']=True
        im=dict(id=900001,width=1280,height=1280);coco=dict(images=[im],categories=[dict(id=i+1,name=l) for i,l in enumerate(LABELS)],annotations=[dict(id=1,image_id=im['id'],category_id=1,bbox=[10,10,6,6],area=36,iscrowd=0)])
        pp=[dict(pred(0,'NB2',.9),bbox_xyxy=[10,10,16,16]),dict(pred(1,'NB2',.8),bbox_xyxy=[40,40,46,46])]
        rr=[dict(image_id=im['id'],image_size=[1280,1280],predictions=pp)];cache=Cache(coco,rr)
        reference=cache.metrics([.9]*8);gridout=RF/'qa/T0'
        r0=historical_search.search(coco,rr,cache,cache,[im['id']],[],gridout,{4:.22})
        r1=T1(coco,cache,cache,[im['id']],[],RF/'qa/T1',gridout/'grids.json',reference)
        assert r1['status']=='FEASIBLE_POINT_FOUND' and r1['thresholds'][4]==.22 and r1['grid_sha256']==r0['grid_sha256']
        assert r1['fit_metrics']['precision']==1 and r1['fit_metrics']['FP']==0
        gt,sz=cache.denominators([im['id']]);counts=cache.counts([1.]*8,[im['id']])
        v,mat,names,targets,unsupported=additional(counts[None],gt,1,reference)
        assert v[0]>0 and np.isfinite(mat).all() and 4 in unsupported and 7 in unsupported
        zero=np.zeros((1,8,6),int);emptyref=dict(precision=0.,FP_per_image=0.,per_class=[dict(recall=None) for _ in range(8)])
        v,mat,_,_,u=additional(zero,np.zeros(8,int),1,emptyref);assert v[0]==0 and len(u)==8 and np.isfinite(mat).all()
        checks['T1_same_grid_starts_fixed4_feasible_priority']=True
        checks['no_GT_and_no_predictions_defined']=True
        assert not torch.cuda.is_initialized();check()
        write_json(RF/'selector_tests.json',dict(at=now(),status='PASS',checks=checks,synthetic_only=True,CUDA_initialized=False,checkpoint_loads=0))
        print('SELECTOR_AND_T1_QA_PASS',flush=True)

if __name__=='__main__':main()
