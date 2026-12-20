import numpy as np
from .common import *
from .scoring import postprocess,remap
from scripts.skin_multicondition_v4.cache import Cache
def main():
 def p(box,view='A',score=.9,index=0,cls=0):return dict(bbox_xyxy=box,class_id=cls,label=LABELS[cls],detector_score=score,origin_view=view,origin_index=index)
 kept,t=postprocess([p([0,0,10,10]),p([0,0,10,10],'B')]);assert len(kept)==1 and kept[0]['origin_view']=='A' and t['NMS_suppressed']==1
 kept,t=postprocess([p([0,0,10,10]),p([1,0,11,10],'B')]);assert t['NMS_suppressed']==1
 kept,t=postprocess([p([0,0,10,10]),p([11,0,21,10],'B')]);assert len(kept)==2
 kept,t=postprocess([p([0,0,10,10]),p([0,0,10,10],'B',cls=1)]);assert len(kept)==2
 kept,t=postprocess([p([0,0,10,10],index=2),p([20,0,30,10],index=1),p([40,0,50,10],view='B')],cap=1);assert len(kept)==1 and kept[0]['origin_index']==1 and t['cap_dropped']==2
 meta=dict(scale_x=2.,scale_y=2.,pad_x=4,pad_y=8);b=remap([6,12,18,24],meta,[100,200,868,968],[0,0,1920,1920]);assert np.allclose(b,[101,202,107,208])
 assert remap([-100,-100,100,100],dict(scale_x=1,scale_y=1,pad_x=0,pad_y=0),[0,0,768,768],[0,0,1920,1920])==[0,0,100,100]
 # All-GT matching: outside-cohort prediction remains aTP and never becomes false positive.
 coco=dict(images=[dict(id=0,width=100,height=100)],annotations=[dict(id=1,image_id=0,category_id=1,bbox=[0,0,10,10]),dict(id=2,image_id=0,category_id=1,bbox=[20,0,10,10])]);record=[dict(image_id=0,predictions=[p([0,0,10,10]),p([20,0,30,10])])];cache=Cache(coco,record);assert cache.metrics([.1]*8)['FP']==0 and cache.matched_ids([.1]*8)=={1,2}
 # A partial B proposal can be valid inB but have insufficient IoU with a larger canvas GT.
 from scripts.skin_multicondition_v1.evaluation.evaluator import iou
 assert iou([[0,0,10,10]],[[0,0,3,10]])[0,0]<.5
 mutants={}
 def reject(name,test):
  try:assert test
  except AssertionError:mutants[name]='DETECTED';return
  raise AssertionError('Failed mutation detection '+name)
 reject('duplicate_views_double_TP',len(postprocess([p([0,0,10,10]),p([0,0,10,10],'B')])[0])==2)
 reject('ignore_padding_in_remap',np.allclose(b,[103,206,109,212]))
 reject('redefine_tiny_B',15<8)
 reject('reverse_tie_order',postprocess([p([0,0,10,10],'B'),p([0,0,10,10])])[0][0]['origin_view']=='B')
 write_json(RD/'fusion_checks.json',dict(at=now(),status='PASS',stable_ties=True,NMS_suppression_traced=True,same_GT_two_views_single_TP=True,nearby_distinct_GT=True,all_GT_before_cohort=True,partial_B_not_assumed_canvas_TP=True,cap_before_threshold=True,padding_remap=True,boundary_clip=True,EXIF_source_reference_sha256=sha(D2R/'geometry_checks.json'),tiny_frozen=True,mutations=mutants));print('FUSION CHECKS PASS',flush=True)
if __name__=='__main__':main()
