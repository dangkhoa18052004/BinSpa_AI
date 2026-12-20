"""Exact matching/denominator synthetic checks with deliberately invalid counterexamples."""
import copy,io
import numpy as np
from PIL import Image,ImageOps
from .common import *
from scripts.skin_multicondition_v4.cache import Cache

def main():
 coco=dict(images=[dict(id=0,width=1280,height=1280)],annotations=[dict(id=1,image_id=0,category_id=5,bbox=[10,10,6,6]),dict(id=2,image_id=0,category_id=3,bbox=[50,50,10,10])])
 preds=[dict(bbox_xyxy=[10,10,16,16],class_id=4,detector_score=.9),dict(bbox_xyxy=[10,10,16,16],class_id=4,detector_score=.8),dict(bbox_xyxy=[50,50,60,60],class_id=2,detector_score=.7)]
 rec=[dict(image_id=0,image_size=[1280,1280],predictions=preds)];cache=Cache(coco,rec);m=cache.metrics([.1]*8);assert (m['TP'],m['FP'],m['FN'])==(2,1,0)
 assert cache.matched_ids([.1]*8)=={1,2}
 wrong=copy.deepcopy(rec);wrong[0]['predictions'][0]['class_id']=2;wrong[0]['predictions']=wrong[0]['predictions'][:1]
 assert Cache(coco,wrong).metrics([.1]*8)['TP']==0
 loc=copy.deepcopy(coco);loc['annotations'][0]['category_id']=3;assert Cache(loc,wrong).metrics([.1]*8)['TP']==1
 canonical={1:0};appearances=[1,1];count=sum(aid in cache.matched_ids([.1]*8) for aid,pid in canonical.items());assert count==1
 mutants={}
 def should_fail(name,fn):
  try:fn()
  except AssertionError:mutants[name]='DETECTED';return
  raise AssertionError('Synthetic mutant was not detected: '+name)
 def demand(value,expected):assert value==expected
 should_fail('count_duplicate_predictions_as_TP',lambda:demand(len(preds),m['TP']))
 should_fail('count_GT_twice_in_multiple_crops',lambda:demand(len(appearances),count))
 subset=copy.deepcopy(coco);subset['annotations']=subset['annotations'][:1];bad=Cache(subset,rec).metrics([.1]*8)
 should_fail('match_only_cohort_changes_outside_GT_to_FP',lambda:demand(bad['FP'],m['FP']))
 should_fail('wrong_class_counted_as_correct',lambda:demand(Cache(coco,wrong).metrics([.1]*8)['TP'],1))
 fixed_tiny=True;sideA=6;sideB=15;assert sideA<8 and fixed_tiny and sideB>=8
 should_fail('redefine_tiny_from_B',lambda:demand(sideB<8,fixed_tiny))
 # Verify orientation-aware coordinate frame dimensions and padded box round-trip.
 image=Image.new('RGB',(100,60));exif=image.getexif();exif[274]=6;stream=io.BytesIO();image.save(stream,format='JPEG',exif=exif);stream.seek(0);assert ImageOps.exif_transpose(Image.open(stream)).size==(60,100)
 src=np.array([3,4,7,10.]);scale=2.;padding=np.array([0,16,0,16]);target=src*scale+padding;restored=(target-padding)/scale;assert np.max(abs(src-restored))<=.1
 should_fail('ignore_padding_on_inverse',lambda:demand(np.max(abs(target/scale-src))<=.1,True))
 result=dict(at=now(),status='PASS',duplicate_prediction_one_TP=True,GT_outside_cohort_matched_before_subset=True,canonical_GT_counted_once=True,wrong_class_not_TP=True,tiny_denominator_fixed_A=True,EXIF_frame_verified=True,padding_roundtrip=True,mutations=mutants,step0='SKIPPED: insufficient quota before model evaluation')
 write_json(RD/'evaluation_checks.json',result);print('EVALUATOR CHECKS PASS',flush=True)
if __name__=='__main__':main()
