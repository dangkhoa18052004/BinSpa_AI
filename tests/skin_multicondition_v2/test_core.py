import unittest
from collections import Counter
import numpy as np
import torch
from scripts.skin_multicondition_v2.virtual_data import ParentSampler
from scripts.skin_multicondition_v2.data import target_window
from scripts.skin_multicondition_v1.finetune_data import clipped_targets
from scripts.skin_multicondition_v1.recall_recovery import merge_predictions,to_parent
from ultralytics.utils.nms import non_max_suppression


class V2Core(unittest.TestCase):
    def rows(self):
        rows=[dict(kind='full',tile_size=0,parent_image_id=i,weight=1) for i in range(190)]
        for size in [1280,1920]:
            for parent,n in [(0,1),(1,100)]:
                rows += [dict(kind='tile',tile_size=size,parent_image_id=parent,weight=1+(i%3)) for i in range(n)]
        return rows

    def test_mixture_parent_balance_and_rng_restore(self):
        rows=self.rows();gen=torch.Generator().manual_seed(42);sampler=ParentSampler(rows,gen,'M');counts=Counter()
        for _ in range(40):
            ids=list(sampler);mix=Counter(rows[i]['tile_size'] for i in ids)
            self.assertEqual(mix,Counter({0:190,1280:95,1920:95}))
            counts.update(rows[i]['parent_image_id'] for i in ids if rows[i]['kind']=='tile')
        self.assertLess(abs(counts[0]-counts[1]),500)
        state=gen.get_state();a=list(sampler);gen.set_state(state);self.assertEqual(a,list(sampler))

    def test_whole_crop_rejection_preserves_visible_target(self):
        gt=[dict(box=[0,0,10,10],ann_id=1,cls=0),dict(box=[15,0,25,10],ann_id=2,cls=1)]
        labels,bad=clipped_targets(gt,(0,0,17,10))
        self.assertEqual(bad,[2]);self.assertEqual(len(labels),2)
        self.assertEqual(labels[1]['retained_fraction'],.2)

    def test_target_jitter_keeps_target_and_bounds(self):
        rng=np.random.default_rng(2026);windows=[target_window([1500,1400,1520,1420],3000,3000,1280,rng) for _ in range(20)]
        self.assertGreater(len(set(windows)),1)
        for x,y,xx,yy in windows:
            self.assertTrue(0<=x<=1500<1520<=xx<=3000 and 0<=y<=1400<1420<=yy<=3000)

    def test_dense_nms_preserves_neighbor_and_cross_class(self):
        # xywh raw one-to-many output: exact duplicate, nearby lesion, cross-class overlap.
        pred=torch.zeros(1,12,4);pred[0,:4]=torch.tensor([[10,10,18,10],[10,10,10,10],[10,10,10,10],[10,10,10,10]])
        pred[0,4,:3]=torch.tensor([.9,.8,.7]);pred[0,5,3]=.6
        out=non_max_suppression(pred,.001,.7,max_det=2000,nc=8,max_nms=100000,max_time_img=60,end2end=False)[0]
        self.assertEqual(len(out),3);self.assertEqual(sorted(out[:,5].tolist()),[0,0,1])

    def test_inverse_mapping_and_merge(self):
        a=to_parent([2,3,12,13],(100,200),(1000,1000));self.assertEqual(a,[102,203,112,213])
        ps=[dict(bbox_xyxy=a,class_id=k,detector_score=s) for k,s in [(0,.9),(0,.8),(1,.7)]]
        merged,_=merge_predictions(ps,2000);self.assertEqual(len(merged),2)


if __name__=='__main__':unittest.main()
