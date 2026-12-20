import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.skin_multicondition_v1.common import LABELS
from scripts.skin_multicondition_v1.recall_recovery import windows,tile_windows,to_parent,merge_predictions,read_bgr,coverage,operating
from scripts.skin_multicondition_v1.pipeline_ablation import fuse


def pred(box,c=0,score=.9):
    return dict(bbox_xyxy=box,class_id=c,label=LABELS[c],detector_score=score)


class Recovery(unittest.TestCase):
    def test_parent_sampler_balance_and_rng_restore(self):
        import torch
        from scripts.skin_multicondition_v1.train_recovery import ParentSampler
        rows=[dict(id=f'full_{i}',parent_image_id=i,kind='full') for i in range(190)]
        rows += [dict(id=f'tile_0_{i}',parent_image_id=0,kind='tile') for i in range(100)]
        rows += [dict(id='tile_1_0',parent_image_id=1,kind='tile')]
        g=torch.Generator().manual_seed(42); s=ParentSampler([r['id']+'.png' for r in rows],rows,g)
        state=g.get_state(); first=list(s); g.set_state(state); self.assertEqual(first,list(s))
        self.assertEqual(sum(i<190 for i in first),190)
        self.assertEqual(len(set(i for i in first if i<190)),190)
        counts=[0,0]
        for _ in range(20):
            for idx in s:
                if idx>=190: counts[rows[idx]['parent_image_id']]+=1
        self.assertLess(abs(counts[0]-counts[1])/sum(counts),.1)

    def test_tile_rejects_any_severely_cut_target(self):
        from scripts.skin_multicondition_v1.finetune_data import clipped_targets
        gt=[dict(box=[0,0,10,10],ann_id=1,cls=0),dict(box=[30,30,40,40],ann_id=2,cls=1)]
        labels,bad=clipped_targets(gt,(6,0,20,20))
        self.assertEqual(bad,[1]); self.assertEqual(len(labels),1)
        self.assertEqual(labels[0]['tile_box'],[0,0,4,10])
        labels,bad=clipped_targets(gt,(5,0,20,20))
        self.assertEqual(bad,[]); self.assertEqual(labels[0]['retained_fraction'],.5)

    def test_installed_head_really_expands_topk(self):
        import torch
        from ultralytics.nn.modules.head import Detect
        head=Detect(nc=8,ch=(32,64,128))
        scores=torch.linspace(.00001,.99,3000*8).reshape(1,3000,8)
        for cap in [500,1000,2000]:
            values,labels,anchors=head.get_topk_index(scores,cap)
            self.assertEqual(values.shape[1],cap)
            self.assertTrue(bool(torch.all(values[:,1:]<=values[:,:-1])))
            self.assertTrue(bool(torch.all((labels>=0)&(labels<8))))
            self.assertTrue(bool(torch.all(anchors<3000)))

    def test_tiles_cover_every_edge(self):
        self.assertEqual(windows(20,100),[(0,20)])
        ws=windows(301,100)
        self.assertEqual((ws[0][0],ws[-1][1]),(0,301))
        self.assertTrue(all(a[1]>=b[0] for a,b in zip(ws,ws[1:])))
        self.assertEqual(tile_windows(100,80,1280),[])

    def test_inverse_offset_clip_and_merge(self):
        box=to_parent([0,5,30,25],(70,20),(90,80))
        self.assertEqual(box,[70,25,90,45])
        ps=[pred([70,25,90,45]),pred(box,score=.8),pred(box,c=1,score=.7),pred([91,25,101,45],score=.6)]
        kept,n=merge_predictions(ps,500)
        self.assertEqual(n,3)  # same-class seam duplicate removed; other class and adjacent lesion retained
        self.assertEqual([p['class_id'] for p in kept],[0,1,0])
        self.assertEqual(len(merge_predictions(ps,2)[0]),2)

    def test_exif_and_colour(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'exif.jpg'; ex=Image.Exif(); ex[274]=6
            Image.new('RGB',(30,20),(255,0,0)).save(p,exif=ex)
            out=read_bgr(p)
            self.assertEqual(out.shape,(30,20,3))
            self.assertGreater(int(out[0,0,2]),240)

    def test_coverage_is_not_matching_recall(self):
        coco=dict(images=[dict(id=1,width=100,height=100)],annotations=[
            dict(id=1,image_id=1,category_id=1,bbox=[0,0,10,10]),
            dict(id=2,image_id=1,category_id=1,bbox=[1,0,10,10])])
        rs=[dict(image_id=1,image_size=[100,100],predictions=[pred([0,0,11,10])])]
        out=coverage(coco,rs)
        self.assertEqual(out['coverage']['0.5']['all'],1.)
        self.assertEqual(out['class_agnostic_one_to_one_recall']['0.5'],.5)

    def test_fusion_counts_and_label_score(self):
        rs=[dict(image_id=1,predictions=[pred([1,1,2,2],score=.25)]),dict(image_id=2,predictions=[])]
        q=np.zeros((1,8)); q[0,3]=1
        out=fuse(rs,q)
        self.assertEqual(out[0]['predictions'][0]['class_id'],3)
        self.assertEqual(out[0]['predictions'][0]['detector_score'],.5)
        self.assertEqual(out[1]['predictions'],[])
        with self.assertRaises(ValueError): fuse(rs,np.zeros((0,8)))


if __name__=='__main__': unittest.main()
