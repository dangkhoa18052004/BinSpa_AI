"""D5 DSDH adapter checks. Runs only under .cache/skin_multicondition_v1/envs/dsdh (skipped elsewhere)."""
import importlib.util
import io
import pickle
import unittest

import numpy as np
import torch
import yaml

from scripts.skin_multicondition_v1.common import CONFIG

HAVE=importlib.util.find_spec('fvcore') is not None and importlib.util.find_spec('iopath') is not None


class _Evil:
    def __reduce__(self):
        import os
        return (os.system,('echo blocked',))


@unittest.skipUnless(HAVE,'detectron2 dependencies are installed only in the isolated D5 environment')
class Dsdh(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from scripts.skin_multicondition_v1.adapters.dsdh import DsdhAdapter
        torch.manual_seed(0)
        cfg=yaml.safe_load((CONFIG/'detectors/dsdh.yaml').read_text(encoding='utf-8'))
        cls.adapter=DsdhAdapter(cfg['recipe_A'])
        cls.model=cls.adapter.build(pretrained=True)

    def test_author_head_and_caps(self):
        m=self.model
        self.assertEqual(type(m.roi_heads).__name__,'My_StandardROIHeads')
        self.assertFalse(m.roi_heads.mask_on)
        self.assertEqual(m.roi_heads.num_classes,8)
        self.assertEqual(m.roi_heads.box_predictor_reg.test_topk_per_image,500)
        self.assertEqual(list(m.roi_heads.box_predictor_reg.test_score_thresh),[0.001])
        r=self.adapter.load_report
        self.assertEqual(r['missing_backbone_keys'],[])

    def test_chunked_iou_bit_identical_and_installed(self):
        from scripts.skin_multicondition_v1.adapters.dsdh import chunked_pairwise_iou, import_detectron2
        d2=import_detectron2()
        from detectron2.structures import pairwise_iou
        g=torch.Generator().manual_seed(0)
        for n,m in [(0,4),(3,9),(345,3001)]:
            xy=torch.rand(n,2,generator=g)*1200; a=d2.Boxes(torch.cat([xy,xy+torch.rand(n,2,generator=g)*80],1))
            xy=torch.rand(m,2,generator=g)*1200; b=d2.Boxes(torch.cat([xy,xy+torch.rand(m,2,generator=g)*80],1))
            self.assertTrue(torch.equal(chunked_pairwise_iou(a,b),pairwise_iou(a,b)))

    def test_streaming_matcher_exact(self):
        from scripts.skin_multicondition_v1.adapters.dsdh import StreamingMatcher, LazyIoU, import_detectron2
        d2=import_detectron2()
        from detectron2.structures import pairwise_iou
        orig=self.model.proposal_generator.anchor_matcher.matcher
        self.assertIs(d2.rpn.pairwise_iou,LazyIoU)
        g=torch.Generator().manual_seed(1)
        xy=torch.rand(5000,2,generator=g)*600; anchors=d2.Boxes(torch.cat([xy,xy+torch.rand(5000,2,generator=g)*60+4],1))
        xy=torch.rand(40,2,generator=g)*600; gt=torch.cat([xy,xy+torch.rand(40,2,generator=g)*30+2],1)
        gt=torch.cat([gt,gt[:3],torch.tensor([[2000.,2000,2010,2010]])])   # duplicate GTs + a GT overlapping no anchor
        for boxes in (gt,gt[:0],gt[:1]):
            ref_m,ref_l=orig(pairwise_iou(d2.Boxes(boxes),anchors))
            m,l=StreamingMatcher(orig,chunk=777)(LazyIoU(d2.Boxes(boxes),anchors))
            self.assertTrue(torch.equal(m,ref_m) and torch.equal(l,ref_l))

    def test_safe_unpickler(self):
        from scripts.skin_multicondition_v1.adapters.dsdh import _SafeUnpickler
        good=pickle.dumps({'blobs':{'conv1_w':np.ones((2,2),np.float32),'conv1_w_momentum':np.zeros(1)}})
        self.assertEqual(_SafeUnpickler(io.BytesIO(good)).load()['blobs']['conv1_w'].shape,(2,2))
        with self.assertRaises(pickle.UnpicklingError):
            _SafeUnpickler(io.BytesIO(pickle.dumps(_Evil()))).load()

    def test_losses_border_and_empty(self):
        self.model.train()
        boxes=torch.tensor([[0.,0.,12.,15.],[1260,1250,1280,1280],[400,400,460,470]])
        images=[torch.rand(3,640,640),torch.rand(3,640,640)]
        targets=[dict(boxes=boxes*0.5,labels=torch.tensor([0,5,7])),
                 dict(boxes=torch.zeros(0,4),labels=torch.zeros(0,dtype=torch.int64))]
        losses=self.adapter.losses(self.model,images,targets)
        self.assertTrue(losses and all(torch.isfinite(v) for v in losses.values()))
        sum(losses.values()).backward()
        self.model.zero_grad(set_to_none=True)
        self.model.eval()

    def test_predict_mapping(self):
        self.model.eval()
        with torch.no_grad():
            boxes,scores,classes=self.adapter.predict(self.model,torch.rand(3,640,427))
        self.assertEqual(self.adapter.last_input_shape,[1,3,640,448])
        self.assertLessEqual(len(scores),500)
        self.assertTrue(all(c in range(8) for c in classes))
        if len(scores):
            self.assertTrue((boxes[:,2]<=427+1e-3).all() and (boxes[:,3]<=640+1e-3).all())

    def test_lr_schedule_author_proportions(self):
        a=self.adapter
        self.assertAlmostEqual(a.lr_lambda(0,24,100),0.001)
        self.assertAlmostEqual(a.lr_lambda(200,24,100),1.0)
        self.assertAlmostEqual(a.lr_lambda(round(0.6154*2400),24,100),0.1)
        self.assertAlmostEqual(a.lr_lambda(2399,24,100),0.01)


if __name__=='__main__':unittest.main()
