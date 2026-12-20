"""D2 RT-DETRv2-S adapter checks (official code, CPU, random init; pretrained load checked in the pilot)."""
import unittest

import torch
import yaml

from scripts.skin_multicondition_v1.common import CONFIG
from scripts.skin_multicondition_v1.adapters.rtdetrv2 import RtdetrV2Adapter
from scripts.skin_multicondition_v1.adapters.records import canonical_record


class RtdetrV2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cfg=yaml.safe_load((CONFIG/'detectors/rtdetrv2_s.yaml').read_text(encoding='utf-8'))
        cls.adapter=RtdetrV2Adapter(cfg['recipe_A'])
        cls.model=cls.adapter.build(pretrained=False)

    def test_v2_architecture_and_caps(self):
        m=self.model
        self.assertEqual(type(m.decoder).__name__,'RTDETRTransformerv2')
        self.assertEqual(type(m.backbone).__name__,'PResNet')
        self.assertEqual(len(m.decoder.decoder.layers),3)
        self.assertEqual((m.decoder.num_queries,m.decoder.num_classes),(500,8))
        self.assertEqual(self.adapter.postprocessor.num_top_queries,500)
        self.assertIsNone(m.decoder.eval_spatial_size)
        self.assertEqual(self.adapter.criterion.num_classes,8)

    def test_predict_padding_and_mapping(self):
        self.model.eval()
        x=torch.rand(3,1280,854)
        with torch.no_grad():
            boxes,scores,classes=self.adapter.predict(self.model,x)
        self.assertEqual(self.adapter.last_input_shape,[1,3,1280,864])
        self.assertEqual(len(scores),500)
        self.assertTrue(all(c in range(8) for c in classes))
        # Sigmoid cxcywh can extend past the padded input (x2=cx+w/2>1); inverse_resize clips to the original.
        self.assertTrue(torch.isfinite(torch.as_tensor(boxes)).all())
        self.assertTrue((boxes[:,:2]>=-1280).all())
        from scripts.skin_multicondition_v1.adapters.augment import inverse_resize
        orig=inverse_resize(boxes,854/3416,1280/5120,(3416,5120))
        r=canonical_record(1,[3416,5120],orig.tolist(),scores,classes)
        self.assertEqual(len(r['predictions'])+len(r['rejected_predictions']),500)

    def test_postprocess_label_identity_no_coco_remap(self):
        # Pilot _01 failed: coco_detection.yml remap_mscoco_category=True turned label k into COCO id k+1.
        pp=self.adapter.postprocessor
        self.assertFalse(pp.remap_mscoco_category)
        logits=torch.full((1,500,8),-10.)
        logits[0,0,0]=5.; logits[0,1,7]=4.; logits[0,2,3]=3.
        boxes=torch.tensor([[.5,.5,.2,.2]]).repeat(1,500,1)
        res=pp(dict(pred_logits=logits,pred_boxes=boxes),torch.tensor([[100.,200.]]))[0]
        self.assertEqual(res['labels'][:3].tolist(),[0,7,3])
        self.assertTrue(torch.allclose(res['boxes'][0],torch.tensor([40.,80.,60.,120.]),atol=1e-4))

    def test_losses_finite_dense_and_empty(self):
        self.model.train(); self.adapter.set_train_mode(self.model)
        n=345
        xy=torch.rand(n,2)*1200
        dense=torch.cat([xy,xy+torch.rand(n,2)*60+2],1).clamp(max=1280)
        images=[torch.rand(3,1280,1280),torch.rand(3,1280,1280)]
        targets=[dict(boxes=dense,labels=torch.randint(0,8,(n,))),
                 dict(boxes=torch.zeros(0,4),labels=torch.zeros(0,dtype=torch.int64))]
        losses=self.adapter.losses(self.model,images,targets)
        self.assertTrue({'loss_vfl','loss_bbox','loss_giou'}<=set(losses))
        self.assertTrue(any(k.endswith('_dn_0') for k in losses))
        self.assertTrue(all(torch.isfinite(v) for v in losses.values()))
        self.model.eval()


if __name__=='__main__':unittest.main()
