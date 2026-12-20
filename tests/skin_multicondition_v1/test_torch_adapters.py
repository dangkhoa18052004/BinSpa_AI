"""Stage B checks for the shared torch harness, augmentation geometry and the D4 adapter."""
import io
import random
import unittest

import numpy as np
import torch

from scripts.skin_multicondition_v1.adapters.augment import (inverse_resize, letterbox_square, resize_long_side,
    scale_boxes, train_sample)
from scripts.skin_multicondition_v1.adapters.frcnn_v2 import FrcnnV2Adapter, DETECTION_SETTINGS
from scripts.skin_multicondition_v1.adapters.records import canonical_record
from scripts.skin_multicondition_v1.adapters.torch_harness import rng_state, restore_rng

RECIPE=dict(lr=0.01,momentum=0.9,weight_decay=1e-4,warmup_epochs=1,warmup_factor=0.001,final_lr_fraction=0.01)


class FakeRng:
    """Deterministic stand-in: affine scale, tx, ty from `values`; HSV gains 1; flip decided by `flip`."""
    def __init__(self, scale, tx, ty, flip):
        self.values=[scale,tx/1280,ty/1280]  # translation is sampled as a fraction of the canvas
        self.flip=flip

    def uniform(self, lo, hi, size=None):
        if size is not None:
            return np.zeros(size)  # HSV: r = 0*gain + 1
        return self._next(lo,hi)

    def _next(self, lo, hi):
        v=self.values.pop(0)
        if not lo<=v<=hi:
            raise AssertionError('fake value outside sampled range')
        return v

    def random(self):
        return 0. if self.flip else 1.


def bright_box(image):
    ys,xs=np.where(image[...,0]>200)
    return [xs.min(),ys.min(),xs.max()+1,ys.max()+1]


class Geometry(unittest.TestCase):
    def test_resize_inverse_roundtrip_per_axis(self):
        img=np.zeros((4600,3448,3),np.uint8)
        small,(sx,sy)=resize_long_side(img)
        self.assertEqual(small.shape[:2],(1280,960))
        boxes=np.array([[100.,200.,900.,4000.],[0,0,3448,4600]])
        np.testing.assert_allclose(inverse_resize(scale_boxes(boxes,sx,sy),sx,sy,(3448,4600)),boxes,atol=1e-9)
        clipped=inverse_resize([[-5,-5,2000,2000]],sx,sy,(3448,4600))
        self.assertTrue((clipped>=0).all() and clipped[0,2]<=3448 and clipped[0,3]<=4600)
        with self.assertRaises(ValueError):inverse_resize(boxes,0,1,(1,1))

    def test_affine_and_flip_boxes_follow_pixels(self):
        img=np.zeros((1280,960,3),np.uint8)
        img[300:500,100:260]=255
        box=np.array([[100,300,260,500]],float)
        for flip in (False,True):
            for scale,tx,ty in [(1.0,640,640),(1.2,672,610),(0.8,608,670)]:
                out,boxes,cls=train_sample(img,box,[3],FakeRng(scale,tx,ty,flip))
                self.assertEqual(out.shape,(1280,1280,3))
                self.assertEqual(cls.tolist(),[3])
                np.testing.assert_allclose(boxes[0],bright_box(out),atol=2.0)

    def test_letterbox_centered(self):
        img=np.zeros((1280,960,3),np.uint8)
        out,b=letterbox_square(img,[[0,0,960,1280]])
        self.assertEqual(out.shape,(1280,1280,3))
        np.testing.assert_allclose(b,[[160,0,1120,1280]])
        self.assertTrue((out[:,:160]==114).all())

    def test_box_pushed_out_is_dropped(self):
        img=np.zeros((1280,1280,3),np.uint8)
        # scale 1.2, shift -192/-128 px: corner box leaves the canvas and is clipped to zero area.
        out,boxes,cls=train_sample(img,np.array([[1250,0,1280,30.]]),[1],FakeRng(1.2,576,640,False))
        self.assertEqual(len(boxes),0)
        self.assertEqual(len(cls),0)


class Harness(unittest.TestCase):
    def test_rng_roundtrip_weights_only(self):
        aug=np.random.default_rng(42)
        random.seed(1); np.random.seed(2); torch.manual_seed(3)
        state=rng_state(aug)
        buf=io.BytesIO(); torch.save(dict(rng=state),buf); buf.seek(0)
        loaded=torch.load(buf,weights_only=True)['rng']
        expected=(random.random(),np.random.rand(),torch.rand(1).item(),aug.random())
        aug2=np.random.default_rng(0)
        random.seed(9); np.random.seed(9); torch.manual_seed(9)
        restore_rng(loaded,aug2)
        self.assertEqual((random.random(),np.random.rand(),torch.rand(1).item(),aug2.random()),expected)

    def test_lr_schedule(self):
        a=FrcnnV2Adapter(RECIPE)
        self.assertAlmostEqual(a.lr_lambda(0,24,100),0.001)
        self.assertAlmostEqual(a.lr_lambda(24,24,100),1.0)
        self.assertAlmostEqual(a.lr_lambda(2400,24,100),0.01)
        self.assertTrue(a.lr_lambda(1200,24,100)<1.0)


class FrcnnAdapter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.adapter=FrcnnV2Adapter(RECIPE)
        cls.model=cls.adapter.build(pretrained=False)

    def test_config_caps_and_classes(self):
        m=self.model
        self.assertEqual(m.roi_heads.box_predictor.cls_score.out_features,9)
        self.assertEqual(m.roi_heads.detections_per_img,500)
        self.assertEqual(m.roi_heads.score_thresh,0.001)
        self.assertEqual(m.rpn._post_nms_top_n['testing'],1000)
        self.assertEqual((m.transform.min_size,m.transform.max_size),((1280,),1280))
        self.assertEqual(DETECTION_SETTINGS['box_detections_per_img'],500)
        frozen={n.split('.')[0] for n,p in m.backbone.body.named_parameters() if not p.requires_grad}
        self.assertEqual(frozen,{'conv1','bn1','layer1'})

    def test_identity_internal_resize_and_predict_mapping(self):
        x=torch.rand(3,1280,960)
        images,_=self.model.transform([x])
        self.assertEqual(tuple(images.image_sizes[0]),(1280,960))
        self.model.eval()
        with torch.no_grad():
            boxes,scores,classes=self.adapter.predict(self.model,x)
        self.assertEqual(self.adapter.last_input_shape,[1,3,1280,960])
        self.assertTrue(all(c in range(8) for c in classes))
        self.assertLessEqual(len(scores),500)
        canonical_record(1,[960,1280],boxes.tolist(),scores,classes)

    def test_chunked_iou_bit_identical_and_installed(self):
        from torchvision.ops import box_iou
        from scripts.skin_multicondition_v1.adapters.frcnn_v2 import chunked_box_iou
        g=torch.Generator().manual_seed(0)
        for n,m in [(0,5),(1,7),(37,1000),(345,2049)]:
            xy=torch.rand(n,2,generator=g)*1200; a=torch.cat([xy,xy+torch.rand(n,2,generator=g)*80+0.5],1)
            xy=torch.rand(m,2,generator=g)*1200; b=torch.cat([xy,xy+torch.rand(m,2,generator=g)*80+0.5],1)
            self.assertTrue(torch.equal(chunked_box_iou(a,b),box_iou(a,b)))
        self.assertIs(self.model.rpn.box_similarity,chunked_box_iou)

    def test_background_never_emitted(self):
        class Stub(torch.nn.Module):
            def forward(self,images):
                return [dict(boxes=torch.zeros(1,4),scores=torch.ones(1),labels=torch.zeros(1,dtype=torch.int64))]
        with self.assertRaises(ValueError):
            self.adapter.predict(Stub(),torch.rand(3,64,64))

    def test_train_losses_finite_with_empty_target(self):
        self.model.train(); self.adapter.set_train_mode(self.model)
        bn=[m for m in self.model.backbone.body.modules() if isinstance(m,torch.nn.BatchNorm2d)]
        self.assertTrue(bn and all(not m.training for m in bn))
        images=[torch.rand(3,1280,1280),torch.rand(3,1280,1280)]
        targets=[dict(boxes=torch.tensor([[10.,10.,60.,80.],[100,100,140,150]]),labels=torch.tensor([0,7])),
                 dict(boxes=torch.zeros(0,4),labels=torch.zeros(0,dtype=torch.int64))]
        losses=self.adapter.losses(self.model,images,targets)
        self.assertEqual(set(losses),{'loss_classifier','loss_box_reg','loss_objectness','loss_rpn_box_reg'})
        self.assertTrue(all(torch.isfinite(v) for v in losses.values()))
        self.model.eval()


if __name__=='__main__':unittest.main()
