"""D3 RF-DETR Small adapter checks. Runs only under .cache/skin_multicondition_v1/envs/rfdetr (skipped elsewhere)."""
import importlib.util
import unittest

import torch
import yaml

from scripts.skin_multicondition_v1.common import CONFIG

HAVE=importlib.util.find_spec('rfdetr') is not None


@unittest.skipUnless(HAVE,'rfdetr is installed only in the isolated D3 environment')
class RfdetrSmall(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from scripts.skin_multicondition_v1.adapters.rfdetr import RfdetrSmallAdapter
        torch.manual_seed(0)
        cfg=yaml.safe_load((CONFIG/'detectors/rfdetr_s.yaml').read_text(encoding='utf-8'))
        cls.adapter=RfdetrSmallAdapter(cfg['recipe_A'])
        cls.model=cls.adapter.build(pretrained=True)

    def test_config_and_pretrained_load(self):
        mc=self.adapter.mc
        self.assertEqual((mc.num_classes,mc.resolution,mc.positional_encoding_size,mc.num_queries,mc.num_select),(8,1280,80,300,500))
        self.assertEqual(self.model.class_embed.out_features,9)
        r=self.adapter.load_report
        self.assertGreater(r['tensors_changed_by_load'],0.9*r['tensors'])
        self.assertEqual(self.adapter.postprocess.num_select,500)

    def test_predict_rect_mapping_and_cap(self):
        self.model.eval()
        with torch.no_grad():
            boxes,scores,classes=self.adapter.predict(self.model,torch.rand(3,1280,854))
        self.assertEqual(self.adapter.last_input_shape,[1,3,1280,864])
        self.assertEqual(len(scores),500)
        self.assertTrue(all(c in range(8) for c in classes))
        self.assertTrue(torch.isfinite(torch.as_tensor(boxes)).all())

    def test_postprocess_label_identity(self):
        logits=torch.full((1,300,8),-10.)
        logits[0,0,0]=5.; logits[0,1,7]=4.
        res=self.adapter.postprocess(dict(pred_logits=logits,pred_boxes=torch.tensor([[.5,.5,.2,.2]]).repeat(1,300,1)),
                                     torch.tensor([[200,100]]))[0]
        self.assertEqual(res['labels'][:2].tolist(),[0,7])
        self.assertTrue(torch.allclose(res['boxes'][0],torch.tensor([40.,80.,60.,120.]),atol=1e-3))

    def test_losses_and_param_groups(self):
        self.model.train(); self.adapter.set_train_mode(self.model)
        n=40
        xy=torch.rand(n,2)*600
        images=[torch.rand(3,640,640),torch.rand(3,640,640)]
        targets=[dict(boxes=torch.cat([xy,xy+torch.rand(n,2)*30+2],1),labels=torch.randint(0,8,(n,))),
                 dict(boxes=torch.zeros(0,4),labels=torch.zeros(0,dtype=torch.int64))]
        losses=self.adapter.losses(self.model,images,targets)
        self.assertTrue(losses and all(torch.isfinite(v) for v in losses.values()))
        opt=self.adapter.optimizer(self.model,self.adapter.recipe['lr'])
        lrs=sorted({g['lr'] for g in opt.param_groups})
        self.assertGreater(len(lrs),2)  # layer-wise decay produced distinct learning rates
        n_opt=sum(p.numel() for g in opt.param_groups for p in g['params'])
        self.assertEqual(n_opt,sum(p.numel() for p in self.model.parameters() if p.requires_grad))
        self.model.eval()


if __name__=='__main__':unittest.main()
