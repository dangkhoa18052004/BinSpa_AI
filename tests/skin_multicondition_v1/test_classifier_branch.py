"""P17/P18 checks: crop geometry, purity rule, OOF folds, crop dataset and classifier heads (CPU only)."""
import unittest

import numpy as np
import torch

from scripts.skin_multicondition_v1.common import DATA, read_json, read_jsonl
from scripts.skin_multicondition_v1.build_crops import crop_square, side_of, impure, PAD


class CropGeometry(unittest.TestCase):
    def test_centre_and_padding(self):
        img=np.zeros((100,200,3),np.uint8); img[40:60,90:110]=255
        out,box=crop_square(img,100,50,40,size=40)
        self.assertEqual(box,[80,30,120,70])
        self.assertTrue((out[10:30,10:30]==255).all() and (out[:10]==0).all())
        out,box=crop_square(img,5,5,40,size=40)          # top-left corner -> padded
        self.assertEqual(box,[-15,-15,25,25])
        self.assertTrue((out[0,0]==PAD).all() and (out[30,30]==0).all())

    def test_side_rule(self):
        self.assertEqual(side_of([0,0,10,20]),64)
        self.assertEqual(side_of([0,0,100,40]),200)

    def test_purity(self):
        gts=[dict(box=[0,0,10,10],cls=0,ann_id=1),dict(box=[1,1,11,11],cls=2,ann_id=2),dict(box=[50,50,60,60],cls=3,ann_id=3)]
        self.assertTrue(impure([0,0,10,10],0,gts,exclude=1))
        self.assertFalse(impure([50,50,60,60],3,gts,exclude=3))


class Folds(unittest.TestCase):
    def test_disjoint_train_only(self):
        f=read_json(DATA/'oof/folds.json')
        man={m['image_id']:m for m in read_jsonl(DATA/'manifest.jsonl')}
        imgs=[i for x in f['folds'] for i in x['images']]
        groups=[set(x['groups']) for x in f['folds']]
        self.assertEqual(len(imgs),len(set(imgs)))
        self.assertTrue(all(man[i]['split']=='train' for i in imgs))
        self.assertEqual(len(imgs),sum(m['split']=='train' for m in man.values()))
        self.assertFalse(groups[0]&groups[1] or groups[0]&groups[2] or groups[1]&groups[2])
        for k,x in enumerate(f['folds']):
            listed=(DATA/f'oof/fold{k}_train.txt').read_text(encoding='utf-8').split()
            self.assertFalse({int(p.rsplit('/',1)[1][:-4]) for p in listed}&set(x['images']))


class Classifier(unittest.TestCase):
    def test_dataset_and_heads(self):
        from scripts.skin_multicondition_v1.train_classifier import CropSet, build_model, macro_f1
        rows=[r for r in read_jsonl(DATA/'crops_v1/gt_jitter.jsonl')[:50] if r['status']=='used'][:4]
        x,y=CropSet(rows,True)[0]
        self.assertEqual((x.shape,x.dtype),(torch.Size([3,224,224]),torch.uint8))
        for arch in ['efficientnet_b0','swin_t']:
            m,_=build_model(arch,'IMAGENET1K_V1',pretrained=False)
            out=m(torch.rand(2,3,224,224)); out.sum().backward()
            self.assertEqual(tuple(out.shape),(2,8))
        f,per,_=macro_f1([0,0,1],[0,1,1])
        self.assertAlmostEqual(f,np.mean([2/3,2/3]))
        self.assertIsNone(per[5])


if __name__=='__main__':
    unittest.main()
