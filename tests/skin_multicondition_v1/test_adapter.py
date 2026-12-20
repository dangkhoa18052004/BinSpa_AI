import unittest
import tempfile
from pathlib import Path
import torch
from ultralytics.nn.modules.head import Detect
from scripts.skin_multicondition_v1.common import LABELS
from scripts.skin_multicondition_v1.adapters.yolo import canonical_record, CommonValidator
from scripts.skin_multicondition_v1.evaluation.evaluator import validate_predictions


class AdapterTests(unittest.TestCase):
    def test_standalone_validation_preserves_rectangular_profile(self):
        with tempfile.TemporaryDirectory() as d:
            validator=CommonValidator(save_dir=Path(d),args={'rect':False,'imgsz':1280,'nms':False})
            self.assertTrue(validator.args.rect)

    def test_collapsed_clipped_box_logged_not_emitted(self):
        r=canonical_record(1,[400,600],[[400,10,400,20],[10,10,20,20]],[.9,.8],[1,2])
        self.assertEqual(len(r['predictions']),1)
        self.assertEqual(len(r['rejected_predictions']),1)
        self.assertIn('non_positive_area',r['rejected_predictions'][0]['reason'])
        with self.assertRaises(ValueError):canonical_record(1,[400,600],[[0,0,float('nan'),1]],[.5],[0])

    def test_dense_head_not_stuck_at_default_300(self):
        head=Detect(nc=8,ch=(16,32,64))
        head.max_det=500
        head.eval()
        # Real head postprocess with more than 300 viable anchors.
        raw=torch.rand(1,1000,12)
        result=head.postprocess(raw)
        self.assertEqual(tuple(result.shape),(1,500,6))
        self.assertTrue(((result[:,:,5]>=0)&(result[:,:,5]<8)).all())

    def test_all_canonical_classes_original_coordinates(self):
        records=[canonical_record(7,[400,600],[[1,2,20,30]]*8,[.75]*8,list(range(8)))]
        gt=dict(images=[dict(id=7,width=400,height=600)],annotations=[],
                categories=[dict(id=i+1,name=n) for i,n in enumerate(LABELS)])
        results=validate_predictions(gt,records)
        self.assertEqual([r['category_id'] for r in results],list(range(1,9)))
        self.assertEqual([p['label'] for p in records[0]['predictions']],LABELS)
        self.assertEqual(results[0]['bbox'],[1,2,19,28])
        with self.assertRaises(ValueError):canonical_record(7,[400,600],[[1,2,3,4]],[.5],[.5])


if __name__=='__main__':unittest.main()
