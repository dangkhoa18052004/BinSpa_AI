import unittest
from unittest.mock import patch
import numpy as np
import torch
from types import SimpleNamespace
from scripts.skin_multicondition_v1.candidate_runtime import CandidateEngine
from scripts.skin_multicondition_v1.final_evaluation import verify_bundle


class CandidatePolicy(unittest.TestCase):
    def engine(self,predictions):
        engine=CandidateEngine.__new__(CandidateEngine)
        engine.bundle=dict(thresholds=[.5]*8,version='fixture',quality_outcome='INCONCLUSIVE')
        engine.raw_predict=lambda img:dict(image_size=[20,10],predictions=predictions)
        return engine

    def test_never_force_a_low_score_label_or_clean_skin_claim(self):
        image=np.zeros((10,20,3),np.uint8)
        out=self.engine([]).analyze(image)
        self.assertEqual(out['status'],'no_detection'); self.assertEqual(out['assigned_label_fraction'],0.)
        out=self.engine([dict(class_id=2,bbox_xyxy=[0,0,5,5],detector_score=.3)]).analyze(image)
        self.assertEqual(out['status'],'uncertain'); self.assertEqual(out['predictions'],[])
        self.assertEqual(out['summary'],dict(acne=0,melasma=0,scar=0))

    def test_summary_and_detail_use_same_multigroup_predictions(self):
        out=self.engine([dict(class_id=c,bbox_xyxy=[0,0,5,5],detector_score=.8) for c in [2,5,6]]).analyze(np.zeros((10,20,3),np.uint8))
        self.assertEqual(out['status'],'processed'); self.assertEqual(out['summary'],dict(acne=1,melasma=1,scar=1))
        self.assertEqual(len(out['predictions']),3); self.assertEqual(out['assigned_label_fraction'],1.)

    def test_test_gate_stops_before_bundle_or_test_read(self):
        with patch('scripts.skin_multicondition_v1.final_evaluation.read_json',return_value={'execution_status':'NEEDS_FIX'}) as reader:
            with self.assertRaises(AssertionError): verify_bundle()
            self.assertEqual(reader.call_count,1)

    def test_fused_runtime_preserves_evaluator_score_order(self):
        engine=CandidateEngine.__new__(CandidateEngine)
        engine.bundle=dict(profile=dict(imgsz=1280,cap=2000,tile=0),output_cap=500)
        boxes=SimpleNamespace(xyxy=torch.tensor([[0.,0.,4.,4.],[5.,5.,9.,9.]]),
                              conf=torch.tensor([.9,.8]),cls=torch.tensor([0.,1.]))
        engine.model=SimpleNamespace(predict=lambda *args,**kwargs:[SimpleNamespace(boxes=boxes)])
        engine.classifier=object()
        probabilities=np.array([[.2,.15,.15,.1,.1,.1,.1,.1],[.01,.9,.02,.02,.02,.01,.01,.01]])
        with patch('scripts.skin_multicondition_v1.candidate_runtime.classify_boxes',return_value=probabilities):
            rows=engine.raw_predict(np.zeros((10,10,3),np.uint8))['predictions']
        self.assertEqual([p['class_id'] for p in rows],[1,0])
        self.assertGreater(rows[0]['detector_score'],rows[1]['detector_score'])


if __name__=='__main__': unittest.main()
