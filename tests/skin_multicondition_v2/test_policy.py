import unittest
from unittest.mock import patch
import numpy as np
from ultralytics.cfg import get_cfg
from scripts.skin_multicondition_v2.virtual_data import VirtualDataset
from scripts.skin_multicondition_v2.chain import pick
from scripts.skin_multicondition_v2.runtime import Engine
from scripts.skin_multicondition_v2.common import LABELS


class V2Policy(unittest.TestCase):
    def test_close_recall_prefers_latency_but_failed_rule_is_excluded(self):
        def row(recall,p95,keep=True):return dict(point=dict(micro_recall=recall),keep=keep,latency_ms=dict(p95=p95),mean_passes=10,parameters=100)
        options=[('fast',row(.43,600)),('slower',row(.438,900)),('invalid',row(.6,100,False))]
        self.assertEqual(pick(options)[0],'fast')
        self.assertIsNone(pick([('failed',row(.5,1,False))]))

    def test_tile_transform_retains_subpixel_target_without_second_crop(self):
        rows=[dict(id='synthetic_tile',kind='tile',tile_size=1920,parent_image_id=1,source='unused',window=[0,0,1920,1920],
                   annotations=[dict(class_id=0,tile_box=[10,10,10.2,10.2])],weight=1)]
        hyp=get_cfg(overrides=dict(mosaic=0.,mixup=0.,copy_paste=0.,fliplr=.5,hsv_h=.015,hsv_s=.3,hsv_v=.2))
        ds=VirtualDataset(rows,img_path='virtual',imgsz=1280,cache=False,augment=True,hyp=hyp,rect=False,batch_size=1,
                          stride=32,data=dict(names=dict(enumerate(LABELS)),nc=8),task='detect')
        with patch('scripts.skin_multicondition_v2.virtual_data.read_bgr',return_value=np.zeros((1920,1920,3),np.uint8)):
            out=ds[0]
        self.assertEqual(len(out['cls']),1);self.assertTrue((out['bboxes'][0,2:]>0).all())
        self.assertAlmostEqual(float(out['bboxes'][0,2]),.2/1920,places=7)

    def test_runtime_preserves_uncertain_status_and_v2_metadata(self):
        engine=Engine.__new__(Engine);engine.bundle=dict(thresholds=[.5]*8,version='skin_multicondition_v2',quality_outcome='INCONCLUSIVE')
        engine.raw_predict=lambda img:dict(image_size=[10,10],predictions=[dict(class_id=2,bbox_xyxy=[0,0,4,4],detector_score=.2)])
        out=engine.analyze(np.zeros((10,10,3),np.uint8))
        self.assertEqual(out['status'],'uncertain');self.assertEqual(out['predictions'],[])
        self.assertEqual(out['policy_version'],'v2_val_frozen');self.assertEqual(out['model_version'],'skin_multicondition_v2')


if __name__=='__main__':unittest.main()
