"""Behavioral checks: geometry, leakage, AP caps, matching and empty/malformed inputs."""
import copy
import unittest
import numpy as np
from scripts.skin_multicondition_v1.common import LABELS, DATA
from scripts.skin_multicondition_v1.data.build import polygon_box, to_yolo, from_yolo, verify_split, verify_exports
from scripts.skin_multicondition_v1.evaluation.evaluator import (evaluate, validate_predictions, coco_metrics,
    fit_thresholds, inverse_letterbox, matched_events)


def fixture():
    gt=dict(images=[dict(id=1,width=1000,height=1000),dict(id=2,width=1000,height=1000)],
            annotations=[dict(id=1,image_id=1,category_id=1,bbox=[10,20,30,40],area=1200,iscrowd=0)],
            categories=[dict(id=i+1,name=n) for i,n in enumerate(LABELS)])
    pred=[dict(image_id=1,image_size=[1000,1000],predictions=[pbox([10,20,40,60])]),
          dict(image_id=2,image_size=[1000,1000],predictions=[])]
    return gt,pred


def pbox(box,score=.9,k=0):
    return dict(bbox_xyxy=box,detector_score=score,class_id=k,label=LABELS[k])


class Geometry(unittest.TestCase):
    def test_polygon_clipping_roundtrip(self):
        raw,box=polygon_box([[-1,2],[10,3],[8,20]],12,15)
        self.assertEqual(raw,[-1,2,10,20])
        self.assertEqual(box,[0,2,10,15])
        np.testing.assert_allclose(from_yolo(to_yolo(box,12,15),12,15),box)
        for pts in ([[1,1],[1,1],[1,1]],[[0,0],[float('nan'),1],[1,2]]):
            with self.assertRaises(ValueError):polygon_box(pts,10,10)

    def test_inverse_padding_landscape_portrait(self):
        for size,scale,pad in [([1000,500],1.28,[0,320]),([500,1000],1.28,[320,0])]:
            original=np.array([[10,20,200,300]])
            padded=original*scale+np.array([*pad,*pad])
            np.testing.assert_allclose(inverse_letterbox(padded,scale,pad,size),original)

    def test_leakage_rejected(self):
        rows=[dict(image_id=1,group_id='a',split='train',sha256='x'),dict(image_id=2,group_id='a',split='val',sha256='y')]
        with self.assertRaises(ValueError):verify_split(rows)
        rows[1].update(group_id='b',sha256='x')
        with self.assertRaises(ValueError):verify_split(rows)

    def test_real_exports(self):
        if not (DATA/'build.json').exists():self.skipTest('dataset not built')
        result=verify_exports()
        self.assertEqual(result['images'],275)
        self.assertEqual(result['boxes'],29624)


class Metrics(unittest.TestCase):
    def test_perfect_and_absent_class(self):
        gt,pred=fixture()
        m=evaluate(gt,pred)
        self.assertAlmostEqual(m['AP_primary'],1)
        self.assertIsNone(m['per_class']['nodule']['AP50_95'])
        self.assertEqual(m['per_class'][LABELS[0]]['TP'],1)
        self.assertIsNone(m['confusion']['matrix'][8][8])

    def test_shift_wrong_class_duplicate_empty(self):
        gt,pred=fixture()
        pred[0]['predictions']=[pbox([100,100,130,140])]
        self.assertEqual(evaluate(gt,pred)['AP_primary'],0)
        pred[0]['predictions']=[pbox([10,20,40,60],k=2)]
        m=evaluate(gt,pred)
        self.assertEqual(m['AP_primary'],0)
        self.assertEqual(m['confusion']['matrix'][0][2],1)
        pred[0]['predictions']=[pbox([10,20,40,60]),pbox([10,20,40,60],.8)]
        pred[1]['predictions']=[pbox([50,50,80,90],.7)]
        m=evaluate(gt,pred)
        self.assertEqual((m['per_class'][LABELS[0]]['TP'],m['per_class'][LABELS[0]]['FP']),(1,2))
        for r in pred:r['predictions']=[]
        m=evaluate(gt,pred)
        self.assertEqual(m['AP_primary'],0)
        self.assertEqual(m['per_class'][LABELS[0]]['FN'],1)

    def test_all_no_gt(self):
        gt,pred=fixture()
        gt['annotations']=[]
        # AP undefined; FP remains measurable.
        m=evaluate(gt,pred)
        self.assertIsNone(m['AP_primary'])
        self.assertEqual(m['FP_per_image'],.5)

    def test_dense_cap_changes_recall_and_matches_standard_summary(self):
        gt,pred=fixture()
        gt['annotations']=[]
        pred[0]['predictions']=[]
        for i in range(150):
            x,y=(i%15)*50,(i//15)*50
            gt['annotations'].append(dict(id=i+1,image_id=1,category_id=1,bbox=[x,y,20,20],area=400,iscrowd=0))
            pred[0]['predictions'].append(pbox([x,y,x+20,y+20],.9-i*.001))
        m=evaluate(gt,pred)
        self.assertAlmostEqual(m['AP_primary'],1)
        self.assertLess(m['coco_maxDets100']['AP50_95'],.68)
        # Direct standard summarize() crosscheck at maxDets100.
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
        import contextlib,io
        with contextlib.redirect_stdout(io.StringIO()):
            g=COCO();g.dataset=gt;g.createIndex()
            d=g.loadRes(validate_predictions(gt,pred))
            e=COCOeval(g,d,'bbox');e.evaluate();e.accumulate();e.summarize()
        self.assertAlmostEqual(m['coco_maxDets100']['AP50_95'],e.stats[0])

    def test_threshold_val_only_tie_and_score_groups(self):
        gt,pred=fixture()
        pred[0]['predictions'].append(pbox([10,20,40,60],.2))
        self.assertEqual(fit_thresholds(gt,pred,'val')[0],.9)
        with self.assertRaises(ValueError):fit_thresholds(gt,pred,'test')
        gt['annotations']=[]
        self.assertEqual(fit_thresholds(gt,pred,'val'),[1.]*8)

    def test_exact_F1_tie_prefers_higher_threshold(self):
        gt,pred=fixture()
        gt['annotations'].append(dict(id=2,image_id=1,category_id=1,bbox=[100,100,30,40],area=1200,iscrowd=0))
        pred[0]['predictions']=[pbox([10,20,40,60],.9),pbox([200,200,220,230],.8),
                                pbox([300,300,320,330],.8),pbox([100,100,130,140],.7)]
        self.assertEqual(fit_thresholds(gt,pred,'val')[0],.9)

    def test_missing_repeated_invalid_rejected(self):
        gt,pred=fixture()
        with self.assertRaises(ValueError):validate_predictions(gt,pred[:1])
        with self.assertRaises(ValueError):validate_predictions(gt,pred+[pred[0]])
        for field,value in [('class_id',8),('detector_score',float('nan')),('bbox_xyxy',[10,20,1,1]),('label','nodule')]:
            bad=copy.deepcopy(pred)
            bad[0]['predictions'][0][field]=value
            with self.assertRaises(ValueError):validate_predictions(gt,bad)

    def test_score_order_one_to_one(self):
        gt,pred=fixture()
        pred[0]['predictions']=[pbox([10,20,40,60],.3),pbox([10,20,40,60],.8)]
        events,n,_=matched_events(gt,pred,0)
        self.assertEqual(events,[(.8,1),(.3,0)])


if __name__=='__main__':unittest.main()
