"""P20/P21: frozen historical test and report-only robustness; never fit thresholds here."""
import argparse
import io
from collections import defaultdict
import cv2
import numpy as np
from PIL import Image,ImageDraw

from .common import ROOT, DATA, REPORT, LABELS, now, sha, read_json, read_jsonl, write_json, jsonl, gpu_lock
from .recall_recovery import RR, capped, read_bgr
from .candidate_runtime import CandidateEngine
from .evaluation.evaluator import evaluate, matched_events


def verify_bundle():
    gate=read_json(RR/'gate.json'); assert gate['execution_status']=='COMPLETE', 'P20 waits for RR06'
    path=RR/'selected_bundle_manifest.json'; b=read_json(path)
    assert gate['bundle_sha256']==sha(path) and b['status']=='FROZEN_BEFORE_TEST'
    assert sha(b['weights'])==b['weights_sha256'] and sha(DATA/'manifest.jsonl')==b['dataset_manifest_sha256']
    assert sha(RR/'selected_thresholds.json')==b['thresholds_sha256']
    assert sha(DATA/'coco/test.json')==b['test_annotations_sha256']
    for name,digest in b['code_hashes'].items(): assert sha(ROOT/name)==digest, f'Frozen source changed: {name}'
    return b


def uncertainty(coco,records,thresholds):
    groups={r['image_id']:r['group_id'] for r in read_jsonl(DATA/'manifest.jsonl')}; counts=defaultdict(lambda:np.zeros((8,3),int))
    byid={r['image_id']:r for r in records}
    for im in coco['images']:
        one=dict(coco,images=[im],annotations=[a for a in coco['annotations'] if a['image_id']==im['id']])
        for k in range(8):
            events,n,_=matched_events(one,[byid[im['id']]],k,thresholds); tp=sum(hit for _,hit in events)
            counts[groups[im['id']]][k]+=np.array([tp,len(events)-tp,n])
    vals=list(counts.values()); rng=np.random.default_rng(2026); recall=[]; f1=[]
    for _ in range(1000):
        c=sum((vals[i] for i in rng.integers(0,len(vals),len(vals))),np.zeros((8,3),int))
        recall.append(c[:,0].sum()/c[:,2].sum())
        f1.append(np.mean([2*tp/(tp+fp+n) for tp,fp,n in c if n]))
    return dict(unit='inferred group, not verified patient',groups=len(vals),repeats=1000,seed=2026,
                micro_recall_CI95=np.percentile(recall,[2.5,97.5]).tolist(),macro_F1_CI95=np.percentile(f1,[2.5,97.5]).tolist(),
                limitation='Conditional on frozen model/thresholds; does not remove source/domain or historical exposure limitations')


def test():
    b=verify_bundle(); out=REPORT/'final_evaluation'; out.mkdir(exist_ok=True)
    assert not (out/'test_metrics.json').exists(), 'Historical test already recorded; no silent rerun/tuning'
    # Replay validation predictions before the first test-image/model interaction.
    det=read_json(RR/'detector_selection.json')
    reference=RR/'classifier'/f"{b['classifier_run_id']}_predictions.jsonl" if b['classifier_run_id'] else det['predictions']
    expected={r['image_id']:r for r in capped(read_jsonl(reference),b['output_cap'])}
    parity=[]
    with gpu_lock('P20_frozen_historical_test'):
        engine=CandidateEngine(RR/'selected_bundle_manifest.json')
        for im in read_json(DATA/'coco/val.json')['images'][:3]:
            actual=engine.raw_predict(read_bgr(DATA/im['file_name']),im['id'])['predictions']; ref=expected[im['id']]['predictions']
            assert len(actual)==len(ref)
            assert [p['class_id'] for p in actual]==[p['class_id'] for p in ref]
            boxdiff=float(np.max(np.abs(np.array([p['bbox_xyxy'] for p in actual])-np.array([p['bbox_xyxy'] for p in ref])))) if actual else 0.
            scorediff=max((abs(x['detector_score']-y['detector_score']) for x,y in zip(actual,ref)),default=0.)
            assert boxdiff<.01 and scorediff<1e-4, 'Runtime parity failed; do not read test'
            parity.append(dict(image_id=im['id'],box_max_abs=boxdiff,score_max_abs=scorediff))
        write_json(out/'runtime_parity.json',dict(at=now(),status='PASS',images=parity))
        coco=read_json(DATA/'coco/test.json'); records=[]
        for im in coco['images']: records.append(engine.raw_predict(read_bgr(DATA/im['file_name']),im['id']))
        # Real API route integration on one labeled validation image, with the same engine instance.
        from api.candidates.skin_multicondition_v1.server import create_app
        im=read_json(DATA/'coco/val.json')['images'][0]
        response=create_app(engine).test_client().post('/analyze',data={'image':(io.BytesIO((DATA/im['file_name']).read_bytes()),'sample.jpg')})
        assert response.status_code==200 and response.json['image_size']==[im['width'],im['height']]
        write_json(out/'candidate_api_integration.json',dict(at=now(),status='PASS',HTTP_status=response.status_code,image_id=im['id'],
                   response_state=response.json['status'],prediction_count=len(response.json['predictions'])))
    jsonl(out/'test_predictions.jsonl',records)
    metrics=evaluate(coco,capped(records,500),b['thresholds'],cap=500)
    deploy=metrics if b['output_cap']==500 else evaluate(coco,records,b['thresholds'],cap=b['output_cap'])
    write_json(out/'test_metrics.json',dict(at=now(),split='historical_test',test_images=len(records),test_GT=len(coco['annotations']),
               bundle_sha256=sha(RR/'selected_bundle_manifest.json'),predictions_sha256=sha(out/'test_predictions.jsonl'),
               thresholds_sha256=b['thresholds_sha256'],AP500=metrics,deploy=deploy,uncertainty=uncertainty(coco,records,b['thresholds']),
               threshold_refitting=False,selection_after_test=False))
    print('P20 historical test complete; no tuning allowed',flush=True)


def robustness():
    b=verify_bundle(); assert (REPORT/'final_evaluation/test_metrics.json').exists()
    out=REPORT/'robustness'; out.mkdir(exist_ok=True)
    assert not (out/'summary.json').exists(), 'Preserve robustness history'
    coco=read_json(DATA/'coco/val.json'); details={}; selfies=[]
    detector=read_json(RR/'detector_selection.json')
    baseline=(read_json(RR/'aux_selection.json')['details'][b['classifier_run_id']]
              if b['classifier_run_id'] else detector['metrics'])
    transforms={'brightness_065':lambda img:np.clip(img.astype(float)*.65,0,255).astype(np.uint8),
                'blur_sigma12':lambda img:cv2.GaussianBlur(img,(5,5),1.2),
                'jpeg_q45':lambda img:cv2.imdecode(cv2.imencode('.jpg',img,[cv2.IMWRITE_JPEG_QUALITY,45])[1],cv2.IMREAD_COLOR)}
    with gpu_lock('P21_frozen_bundle_robustness'):
        engine=CandidateEngine(RR/'selected_bundle_manifest.json')
        for name,transform in transforms.items():
            records=[engine.raw_predict(transform(read_bgr(DATA/im['file_name'])),im['id']) for im in coco['images']]
            jsonl(out/f'{name}.jsonl',records)
            details[name]=evaluate(coco,capped(records,500),b['thresholds'],cap=500)
            print(now(),name,details[name]['AP_primary'],flush=True)
        for path in sorted((ROOT/'test_img').glob('*')):
            if path.suffix.lower() not in ['.jpg','.jpeg','.png','.webp']: continue
            try: image=read_bgr(path)
            except Exception as exc:
                selfies.append(dict(file=path.name,status='technical_error',error=type(exc).__name__)); continue
            result=engine.analyze(image)
            selfies.append(dict(file=path.name,sha256=sha(path),status=result['status'],prediction_count=len(result['predictions']),
                                summary=result['summary'],accuracy=None,development_exposure='existing test_img; potentially previously viewed'))
            im=Image.fromarray(image[:,:,::-1]); w,h=im.size; im.thumbnail((1000,1000)); d=ImageDraw.Draw(im)
            for p in result['predictions']:
                x,y,xx,yy=p['bbox_xyxy'];d.rectangle([x*im.width/w,y*im.height/h,xx*im.width/w,yy*im.height/h],outline='yellow',width=2)
            im.save(out/f'selfie_{path.stem}.jpg')
    write_json(out/'summary.json',dict(at=now(),bundle_sha256=sha(RR/'selected_bundle_manifest.json'),split='val_perturbations',
               variants=details,selfies=selfies,thresholds_fixed=True,used_for_selection=False,
               reference=dict(AP500=baseline['AP500']['AP50_95'],macro_F1=baseline['point']['macro_F1']),
               deltas={name:dict(AP500=m['AP_primary']-baseline['AP500']['AP50_95'],
                                macro_F1=m['macro_F1']-baseline['point']['macro_F1']) for name,m in details.items()},
               limitation='Labeled perturbations are not an independent real-selfie cohort. Unlabeled selfie outputs have no accuracy/recall estimate.'))
    (REPORT/'selfie_qualitative.md').write_text('# Selfie qualitative check\n\nExisting local test_img files, potentially previously viewed during development.\n'
        'Outputs are illustrative only; no accuracy/precision/recall or clinical label verification. No images uploaded externally.\n'
        '\n'.join(f"- {s['file']}: {s['status']}; predictions={s.get('prediction_count','N/A')}" for s in selfies)+'\n',encoding='utf-8')
    print('P21 report-only robustness complete',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--stage',choices=['test','robustness'],required=True); args=parser.parse_args()
    test() if args.stage=='test' else robustness()
