import gc
import numpy as np
import torch
from .common import *
from scripts.skin_multicondition_v2.inference import Predictor,AuditedPredictor
from scripts.optimization_stability_diagnostic.precision_v1.inference import decode_guard
from scripts.skin_multicondition_v4.cache import Cache
from scripts.skin_multicondition_v1.evaluation.evaluator import coco_metrics,validate_predictions
from scripts.skin_multicondition_v1.recall_recovery import capped

class CorrectedPredictor(Predictor):
    def __init__(self,weights,profile):
        super().__init__(weights,profile)
        args={**self.model.overrides,'conf':.001,'batch':1,'save':False,'mode':'predict','rect':True,'embed':None,
            'imgsz':profile['imgsz'],'max_det':profile['cap'],'nms':profile['head']=='one2many','iou':.7,'agnostic_nms':False,'quantize':16,'device':'0','verbose':False}
        self.model.predictor=AuditedPredictor(overrides=args,_callbacks=self.model.callbacks)
        self.model.predictor.setup_model(model=self.model.model,verbose=False)
    def raw_predict(self,img,image_id=0):
        events=[]
        actual=self.model.predictor.model.model
        with decode_guard(actual,events):record,trace=super().raw_predict(img,image_id)
        assert self.model.predictor.model.model is actual and len(events)>=len(trace['passes'])
        assert len(record['predictions'])<=500
        trace['decode_cache']=events;trace['internal_cap']=2000;trace['output_cap']=500
        return record,trace

def infer(name,weights,deadline):
    out=RD/'validation'/name;assert not (out/'metrics.json').exists()
    cfg=read_json(CD/'protocol.json');coco=read_json(DATA/'coco/val.json');predictor=CorrectedPredictor(weights,cfg['profile'])
    records=[];traces=[];times=[];torch.cuda.reset_peak_memory_stats()
    for im in coco['images']:
        assert time.monotonic()<deadline-30
        t=time.monotonic();r,trace=predictor.predict(im);torch.cuda.synchronize();times.append(time.monotonic()-t)
        records.append(r);traces.append(dict(image_id=im['id'],**trace))
        if len(records)%10==0:print('VAL',name,len(records),'/40',flush=True)
    # Reload-independent first-image check uses the same fixed profile and wrapper.
    first=coco['images'][0];again,_=predictor.predict(first)
    assert again==records[0]
    jsonl(out/'predictions.jsonl',records);jsonl(out/'passes.jsonl',traces)
    cache=Cache(coco,records);ap=coco_metrics(coco,validate_predictions(coco,records,500),500)
    m=dict(at=now(),weights=str(weights),weights_sha256=sha(weights),predictions_sha256=sha(out/'predictions.jsonl'),profile=cfg['profile'],internal_cap=2000,output_cap=500,
        fixed_historical_thresholds=THRESHOLDS,fixed_metrics=cache.metrics(THRESHOLDS),AP50=ap['AP50'],AP500=ap['AP50_95'],AP_per_class=ap.get('per_class'),
        mean_passes=float(np.mean([len(t['passes']) for t in traces])),first_call_included_latency_ms=dict(p50=float(np.median(times))*1000,p95=float(np.quantile(times,.95))*1000),peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,first_image_repeat_exact=True,
        precision='Identical historical production profile: fused native predictor FP16; corrected feature-based cache guard; no GT-dependent windows')
    write_json(out/'metrics.json',m);del predictor;gc.collect();torch.cuda.empty_cache();return m

def verify_B0():
    historical=read_json(ROOT/'reports/skin_multicondition_v4/baseline.json');old=capped(read_jsonl(historical['predictions']),500);new=read_jsonl(RD/'validation/B0/predictions.jsonl');m=read_json(RD/'validation/B0/metrics.json')
    assert sha(B0)==m['weights_sha256'] and sha(RD/'validation/B0/predictions.jsonl')==m['predictions_sha256']
    from scripts.optimization_stability_diagnostic.state import compare_records
    parity=compare_records(new,old,tol=1e-6)
    assert m['fixed_metrics']==historical['metrics'] and abs(m['AP500']-historical['AP500'])<=1e-6
    write_json(RD/'B0_reproduction.json',dict(at=now(),status='PASS',strict_output=parity,metrics_exact=True,historical_baseline_path=str(ROOT/'reports/skin_multicondition_v4/baseline.json'),historical_sha256=sha(historical['predictions']),historical_raw_cap=2000,evaluation_cap=500,corrected_current_sha256=m['predictions_sha256'],historical_and_corrected_stored_separately=True))
    task(4,'DONE','B0 corrected wrapper40 val; exact historical cap500 output/metric reproduction; internal2000/output500')

def main(name):
    from ultralytics.utils import LOGGER
    import logging
    class LegacyHalfFilter(logging.Filter):
        def filter(self,record):return not ("'half' is deprecated" in record.getMessage())
    LOGGER.addFilter(LegacyHalfFilter())
    cfg=read_json(CD/'protocol.json')
    if name=='B0' and (RD/'validation/B0/metrics.json').exists():
        with session('cpu','B0_cap500_reference_parity'):verify_B0()
        print('B0 REPRODUCTION PASS',flush=True);return
    weights=B0 if name=='B0' else UD/name/'final_live.pt'
    with session('gpu','validation_'+name) as deadline:
        m=infer(name,weights,deadline)
        if name=='B0':
            verify_B0()
    print('INFERENCE COMPLETE',name,flush=True)

if __name__=='__main__':
    import sys
    main(sys.argv[1])
