"""PIA-02: reproduce P0 from the pilot cache and check the wrapper on the real backend."""
import gc
import numpy as np
import torch
from .common import *
from .engine import PassPredictor, flatten, merge_trace, record, merged_record, load_image
from scripts.skin_multicondition_v4.cache import Cache
from scripts.skin_multicondition_v1.evaluation.evaluator import coco_metrics, validate_predictions
from scripts.optimization_stability_diagnostic.state import compare_records

PILOT_NAME = {'B0': 'B0', 'C': 'candidate'}


def cache_reproduction():
    coco = read_json(DATA/'coco/val.json')
    inputs = read_json(RP/'input_manifest.json')
    out = {}
    for w, n in PILOT_NAME.items():
        d = PILOT_R/'validation'/n
        assert sha(d/'predictions.jsonl') == inputs['P0_cache'][w]['predictions_sha256']
        m = read_json(d/'metrics.json')
        recs = read_jsonl(d/'predictions.jsonl')
        assert len(recs) == 40 and [r['image_id'] for r in recs] == [im['id'] for im in coco['images']]
        assert all(len(r['predictions']) <= 500 for r in recs)
        assert m['weights_sha256'] == read_json(CP/'protocol.json')['weights'][w]['sha256']
        fixed = Cache(coco, recs).metrics(THRESHOLDS)
        ap = coco_metrics(coco, validate_predictions(coco, recs, 500), 500)
        counts_exact = all(fixed[k] == m['fixed_metrics'][k] for k in ['TP', 'FP', 'FN', 'GT']) and \
            all(a[k] == b[k] for a, b in zip(fixed['per_class'], m['fixed_metrics']['per_class']) for k in ['TP', 'FP', 'FN', 'GT'])
        dev = max(abs(ap['AP50']-m['AP50']), abs(ap['AP50_95']-m['AP500']))
        for k in ['recall', 'precision', 'small_recall', 'FP_per_image', 'macro_F1', 'macro_acne_recall']:
            dev = max(dev, abs(fixed[k]-m['fixed_metrics'][k]))
        out[w] = dict(cache=str(d), predictions_sha256=sha(d/'predictions.jsonl'), images=len(recs), max_predictions=max(len(r['predictions']) for r in recs),
                      counts_exact=counts_exact, metric_max_abs_dev=dev, TP=fixed['TP'], FP=fixed['FP'], FN=fixed['FN'], AP50=ap['AP50'], AP50_95=ap['AP50_95'],
                      status='PASS' if counts_exact and dev <= 1e-6 else 'FAIL')
        if w == 'B0':
            hist = read_json(PILOT_R/'B0_reproduction.json')
            out[w]['pilot_B0_reproduction_status'] = hist['status']
    return out


def wrapper(w, coco_val, train):
    torch.cuda.reset_peak_memory_stats()
    pred = PassPredictor(WEIGHTS[w])
    model = pred.model.predictor.model
    checks = dict(weights=str(WEIGHTS[w]), model_fp16=bool(getattr(model, 'fp16', None)), fused=bool(model.model.is_fused()) if hasattr(model.model, 'is_fused') else None,
                  end2end=bool(getattr(model, 'end2end', getattr(model.model, 'end2end', None))), predictor_class=type(pred.model.predictor).__name__)
    cache = read_jsonl(PILOT_R/'validation'/PILOT_NAME[w]/'predictions.jsonl')
    val_rows = []
    for im, ref in zip(coco_val['images'][:8], cache[:8]):
        img = load_image(im)
        h, wd = img.shape[:2]
        assert [wd, h] == [im['width'], im['height']]
        passes, events, meta = pred.predict_image(img, im['id'], include_detail=False)
        preds = flatten(passes)
        kept, cap2000, top = merge_trace(preds)
        rec = record(im['id'], wd, h, preds, top)
        helper = merged_record(im['id'], wd, h, preds)
        assert rec == helper, 'merge_trace differs from pilot helper'
        parity = compare_records([rec], [ref], 1e-6)
        val_rows.append(dict(image_id=im['id'], passes=len(passes), before_merge=len(preds), after_nms=len(kept), cap2000=len(cap2000), output=len(top),
                             exact_equal=rec['predictions'] == ref['predictions'], parity=parity,
                             decode_events=len(events), invalidations=sum(e['invalidated'] for e in events), cache_dtypes=sorted({e['cache_dtype'] for e in events}),
                             feature_dtypes=sorted({k[1] for e in events for k in e['feature_key']}), input_shapes=sorted({tuple(p['input_shape']) for p in passes})))
    checks['val_first8_vs_P0_cache'] = val_rows
    # Reload check: 3 train images by lowest id, a fresh predictor instance must give identical outputs.
    train_ids = sorted(im['id'] for im in train['images'])[:3]
    tims = [im for im in train['images'] if im['id'] in train_ids]
    first = []
    for im in tims:
        img = load_image(im)
        passes, events, _ = pred.predict_image(img, im['id'], include_detail=False)
        first.append(record(im['id'], img.shape[1], img.shape[0], flatten(passes), merge_trace(flatten(passes))[2]))
    del pred
    gc.collect()
    torch.cuda.empty_cache()
    pred2 = PassPredictor(WEIGHTS[w])
    again = []
    for im in tims:
        img = load_image(im)
        passes, events, _ = pred2.predict_image(img, im['id'], include_detail=False)
        again.append(record(im['id'], img.shape[1], img.shape[0], flatten(passes), merge_trace(flatten(passes))[2]))
    checks['train_reload'] = dict(image_ids=train_ids, rule='3 lowest train image ids', identical=first == again, parity=compare_records(first, again, 0.))
    checks['peak_reserved_GiB'] = torch.cuda.max_memory_reserved()/2**30
    del pred2
    gc.collect()
    torch.cuda.empty_cache()
    checks['status'] = 'PASS' if all(r['exact_equal'] for r in val_rows) and checks['train_reload']['identical'] else 'FAIL'
    return checks


def main():
    from .common import quiet_ultralytics
    quiet_ultralytics()
    task('PIA-02', 'IN_PROGRESS', 'P0 cache reproduction and wrapper checks')
    protected_check()
    with session('cpu', 'PIA-02_P0_cache'):
        rep = cache_reproduction()
    write_json(RP/'P0_reproduction.json', dict(at=now(), method='recompute counts (Cache) and AP (coco_metrics cap500) from pilot P0 cache; compare to pilot metrics.json', cells=rep,
                                               status='PASS' if all(v['status'] == 'PASS' for v in rep.values()) else 'FAIL'))
    assert all(v['status'] == 'PASS' for v in rep.values()), rep
    coco = read_json(DATA/'coco/val.json')
    train = read_json(DATA/'coco/train.json')
    out = {}
    with session('gpu', 'PIA-02_wrapper_checks'):
        for w in WEIGHTS:
            out[w] = wrapper(w, coco, train)
            print('WRAPPER', w, out[w]['status'], flush=True)
    write_json(RP/'wrapper_checks.json', dict(at=now(), note='Val reproduction only compared to pilot P0 cache; not used for P1 tuning', cells=out,
                                              status='PASS' if all(v['status'] == 'PASS' for v in out.values()) else 'FAIL'))
    ok = all(v['status'] == 'PASS' for v in out.values())
    task('PIA-02', 'DONE' if ok else 'BLOCKED', 'P0 cache counts exact, AP<=1e-6; wrapper first8 val exact vs cache; train reload identical' if ok else 'wrapper mismatch; see wrapper_checks.json')
    assert ok


if __name__ == '__main__':
    main()
