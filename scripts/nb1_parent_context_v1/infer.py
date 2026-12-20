"""NB1-08: export verification (EMA primary, live technical only), P0 inference on 40 val, latency B0 vs NB1 (same env/wrapper)."""
import gc
import time
import numpy as np
import torch
from .common import *
from scripts.post_pilot_inference_audit_v1.engine import PassPredictor, flatten, merge_trace, record, merged_record, load_image
from scripts.skin_multicondition_v4.cache import Cache
from scripts.skin_multicondition_v1.evaluation.evaluator import coco_metrics, validate_predictions

T = UN/'train'


def verify_exports():
    man = read_json(T/'run_manifest.json')
    assert man['status'] == 'COMPLETE' and man['updates'] == 5700 and man['epochs'] == 60
    ck = torch.load(T/'last.pt', map_location='cpu', weights_only=False)
    out = dict(run_manifest_status=man['status'], updates=man['updates'], EMA_updates=man['EMA_updates'], criterion_updates=man['criterion_updates'], retries=man['retries'])
    for name, key in [('EMA', 'ema'), ('live', 'model')]:
        p = T/f'final_{name}.pt'
        assert sha(p) == man['checkpoints'][p.name]
        ex = torch.load(p, map_location='cpu', weights_only=False)['model']
        ref = ck[key].half().state_dict()
        diff = max(float((ex.state_dict()[k].float()-v.float()).abs().max()) for k, v in ref.items() if v.is_floating_point())
        out[name] = dict(path=str(p), sha256=sha(p), dtype=str(next(ex.parameters()).dtype), matches_last_checkpoint_fp16=diff == 0., max_abs_diff=diff, nc=ex.model[-1].nc,
                         names=list(ex.names.values()) == LABELS)
    ema, live = (torch.load(T/f'final_{n}.pt', map_location='cpu', weights_only=False)['model'].state_dict() for n in ['EMA', 'live'])
    out['EMA_differs_from_live'] = any(not torch.equal(ema[k], live[k]) for k in ema if ema[k].is_floating_point())
    return out


def main():
    from .common import quiet_ultralytics
    quiet_ultralytics()
    protected_check()
    task('NB1-08', 'IN_PROGRESS', 'export verification + val inference')
    with session('cpu', 'NB1-08_export_verify'):
        ver = verify_exports()
    coco = read_json(DATA/'coco/val.json')
    train = read_json(DATA/'coco/train.json')
    out = RN/'validation/NB1'
    assert not (out/'metrics.json').exists()
    with session('gpu', 'NB1-08_infer_latency'):
        # live: technical roundtrip on 2 train images only (never scored on val)
        tech = {}
        for name in ['live', 'EMA']:
            pred = PassPredictor(T/f'final_{name}.pt')
            m = pred.model.predictor.model
            rs = []
            for im in sorted(train['images'], key=lambda i: i['id'])[:2]:
                img = load_image(im)
                a = flatten(pred.predict_image(img, im['id'], include_detail=False)[0])
                b = flatten(pred.predict_image(img, im['id'], include_detail=False)[0])
                rs.append(a == b)
            tech[name] = dict(train_repeat_identical=all(rs), fp16=bool(m.fp16), predictor=type(pred.model.predictor).__name__)
            if name == 'live':
                del pred
                gc.collect()
                torch.cuda.empty_cache()
        ver['train_roundtrip'] = tech
        # EMA primary: 40 val, P0
        torch.cuda.reset_peak_memory_stats()
        recs, traces = [], []
        for im in coco['images']:
            img = load_image(im)
            assert [img.shape[1], img.shape[0]] == [im['width'], im['height']]
            ps, ev, meta = pred.predict_image(img, im['id'], include_detail=False)
            pr = flatten(ps)
            kept, cap, top = merge_trace(pr)
            r = record(im['id'], img.shape[1], img.shape[0], pr, top)
            assert r == merged_record(im['id'], img.shape[1], img.shape[0], pr)
            recs.append(r)
            traces.append(dict(image_id=im['id'], passes=[{k: v for k, v in p.items() if k != 'predictions'} for p in ps], raw=len(pr), after_nms=len(kept), cap2000_hit=len(kept) > 2000,
                               output=len(top), decode_events=len(ev), decode_invalidations=sum(e['invalidated'] for e in ev)))
        again = record(coco['images'][0]['id'], recs[0]['image_size'][0], recs[0]['image_size'][1], *(lambda pr: (pr, merge_trace(pr)[2]))(flatten(pred.predict_image(load_image(coco['images'][0]), coco['images'][0]['id'], include_detail=False)[0])))
        ver['val_first_image_repeat_exact'] = again == recs[0]
        jsonl(out/'predictions.jsonl', recs)
        jsonl(out/'passes.jsonl', traces)
        # latency: same env, wrapper, images; NB1 EMA then B0
        ims = sorted(coco['images'], key=lambda i: i['id'])
        lat = {}
        for name, w in [('NB1_EMA', T/'final_EMA.pt'), ('B0', B0)]:
            if name == 'B0':
                del pred
                gc.collect()
                torch.cuda.empty_cache()
                pred = PassPredictor(w)
            torch.cuda.reset_peak_memory_stats()
            for im in ims[:5]:
                pr = flatten(pred.predict_image(load_image(im), im['id'], include_detail=False)[0])
                merge_trace(pr)
            times, cpu, props = [], [], []
            for im in ims:
                torch.cuda.synchronize()
                s, c0 = time.perf_counter(), time.process_time()
                img = load_image(im)
                pr = flatten(pred.predict_image(img, im['id'], include_detail=False)[0])
                kept = merge_trace(pr)[0]
                torch.cuda.synchronize()
                times.append((time.perf_counter()-s)*1000)
                cpu.append(time.process_time()-c0)
                props.append((len(pr), len(kept)))
            lat[name] = dict(p50_ms=float(np.percentile(times, 50)), p95_ms=float(np.percentile(times, 95)), mean_ms=float(np.mean(times)), cpu_process_s_40=float(np.sum(cpu)),
                             mean_raw_proposals=float(np.mean([p[0] for p in props])), mean_after_nms=float(np.mean([p[1] for p in props])), cap2000_hits=sum(p[1] > 2000 for p in props),
                             passes_per_image=10.375, peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30)
        del pred
    write_json(RN/'export_verification.json', dict(at=now(), **ver))
    write_json(RN/'performance.json', dict(at=now(), gpu=torch.cuda.get_device_name(0), method='40 val, warmup 5 by id, 1 pass, CUDA synchronize, decode+preprocess+forward+merge; no SLO', cells=lat))
    m = Cache(coco, recs).metrics(THRESHOLDS)
    ap = coco_metrics(coco, validate_predictions(coco, recs, 500), 500)
    write_json(out/'metrics.json', dict(at=now(), weights=str(T/'final_EMA.pt'), weights_sha256=sha(T/'final_EMA.pt'), predictions_sha256=sha(out/'predictions.jsonl'), profile='P0',
                                        fixed_historical_thresholds=THRESHOLDS, fixed_metrics=m, AP50=ap['AP50'], AP500=ap['AP50_95'], AP_per_class=ap.get('per_class'),
                                        cap2000_hit_images=sum(t['cap2000_hit'] for t in traces), mean_output=float(np.mean([len(r['predictions']) for r in recs]))))
    ok = ver['EMA']['matches_last_checkpoint_fp16'] and ver['live']['matches_last_checkpoint_fp16'] and ver['EMA_differs_from_live'] and ver['val_first_image_repeat_exact'] and all(v['train_repeat_identical'] for v in tech.values())
    task('NB1-08', 'DONE' if ok else 'BLOCKED', 'final_EMA verified/reloaded, 40 val P0 predictions, performance.json; live only technical on train')
    assert ok
    print('INFER DONE', m['TP'], m['FP'], ap['AP50_95'], lat, flush=True)


if __name__ == '__main__':
    main()
