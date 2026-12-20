"""PIA-05: P1 inference (B0, C) on all 40 val images with pass/merge trace. P0 subset is re-merged from the same passes
and must equal the pilot cache exactly (gives a P0 premerge trace). Resumable per image by protocol/weights/code hashes."""
import gc
import sys
import time
import numpy as np
import torch
from .common import *
from .engine import PassPredictor, flatten, merge_trace, record, merged_record, pack
from .p0check import PILOT_NAME
from scripts.skin_multicondition_v4.cache import Cache
from scripts.skin_multicondition_v1.evaluation.evaluator import coco_metrics, validate_predictions
from scripts.skin_multicondition_v1.recall_recovery import read_bgr


def key(w):
    files = ['scripts/post_pilot_inference_audit_v1/engine.py', 'scripts/post_pilot_inference_audit_v1/grid.py', 'scripts/post_pilot_inference_audit_v1/infer.py']
    return dict(protocol_sha256=sha(CP/'protocol.json'), weights_sha256=read_json(CP/'protocol.json')['weights'][w]['sha256'], code={f: sha(ROOT/f) for f in files})


def run(w, deadline):
    out = UP/'P1'/w
    out.mkdir(parents=True, exist_ok=True)
    k = key(w)
    mpath = out/'run_key.json'
    if mpath.exists():
        assert read_json(mpath) == k, 'Resume key mismatch: protocol/weights/code changed; do not mix outputs'
    else:
        write_json(mpath, k)
    assert sha(WEIGHTS[w]) == k['weights_sha256']
    coco = read_json(DATA/'coco/val.json')
    cache = {r['image_id']: r for r in read_jsonl(PILOT_R/'validation'/PILOT_NAME[w]/'predictions.jsonl')}
    pred = None
    for n, im in enumerate(coco['images']):
        done = out/f"{im['id']}.json"
        if done.exists():
            continue
        assert time.monotonic() < deadline-120, 'INCOMPLETE_BUDGET'
        if pred is None:
            pred = PassPredictor(WEIGHTS[w])
        img = read_bgr(DATA/im['file_name'])
        h, wd = img.shape[:2]
        assert [wd, h] == [im['width'], im['height']]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        passes, events, meta = pred.predict_image(img, im['id'])
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        preds = flatten(passes)
        kept, cap, top = merge_trace(preds)
        rec = record(im['id'], wd, h, preds, top)
        assert rec == merged_record(im['id'], wd, h, preds)
        n0 = meta['P0_windows']
        n0_pred = sum(ps['count'] for ps in passes[:n0])
        p0 = preds[:n0_pred]
        k0, c0, t0p = merge_trace(p0)
        rec0 = record(im['id'], wd, h, p0, t0p)
        p0_exact = rec0['predictions'] == cache[im['id']]['predictions']
        assert p0_exact, f"P0 subset differs from pilot cache at image {im['id']}"
        z = pack(passes)
        np.savez_compressed(out/f"{im['id']}.npz", **z, kept_P1=np.asarray(kept, np.int32), kept_P0=np.asarray(k0, np.int32), n0_pred=np.int64(n0_pred))
        trace = dict(image_id=im['id'], size=[wd, h], passes=[{k_: v for k_, v in ps.items() if k_ != 'predictions'} for ps in passes], **meta,
                     raw_P0=n0_pred, raw_P1=len(preds), after_nms_P0=len(k0), after_nms_P1=len(kept), cap2000_hit_P0=len(k0) > 2000, cap2000_hit_P1=len(kept) > 2000,
                     output_P1=len(top), output_from_detail=sum(preds[i]['tile_id'] >= n0 for i in top), P0_subset_equals_pilot_cache=p0_exact,
                     infer_s=t1-t0, decode_events=len(events), decode_invalidations=sum(e['invalidated'] for e in events), cache_dtypes=sorted({e['cache_dtype'] for e in events}))
        write_json(out/f"{im['id']}.rec.json", rec)
        write_json(done, trace)
        print('P1', w, n+1, '/40', im['id'], f'{t1-t0:.1f}s', len(preds), len(kept), flush=True)
    if pred is not None:
        del pred
        gc.collect()
        torch.cuda.empty_cache()


def finalize(w):
    coco = read_json(DATA/'coco/val.json')
    out = UP/'P1'/w
    recs = [read_json(out/f"{im['id']}.rec.json") for im in coco['images']]
    traces = [read_json(out/f"{im['id']}.json") for im in coco['images']]
    assert len(recs) == 40 and all(t['P0_subset_equals_pilot_cache'] for t in traces)
    d = RP/'predictions'/cell(w, 'P1')
    jsonl(d/'predictions.jsonl', recs)
    jsonl(RP/'passes'/f"{cell(w, 'P1')}.jsonl", traces)
    return recs, traces


def raw_metrics():
    coco = read_json(DATA/'coco/val.json')
    rows = []
    for w in WEIGHTS:
        for p in PROFILES:
            path = PILOT_R/'validation'/PILOT_NAME[w]/'predictions.jsonl' if p == 'P0' else RP/'predictions'/cell(w, p)/'predictions.jsonl'
            recs = read_jsonl(path)
            m = Cache(coco, recs).metrics(THRESHOLDS)
            ap = coco_metrics(coco, validate_predictions(coco, recs, 500), 500)
            rows.append(dict(cell=cell(w, p), predictions=str(path), predictions_sha256=sha(path), threshold='historical B0 fixed (diagnostic)',
                             TP=m['TP'], FP=m['FP'], FN=m['FN'], recall=m['recall'], small_recall=m['small_recall'], precision=m['precision'], FP_per_image=m['FP_per_image'],
                             macro_F1=m['macro_F1'], nodule_TP=m['per_class'][4]['TP'], atrophic_TP=m['per_class'][6]['TP'], hypertrophic_TP=m['per_class'][7]['TP'],
                             AP50=ap['AP50'], AP50_95=ap['AP50_95'], mean_output=float(np.mean([len(r['predictions']) for r in recs]))))
    write_csv(RP/'raw_metrics.csv', rows, list(rows[0]))
    return rows


def main(which):
    from .common import quiet_ultralytics
    quiet_ultralytics()
    lock = read_json(RP/'protocol_lock.json')
    assert sha(CP/'protocol.json') == lock['protocol_sha256']
    protected_check()
    task('PIA-05', 'IN_PROGRESS', 'P1 inference '+which)
    for w in (WEIGHTS if which == 'all' else [which]):
        if all((UP/'P1'/w/f"{im['id']}.json").exists() for im in read_json(DATA/'coco/val.json')['images']):
            continue
        with session('gpu', f'PIA-05_P1_{w}') as deadline:
            run(w, deadline)
    with session('cpu', 'PIA-05_finalize'):
        meta = {}
        for w in WEIGHTS:
            recs, traces = finalize(w)
            meta[w] = dict(images=len(recs), P0_subset_exact_all=all(t['P0_subset_equals_pilot_cache'] for t in traces),
                           mean_passes=float(np.mean([len(t['passes']) for t in traces])), cap2000_hit_P0=sum(t['cap2000_hit_P0'] for t in traces),
                           cap2000_hit_P1=sum(t['cap2000_hit_P1'] for t in traces), mean_output_from_detail=float(np.mean([t['output_from_detail'] for t in traces])),
                           predictions_sha256=sha(RP/'predictions'/cell(w, 'P1')/'predictions.jsonl'))
        rows = raw_metrics()
        write_json(RP/'predictions/manifest.json', dict(at=now(), cells=meta, P0_cells='reused pilot caches (verified PIA-02, and P0 subset of every P1 run equals cache exactly)'))
    task('PIA-05', 'DONE', f"B0_P1/C_P1 40/40 images; P0 subset exact; raw_metrics.csv")
    for r in rows:
        print(r['cell'], r['TP'], r['FP'], round(r['recall'], 4), round(r['precision'], 4), round(r['AP50_95'], 5), flush=True)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'all')
