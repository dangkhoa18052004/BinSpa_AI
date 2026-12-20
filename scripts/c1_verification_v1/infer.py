"""C1-06: P0 inference of B0 and NB1, once, on the locked cohort; build B0-alone and C1 records; integrity checks.
Annotations are never loaded here (image list, size and hash come from cohort_lock.json)."""
import hashlib
import json
import time
from collections import Counter
import numpy as np
from .common import *
from .route import routed, alone, record, tag
from scripts.post_pilot_inference_audit_v1.engine import PassPredictor, flatten, pack, PROFILE
from scripts.skin_multicondition_v1.recall_recovery import read_bgr


def key(p):
    return (p['class_id'], p['detector_score'], tuple(p['bbox_xyxy']))


def main():
    quiet_ultralytics()
    protected_check()
    lock = assert_locked()
    cohort = read_json(RR/'cohort_lock.json')
    assert sha(RR/'cohort_lock.json') == read_json(CR/'protocol.json')['cohort']['lock_sha256']
    assert not (UR/'raw').exists(), 'cohort inference already ran (one-shot); see invalidation rules'
    profile_hash = hashlib.sha256(json.dumps(dict(PROFILE, P0='full+tile1920 overlap25', floor=.001, half=True, output_cap=500, nms=.7), sort_keys=True).encode()).hexdigest()
    out = {m: UR/'raw'/m for m in ['B0', 'NB1']}
    for p in out.values():
        p.mkdir(parents=True, exist_ok=True)
    task('C1-06', 'IN_PROGRESS', 'GPU inference')
    rows, recs_b0, recs_c1, trace = [], [], [], []
    with session('gpu', 'C1-06_cohort_inference') as deadline:
        assert sha(B0) == B0_SHA and sha(NB1) == NB1_SHA
        preds = {'B0': PassPredictor(B0), 'NB1': PassPredictor(NB1)}
        for iid in cohort['image_ids']:
            assert time.monotonic() < deadline-60, 'INCOMPLETE_RESOURCE GPU'
            meta = cohort['images'][str(iid)]
            path = DATA/meta['file']
            assert sha(path) == meta['sha256']
            img = read_bgr(path)
            assert [img.shape[1], img.shape[0]] == [meta['width'], meta['height']]
            raw, info = {}, {}
            for name, pr in preds.items():
                t = time.perf_counter()
                ps, ev, win = pr.predict_image(img, iid, include_detail=False)
                info[name] = dict(seconds=time.perf_counter()-t, passes=len(ps), decode_events=len(ev), windows=win['P0_windows'])
                raw[name] = flatten(ps)
                np.savez_compressed(out[name]/f'{iid}.npz', **pack(ps))
            b_sel, b_kept, b_cap, b_top = alone(raw['B0'])
            rb = record(iid, [meta['width'], meta['height']], b_sel, b_top)
            sel, kept, cap, top = routed(tag(raw['B0'], 'B0'), tag(raw['NB1'], 'NB1'))
            rc = record(iid, [meta['width'], meta['height']], sel, top)
            assert len(rb['predictions']) <= 500 and len(rc['predictions']) <= 500
            assert all(p['source'] == ROUTE[p['class_id']] for p in rc['predictions'])
            recs_b0.append(rb)
            recs_c1.append(rc)
            a_set = {key(p) for p in rb['predictions'] if ROUTE[p['class_id']] == 'B0'}
            s_set = {key(p) for p in rc['predictions'] if p['source'] == 'B0'}
            lost = Counter(LABELS[k[0]] for k in a_set-s_set)
            gained = Counter(LABELS[k[0]] for k in s_set-a_set)
            src = Counter(p['source'] for p in rc['predictions'])
            ck = hashlib.sha256((cohort['cohort_sha256']+meta['sha256']+B0_SHA+NB1_SHA+profile_hash).encode()).hexdigest()
            rows.append(dict(image_id=iid, cache_key=ck, B0_raw=len(raw['B0']), NB1_raw=len(raw['NB1']), **{f'{m}_{k}': v for m in info for k, v in info[m].items()}))
            trace.append(dict(image_id=iid, routed_raw=len(sel), after_nms=len(kept), cap2000_hit=len(kept) > 2000, output=len(rc['predictions']), output_B0=src['B0'], output_NB1=src['NB1'],
                              B0_alone_output=len(rb['predictions']), B0_class_boxes_pushed_out=sum(lost.values()), B0_class_boxes_gained=sum(gained.values()),
                              pushed_by_class=dict(lost), gained_by_class=dict(gained), min_output_score=min(p['detector_score'] for p in rc['predictions'])))
            print(iid, rows[-1]['B0_raw'], rows[-1]['NB1_raw'], round(info['B0']['seconds'], 1), round(info['NB1']['seconds'], 1), flush=True)
    (RR/'predictions').mkdir(parents=True, exist_ok=True)
    jsonl(RR/'predictions/B0_predictions.jsonl', recs_b0)
    jsonl(RR/'predictions/C1_predictions.jsonl', recs_c1)
    jsonl(RR/'predictions/merge_trace.jsonl', trace)
    ids = [r['image_id'] for r in recs_c1]
    integrity = dict(all_ids_once=sorted(ids) == sorted(cohort['image_ids']) and len(set(ids)) == len(ids), images=len(ids), empty_records=[r['image_id'] for r in recs_c1 if not r['predictions']],
                     no_label_fields=all(set(p) <= {'bbox_xyxy', 'class_id', 'label', 'detector_score', 'tile_id', 'source'} for r in recs_c1 for p in r['predictions']),
                     single_source=all(p['source'] == ROUTE[p['class_id']] for r in recs_c1 for p in r['predictions']), cap_500=all(len(r['predictions']) <= 500 for r in recs_c1+recs_b0))
    write_json(RR/'inference_ledger.json', dict(at=now(), protocol_sha256=lock['protocol_sha256'], profile='P0', profile_hash=profile_hash, cohort_sha256=cohort['cohort_sha256'],
                                                weights=dict(B0=B0_SHA, NB1=NB1_SHA), runs_per_model=1, labels_loaded=False, rows=rows, integrity=integrity,
                                                raw_files={f'{m}/{f.name}': sha(f) for m in out for f in sorted(out[m].glob('*.npz'))},
                                                predictions=dict(B0=sha(RR/'predictions/B0_predictions.jsonl'), C1=sha(RR/'predictions/C1_predictions.jsonl'))))
    write_json(RR/'merge_trace_summary.json', dict(at=now(), images=len(trace), images_at_500=sum(t['output'] == 500 for t in trace), cap2000_hit_images=sum(t['cap2000_hit'] for t in trace),
                                                   mean_output_B0=float(np.mean([t['output_B0'] for t in trace])), mean_output_NB1=float(np.mean([t['output_NB1'] for t in trace])),
                                                   B0_class_boxes_pushed_out_by_shared_cap=dict(sum((Counter(t['pushed_by_class']) for t in trace), Counter())),
                                                   B0_class_boxes_gained_from_freed_slots=dict(sum((Counter(t['gained_by_class']) for t in trace), Counter())),
                                                   note='raw top500 (pre-threshold) B0-class boxes: C1 vs B0 alone'))
    ok = integrity['all_ids_once'] and integrity['no_label_fields'] and integrity['single_source'] and integrity['cap_500'] and not integrity['empty_records']
    task('C1-06', 'DONE' if ok else 'BLOCKED', f"{len(ids)} images, B0+NB1 once; predictions/, inference_ledger.json, merge_trace_summary.json; integrity={ok}")


if __name__ == '__main__':
    main()
