"""C2-04: build C2 predictions with the locked pipeline; QA (ids, class map, coordinates, one source per class, shared cap, no threshold yet);
trace boxes removed/added by routing + shared cap vs each model alone (raw top500 level, before thresholds)."""
from collections import Counter
import numpy as np
from .common import *
from .route import routed, b0_raw, ft2_raw, strip


def key(p):
    return (p['class_id'], round(p['detector_score'], 8), tuple(round(v, 4) for v in p['bbox_xyxy']))


def main():
    protected_check()
    assert sha(CF/'protocol.json') == read_json(RF/'protocol_lock.json')['protocol_sha256']
    assert read_json(RF/'FT2_raw_inference.json')['all_exact'] and read_json(RF/'cache_audit.json')['B0_raw_reuse']['reproduces_cache_exactly']
    assert not C2_REC.exists()
    coco = read_json(DATA/'coco/val.json')
    alone = dict(B0={r['image_id']: r for r in read_jsonl(B0_REC)}, FT2={r['image_id']: r for r in read_jsonl(FT2_REC)})
    recs, trace = [], []
    removed = {s: Counter() for s in ['B0', 'FT2']}   # routed-class boxes in model-alone top500 but not in C2 top500 (shared cap)
    added = {s: Counter() for s in ['B0', 'FT2']}     # routed-class boxes in C2 top500 but not in model-alone top500 (freed slots)
    dropped_by_routing = {s: Counter() for s in ['B0', 'FT2']}  # non-routed-class boxes of each model's own top500 (removed by routing)
    qa = Counter()
    task('C2-04', 'IN_PROGRESS', 'combine')
    with session('cpu', 'C2-04_combine'):
        for im in coco['images']:
            iid = im['id']
            sel, kept, cap, top = routed(ft2_raw(iid), b0_raw(iid))
            preds = [sel[i] for i in top]
            r = dict(image_id=iid, image_size=[im['width'], im['height']], predictions=preds)
            qa['le500'] += len(preds) <= 500
            qa['source_ok'] += all(p['source'] == ROUTE2[p['class_id']] for p in preds)
            qa['labels_ok'] += all(p['label'] == LABELS[p['class_id']] for p in preds)
            qa['coords_ok'] += all(0 <= p['bbox_xyxy'][0] <= p['bbox_xyxy'][2] <= im['width'] and 0 <= p['bbox_xyxy'][1] <= p['bbox_xyxy'][3] <= im['height'] for p in preds)
            qa['sorted_desc'] += all(preds[i]['detector_score'] >= preds[i+1]['detector_score'] for i in range(len(preds)-1))
            qa['floor_ok'] += all(p['detector_score'] >= .001 for p in preds)
            recs.append(r)
            src = Counter(p['source'] for p in preds)
            row = dict(image_id=iid, routed_raw=len(sel), routed_raw_FT2=sum(p['source'] == 'FT2' for p in sel), routed_raw_B0=sum(p['source'] == 'B0' for p in sel),
                       after_nms=len(kept), cap2000_hit=len(kept) > 2000, output=len(preds), output_FT2=src['FT2'], output_B0=src['B0'],
                       min_output_score=min(p['detector_score'] for p in preds))
            for s in ['B0', 'FT2']:
                mine = {key(p) for p in alone[s][iid]['predictions'] if ROUTE2[p['class_id']] == s}
                other = [p for p in alone[s][iid]['predictions'] if ROUTE2[p['class_id']] != s]
                sysk = {key(p) for p in preds if p['source'] == s}
                for k in mine-sysk:
                    removed[s][LABELS[k[0]]] += 1
                for k in sysk-mine:
                    added[s][LABELS[k[0]]] += 1
                for p in other:
                    dropped_by_routing[s][LABELS[p['class_id']]] += 1
                row.update({f'{s}_routed_in_{s}_alone_top500': len(mine), f'{s}_routed_in_C2': len(sysk), f'{s}_removed_by_shared_cap': len(mine-sysk), f'{s}_added_by_freed_slots': len(sysk-mine),
                            f'{s}_other_class_boxes_dropped_by_routing': len(other)})
            trace.append(row)
        jsonl(C2_REC, recs)
        jsonl(RF/'predictions/trace.jsonl', trace)
        ids_ok = sorted(r['image_id'] for r in recs) == sorted(i['id'] for i in coco['images'])
        ok = ids_ok and all(v == 40 for v in qa.values()) and len(qa) == 6
        write_json(RF/'merge_trace_summary.json', dict(
            at=now(), status='PASS' if ok else 'FAIL', predictions_sha256=sha(C2_REC), images=len(recs), ids_equal_val=ids_ok, qa_images_passing=dict(qa),
            cap2000_hit_images=sum(t['cap2000_hit'] for t in trace), images_at_500=sum(t['output'] == 500 for t in trace),
            mean_output=dict(FT2=float(np.mean([t['output_FT2'] for t in trace])), B0=float(np.mean([t['output_B0'] for t in trace]))),
            routed_class_boxes_removed_by_shared_cap={s: dict(v) for s, v in removed.items()}, routed_class_boxes_added_from_freed_slots={s: dict(v) for s, v in added.items()},
            other_class_boxes_dropped_by_routing_from_model_alone_top500={s: dict(v) for s, v in dropped_by_routing.items()},
            note='raw (pre-threshold) top500 level, per model vs C2; threshold-level effects are in evaluation/analysis; no threshold applied in predictions.jsonl'))
    task('C2-04', 'DONE' if ok else 'BLOCKED', f"predictions/predictions.jsonl (40 images, one source per class, top500 shared; QA {'PASS' if ok else 'FAIL'}); merge_trace_summary.json")
    print('COMBINE', ok, dict(qa), {s: dict(v) for s, v in removed.items()}, {s: dict(v) for s, v in added.items()}, flush=True)
    assert ok


if __name__ == '__main__':
    main()
