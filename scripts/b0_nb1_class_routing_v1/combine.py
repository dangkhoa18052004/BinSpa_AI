"""R-03b: build routed-system predictions (locked pipeline) and trace B0-class boxes lost/gained by the shared cap vs B0 alone."""
from collections import Counter
import numpy as np
from .common import *
from .route import routed, b0_raw, nb1_raw, record


def key(p):
    return (p['class_id'], round(p['detector_score'], 8), tuple(round(v, 4) for v in p['bbox_xyxy']))


def main():
    lock = read_json(RR/'protocol_lock.json')
    assert sha(CR/'protocol.json') == lock['protocol_sha256']
    assert read_json(RR/'NB1_raw_inference.json')['all_exact']
    coco = read_json(DATA/'coco/val.json')
    b0c = {r['image_id']: r for r in read_jsonl(PILOT_R/'validation/B0/predictions.jsonl')}
    recs, trace = [], []
    lost, gained = Counter(), Counter()
    with session('cpu', 'R-03_combine'):
        for im in coco['images']:
            iid = im['id']
            sel, kept, cap, top = routed(b0_raw(iid), nb1_raw(iid))
            r = record(iid, [im['width'], im['height']], sel, top)
            assert len(r['predictions']) <= 500 and all(p['source'] == ROUTE[p['class_id']] for p in r['predictions'])
            recs.append(r)
            alone = {key(p) for p in b0c[iid]['predictions'] if ROUTE[p['class_id']] == 'B0'}
            sysb = {key(p) for p in r['predictions'] if p['source'] == 'B0'}
            for k in alone-sysb:
                lost[LABELS[k[0]]] += 1
            for k in sysb-alone:
                gained[LABELS[k[0]]] += 1
            src = Counter(p['source'] for p in r['predictions'])
            trace.append(dict(image_id=iid, routed_raw=len(sel), after_nms=len(kept), cap2000_hit=len(kept) > 2000, output=len(r['predictions']), output_B0=src['B0'], output_NB1=src['NB1'],
                              B0_class_boxes_in_B0_alone_top500=len(alone), B0_class_boxes_in_system=len(sysb), lost_vs_B0_alone=len(alone-sysb), gained_vs_B0_alone=len(sysb-alone),
                              min_output_score=min(p['detector_score'] for p in r['predictions'])))
        jsonl(RR/'predictions/predictions.jsonl', recs)
        jsonl(RR/'predictions/trace.jsonl', trace)
        write_json(RR/'merge_trace_summary.json', dict(at=now(), predictions_sha256=sha(RR/'predictions/predictions.jsonl'), images=len(recs),
                                                       cap2000_hit_images=sum(t['cap2000_hit'] for t in trace), images_at_500=sum(t['output'] == 500 for t in trace),
                                                       mean_output_B0=float(np.mean([t['output_B0'] for t in trace])), mean_output_NB1=float(np.mean([t['output_NB1'] for t in trace])),
                                                       B0_class_boxes_lost_by_shared_cap=dict(lost), B0_class_boxes_gained_from_freed_slots=dict(gained),
                                                       note='Raw (pre-threshold) top500 comparison of B0-class boxes: system vs B0 alone. Threshold-level effects are in the evaluation.'))
    task('R-03', 'DONE', f"NB1 raw exact 40/40; system predictions built; B0-class boxes lost by shared cap {sum(lost.values())}, gained {sum(gained.values())}")
    print(dict(lost), dict(gained), flush=True)


if __name__ == '__main__':
    main()
