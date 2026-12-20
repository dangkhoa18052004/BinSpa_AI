"""R-03a: fresh P0 pass-level inference of NB1-EMA60 (no training); must reproduce the NB1 cache exactly."""
import numpy as np
from .common import *
from scripts.post_pilot_inference_audit_v1.engine import PassPredictor, flatten, merge_trace, record, pack, load_image


def main():
    quiet_ultralytics()
    protected_check()
    coco = read_json(DATA/'coco/val.json')
    cache = {r['image_id']: r for r in read_jsonl(NB1R/'validation/NB1/predictions.jsonl')}
    out = UR/'raw/NB1'
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with session('gpu', 'R-03_NB1_raw') as deadline:
        assert sha(NB1) == NB1_SHA
        pred = PassPredictor(NB1)
        for im in coco['images']:
            img = load_image(im)
            ps, ev, _ = pred.predict_image(img, im['id'], include_detail=False)
            pr = flatten(ps)
            kept, cap, top = merge_trace(pr)
            exact = record(im['id'], img.shape[1], img.shape[0], pr, top)['predictions'] == cache[im['id']]['predictions']
            np.savez_compressed(out/f"{im['id']}.npz", **pack(ps), kept=np.asarray(kept, np.int32))
            rows.append(dict(image_id=im['id'], raw=len(pr), after_nms=len(kept), exact_vs_NB1_cache=exact, decode_events=len(ev)))
    write_json(RR/'NB1_raw_inference.json', dict(at=now(), weights_sha256=NB1_SHA, profile='P0', images=len(rows), all_exact=all(r['exact_vs_NB1_cache'] for r in rows), rows=rows,
                                                files={f.name: sha(f) for f in sorted(out.glob('*.npz'))}))
    assert all(r['exact_vs_NB1_cache'] for r in rows)
    print('NB1 RAW EXACT 40/40', flush=True)


if __name__ == '__main__':
    main()
