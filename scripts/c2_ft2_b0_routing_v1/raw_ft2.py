"""C2-03: fresh P0 pass-level inference of FT2-EMA60 on val40 (no training); merged output must reproduce the FT2 cache exactly."""
import numpy as np
from .common import *
from scripts.post_pilot_inference_audit_v1.engine import PassPredictor, flatten, merge_trace, record, pack, load_image


def main():
    quiet_ultralytics()
    protected_check()
    assert read_json(RF/'protocol_lock.json')['protocol_sha256'] == sha(CF/'protocol.json')
    coco = read_json(DATA/'coco/val.json')
    cache = {r['image_id']: r for r in read_jsonl(FT2_REC)}
    out = UF/'raw/FT2'
    assert not out.exists(), 'FT2 raw already produced'
    out.mkdir(parents=True)
    rows = []
    task('C2-03', 'IN_PROGRESS', 'FT2 raw')
    with session('gpu', 'C2-03_FT2_raw'):
        assert sha(FT2) == FT2_SHA
        pred = PassPredictor(FT2)
        for im in coco['images']:
            img = load_image(im)
            assert [img.shape[1], img.shape[0]] == [im['width'], im['height']]
            ps, ev, _ = pred.predict_image(img, im['id'], include_detail=False)
            pr = flatten(ps)
            kept, cap, top = merge_trace(pr)
            exact = record(im['id'], img.shape[1], img.shape[0], pr, top)['predictions'] == cache[im['id']]['predictions']
            np.savez_compressed(out/f"{im['id']}.npz", **pack(ps), kept=np.asarray(kept, np.int32))
            rows.append(dict(image_id=im['id'], passes=len(ps), raw=len(pr), after_nms=len(kept), exact_vs_FT2_cache=exact, decode_events=len(ev),
                             decode_invalidations=sum(bool(e.get('invalidated')) for e in ev), cache_dtypes=sorted({str(e.get('cache_dtype')) for e in ev})))
    ok = all(r['exact_vs_FT2_cache'] for r in rows)
    write_json(RF/'FT2_raw_inference.json', dict(at=now(), weights_sha256=FT2_SHA, profile='P0', images=len(rows), all_exact=ok, rows=rows, files={f.name: sha(f) for f in sorted(out.glob('*.npz'))}))
    task('C2-03', 'DONE' if ok else 'BLOCKED', f"FT2_raw_inference.json: P0 pass-level raw for 40 val; merged reproduces FT2 cache {sum(r['exact_vs_FT2_cache'] for r in rows)}/40")
    print('FT2 RAW EXACT', sum(r['exact_vs_FT2_cache'] for r in rows), '/40', flush=True)
    assert ok


if __name__ == '__main__':
    main()
