"""C2-05 (GPU): online pipeline (live B0 + FT2 PassPredictor -> routing -> merge) equals the offline C2 predictions on the fixed val images
(first 3 by id: 6, 7, 8 — the same fixed images as FT1/FT2 step0), before any C2 metric."""
from .common import *
from .route import routed, tag
from scripts.post_pilot_inference_audit_v1.engine import PassPredictor, flatten, load_image


def main():
    quiet_ultralytics()
    protected_check()
    assert C2_REC.exists() and not (RF/'comparison.csv').exists(), 'must run before scoring'
    coco = read_json(DATA/'coco/val.json')
    ims = sorted(coco['images'], key=lambda i: i['id'])[:3]
    off = {r['image_id']: r for r in read_jsonl(C2_REC)}
    task('C2-05', 'IN_PROGRESS', 'online parity')
    rows = []
    with session('gpu', 'C2-05_online_check'):
        pb, pf = PassPredictor(B0), PassPredictor(FT2)
        for im in ims:
            img = load_image(im)
            f = tag(flatten(pf.predict_image(img, im['id'], include_detail=False)[0]), 'FT2')
            b = tag(flatten(pb.predict_image(img, im['id'], include_detail=False)[0]), 'B0')
            sel, kept, cap, top = routed(f, b)
            on = [sel[i] for i in top]
            rows.append(dict(image_id=im['id'], online=len(on), offline=len(off[im['id']]['predictions']), equal=on == off[im['id']]['predictions']))
    ok = all(r['equal'] for r in rows)
    write_json(RF/'online_parity.json', dict(at=now(), status='PASS' if ok else 'FAIL', images=[i['id'] for i in ims], rows=rows, note='checked before any C2 metric; all 40 re-checked during latency'))
    task('C2-05', 'DONE' if ok else 'BLOCKED', f"online_parity.json {'PASS' if ok else 'FAIL'} (val 6/7/8, online == offline)")
    print('ONLINE', rows, flush=True)
    assert ok


if __name__ == '__main__':
    main()
