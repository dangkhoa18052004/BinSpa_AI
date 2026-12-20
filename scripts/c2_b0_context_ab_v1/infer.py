"""P0 inference of one finished main run (EMA of last.pt, epoch 30) on val40 + system composition C2-<cell>.
Writes raw per-image pass arrays, detector top500 records and C2-<cell> top500 records. Computes NO metric.
  python -m scripts.c2_b0_context_ab_v1.infer --cell A42"""
import argparse
import numpy as np
import torch
from scripts.post_pilot_inference_audit_v1.engine import PassPredictor, flatten, merge_trace, record, merged_record, pack, unpack, load_image
from scripts.c2_ft2_b0_routing_v1.route import tag, routed, ft2_raw, strip
from scripts.c2_ft2_b0_routing_v1.common import ROUTE2
from collections import Counter
from .common import *

PRED = UF/'predictions'
RAW = UF/'raw'


def final_run_dir(cell):
    st = read_json(UF/'runner_state.json')
    return UF/'train'/st['cells'][cell]['run']


def verify_run(rdir):
    m = read_json(rdir/'run_manifest.json')
    log = read_jsonl(rdir/'epoch_log.jsonl')
    ck = torch.load(rdir/'weights/last.pt', map_location='cpu', weights_only=False)
    ema = {k: v for k, v in ck['ema'].state_dict().items() if v.is_floating_point()}
    b0 = {k: v for k, v in torch.load(B0, map_location='cpu', weights_only=False)['ema'].state_dict().items() if v.is_floating_point()}
    inputs = {k: sum(r['inputs'].get(k, 0) for r in log) for k in ('full', 'tile')}
    out = dict(status=m['status'], epochs_logged=len({r['epoch'] for r in log}), last_epoch=ck['epoch']+1, optimizer_steps=sum(r['optimizer_steps'] for r in log),
               amp_skipped=sum(r['amp_skipped_steps'] for r in log), ema_updates=int(ck['updates']), inputs=inputs,
               e2e_updates_final=log[-1]['e2e_updates'], lr_final=log[-1]['lr'], ema_finite=all(bool(torch.isfinite(v).all()) for v in ema.values()),
               ema_differs_from_B0=any(not torch.equal(ema[k], b0[k]) for k in ema), validate_calls=log[-1]['validate_calls'],
               validate_noop_only_at_final_epoch=all(r['validate_calls'] == (1 if r['epoch'] == 30 else 0) for r in log),
               no_validation_artifacts=not any((rdir/f).exists() for f in ('validation_model.pt', 'val_epoch_30.json', 'weights/best.pt')),
               last_pt_sha256=sha(rdir/'weights/last.pt'))
    out['ok'] = (out['status'] == 'COMPLETE' and out['epochs_logged'] == 30 and out['last_epoch'] == 30 and out['optimizer_steps'] == UPDATES
                 and out['ema_updates'] == UPDATES and inputs == {'full': 5700, 'tile': 5700} and out['ema_finite'] and out['ema_differs_from_B0']
                 and out['e2e_updates_final'] == 30 and out['validate_noop_only_at_final_epoch'] and out['no_validation_artifacts'])
    return out


def main(cell):
    rdir = final_run_dir(cell)
    ver = verify_run(rdir)
    assert ver['ok'], ver
    coco = read_json(VAL)
    rawd, dd, sd_ = RAW/cell, PRED/cell, PRED/f'C2-{cell}'
    assert not (dd/'detector.jsonl').exists(), 'already inferred'
    rawd.mkdir(parents=True, exist_ok=True)
    recs, traces = [], []
    with gpu_lock(f'infer_{cell}'), session('gpu', f'infer_{cell}'):
        t = time.monotonic()
        pred = PassPredictor(rdir/'weights/last.pt')
        for im in coco['images']:
            img = load_image(im)
            ps, ev, _ = pred.predict_image(img, im['id'], include_detail=False)
            pr = flatten(ps)
            kept, cap, top = merge_trace(pr)
            r = record(im['id'], img.shape[1], img.shape[0], pr, top)
            assert r == merged_record(im['id'], img.shape[1], img.shape[0], pr)
            recs.append(r)
            np.savez_compressed(rawd/f"{im['id']}.npz", **pack(ps), kept=np.asarray(kept, np.int32))
            traces.append(dict(image_id=im['id'], passes=len(ps), raw=len(pr), after_nms=len(kept), output=len(top), cap2000_hit=len(kept) > 2000,
                               decode_invalidations=sum(bool(e.get('invalidated')) for e in ev)))
        im0 = coco['images'][0]
        p0 = flatten(pred.predict_image(load_image(im0), im0['id'], include_detail=False)[0])
        repeat = record(im0['id'], im0['width'], im0['height'], p0, merge_trace(p0)[2]) == recs[0]
        sec = time.monotonic()-t
    jsonl(dd/'detector.jsonl', recs)
    jsonl(dd/'passes.jsonl', traces)
    # system composition from raw (cache of FT2_2026 + this run), offline
    sysrec, qa = [], Counter()
    for im in coco['images']:
        iid = im['id']
        fr = unpack(np.load(rawd/f'{iid}.npz'))
        qa['raw_reproduces_detector'] += record(iid, im['width'], im['height'], fr, merge_trace(fr)[2]) == next(r for r in recs if r['image_id'] == iid)
        sel, kept, cap, top = routed(ft2_raw(iid), tag(fr, 'B0'))
        preds = [sel[i] for i in top]
        qa['le500'] += len(preds) <= 500
        qa['source_ok'] += all(p['source'] == ROUTE2[p['class_id']] for p in preds)
        qa['sorted'] += all(preds[i]['detector_score'] >= preds[i+1]['detector_score'] for i in range(len(preds)-1))
        sysrec.append(dict(image_id=iid, image_size=[im['width'], im['height']], predictions=strip(preds)))
    jsonl(sd_/'system.jsonl', sysrec)
    ok = all(v == 40 for v in qa.values()) and len(qa) == 4 and repeat
    out = dict(at=now(), cell=cell, run=rdir.name, verify=ver, images=len(recs), seconds=sec, repeat_first_image_identical=repeat, system_qa=dict(qa),
               detector_sha256=sha(dd/'detector.jsonl'), system_sha256=sha(sd_/'system.jsonl'), status='PASS' if ok else 'FAIL',
               max_output=max(len(r['predictions']) for r in recs), cap2000_hit_images=sum(t['cap2000_hit'] for t in traces))
    write_json(dd/'inference_qa.json', out)
    print('INFER', cell, out['status'], dict(qa), repeat, round(sec, 1), flush=True)
    assert ok


if __name__ == '__main__':
    from collections import Counter
    ap = argparse.ArgumentParser()
    ap.add_argument('--cell', required=True)
    main(ap.parse_args().cell)
