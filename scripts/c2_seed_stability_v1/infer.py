"""S-09 per training seed: export verification (EMA60 primary), P0 pass-level inference of FT2_s on val40 (raw saved + merged FT2_s predictions),
C2_s = locked C2 routing/pipeline on raw proposals (B0 raw P0 reused), QA, and online (live B0 + FT2_s) == offline parity on val 6/7/8.

  python -m scripts.c2_seed_stability_v1.infer --seed 43
"""
import argparse
from collections import Counter
import numpy as np
import torch
from .common import *
from scripts.c2_ft2_b0_routing_v1.route import tag, routed, b0_raw
from scripts.post_pilot_inference_audit_v1.engine import PassPredictor, flatten, merge_trace, record, merged_record, pack, unpack, load_image


def key(p):
    return (p['class_id'], round(p['detector_score'], 8), tuple(round(v, 4) for v in p['bbox_xyxy']))


def verify_exports(T):
    man = read_json(T/'run_manifest.json')
    assert man['status'] == 'COMPLETE' and man['updates'] == UPDATES and man['epochs'] == EPOCHS and man['EMA_updates'] == UPDATES and man['criterion_updates'] == EPOCHS
    ck = torch.load(T/'last.pt', map_location='cpu', weights_only=False)
    out = dict(run_manifest_status=man['status'], seed=man['seed'], updates=man['updates'], EMA_updates=man['EMA_updates'], criterion_updates=man['criterion_updates'], retries=man['retries'],
               attempted_windows=man['attempted_windows'], BN_counter=man['BN_counter'], last_pt_seed=ck.get('seed'), last_pt_run=ck.get('run'))
    for name, k in [('EMA', 'ema'), ('live', 'model')]:
        p = T/f'final_{name}.pt'
        assert sha(p) == man['checkpoints'][p.name]
        ex = torch.load(p, map_location='cpu', weights_only=False)['model']
        ref = ck[k].half().state_dict()
        diff = max(float((ex.state_dict()[q].float()-v.float()).abs().max()) for q, v in ref.items() if v.is_floating_point())
        out[name] = dict(path=str(p), sha256=sha(p), matches_last_checkpoint_fp16=diff == 0., max_abs_diff=diff, nc=ex.model[-1].nc, names=list(ex.names.values()) == LABELS, tensors=len(ex.state_dict()))
    ema = torch.load(T/'final_EMA.pt', map_location='cpu', weights_only=False)['model'].state_dict()
    for nm, path, kk in [('live', T/'final_live.pt', 'model'), ('B0', B0, 'ema'), ('FT2_2026', FT2, 'model')]:
        o = torch.load(path, map_location='cpu', weights_only=False)[kk].state_dict()
        out[f'EMA_differs_from_{nm}'] = any(not torch.equal(ema[q], o[q]) for q in ema if ema[q].is_floating_point())
    return out


def main(seed):
    quiet_ultralytics()
    protected_check()
    ev = read_json(RF/'evaluation_lock.json')
    assert ev['status'] == 'LOCKED' and all(sha(ROOT/f) == h for f, h in ev['evaluator_code'].items())
    T = US(seed)/'train'
    raw_dir, vdir, cdir = US(seed)/'raw/FT2', RS(seed)/'validation/FT2', RS(seed)/'predictions_C2'
    assert not (vdir/'predictions.jsonl').exists() and not raw_dir.exists(), 'already inferred'
    task('S-09', 'IN_PROGRESS', f'seed {seed}')
    with session('cpu', f'S-09_seed{seed}_export_verify'):
        ver = verify_exports(T)
    ok8 = ver['EMA']['matches_last_checkpoint_fp16'] and ver['live']['matches_last_checkpoint_fp16'] and ver['EMA_differs_from_live'] and ver['EMA_differs_from_B0'] and ver['EMA_differs_from_FT2_2026'] \
        and ver['last_pt_seed'] == seed and ver['seed'] == seed
    assert ok8, ver
    coco = read_json(DATA/'coco/val.json')
    train = read_json(DATA/'coco/train.json')
    fixed = [i['id'] for i in sorted(coco['images'], key=lambda i: i['id'])[:3]]
    raw_dir.mkdir(parents=True)
    recs, traces, online = [], [], {}
    with session('gpu', f'S-09_seed{seed}_infer'):
        pred = PassPredictor(T/'final_EMA.pt')
        rs = []
        for im in sorted(train['images'], key=lambda i: i['id'])[:2]:
            img = load_image(im)
            rs.append(flatten(pred.predict_image(img, im['id'], include_detail=False)[0]) == flatten(pred.predict_image(img, im['id'], include_detail=False)[0]))
        ver['train_repeat_identical'] = all(rs)
        pb = PassPredictor(B0)
        for im in coco['images']:
            img = load_image(im)
            assert [img.shape[1], img.shape[0]] == [im['width'], im['height']]
            ps, ev_, _ = pred.predict_image(img, im['id'], include_detail=False)
            pr = flatten(ps)
            kept, cap, top = merge_trace(pr)
            r = record(im['id'], img.shape[1], img.shape[0], pr, top)
            assert r == merged_record(im['id'], img.shape[1], img.shape[0], pr)
            recs.append(r)
            np.savez_compressed(raw_dir/f"{im['id']}.npz", **pack(ps), kept=np.asarray(kept, np.int32))
            traces.append(dict(image_id=im['id'], passes=len(ps), raw=len(pr), after_nms=len(kept), cap2000_hit=len(kept) > 2000, output=len(top), decode_events=len(ev_),
                               decode_invalidations=sum(bool(e.get('invalidated')) for e in ev_)))
            if im['id'] in fixed:
                b = tag(flatten(pb.predict_image(img, im['id'], include_detail=False)[0]), 'B0')
                sel, k2, c2, t2 = routed(tag(pr, 'FT2'), b)
                online[im['id']] = [sel[i] for i in t2]
        im0 = coco['images'][0]
        pr0 = flatten(pred.predict_image(load_image(im0), im0['id'], include_detail=False)[0])
        again = record(im0['id'], im0['width'], im0['height'], pr0, merge_trace(pr0)[2])
    jsonl(vdir/'predictions.jsonl', recs)
    jsonl(vdir/'passes.jsonl', traces)
    write_json(RS(seed)/'export_verification.json', dict(at=now(), **ver, primary='final_EMA.pt', candidate_locked=ok8 and ver['train_repeat_identical']))
    # ---- C2_s build (offline, from saved raw)
    with session('cpu', f'S-09_seed{seed}_combine'):
        alone = dict(B0={r['image_id']: r for r in read_jsonl(B0_REC)}, FT2={r['image_id']: r for r in recs})
        c2, trace = [], []
        removed = {s: Counter() for s in ['B0', 'FT2']}
        added = {s: Counter() for s in ['B0', 'FT2']}
        qa = Counter()
        exact_raw = []
        for im in coco['images']:
            iid = im['id']
            z = np.load(raw_dir/f'{iid}.npz')
            fr = unpack(z)
            exact_raw.append(record(iid, im['width'], im['height'], fr, merge_trace(fr)[2]) == alone['FT2'][iid])
            sel, kept, cap, top = routed(tag(fr, 'FT2'), b0_raw(iid))
            preds = [sel[i] for i in top]
            c2.append(dict(image_id=iid, image_size=[im['width'], im['height']], predictions=preds))
            qa['le500'] += len(preds) <= 500
            qa['source_ok'] += all(p['source'] == ROUTE2[p['class_id']] for p in preds)
            qa['coords_ok'] += all(0 <= p['bbox_xyxy'][0] <= p['bbox_xyxy'][2] <= im['width'] and 0 <= p['bbox_xyxy'][1] <= p['bbox_xyxy'][3] <= im['height'] for p in preds)
            qa['sorted_desc'] += all(preds[i]['detector_score'] >= preds[i+1]['detector_score'] for i in range(len(preds)-1))
            src = Counter(p['source'] for p in preds)
            row = dict(image_id=iid, output=len(preds), output_FT2=src['FT2'], output_B0=src['B0'], cap2000_hit=len(kept) > 2000)
            for s in ['B0', 'FT2']:
                mine = {key(p) for p in alone[s][iid]['predictions'] if ROUTE2[p['class_id']] == s}
                sysk = {key(p) for p in preds if p['source'] == s}
                for k in mine-sysk:
                    removed[s][LABELS[k[0]]] += 1
                for k in sysk-mine:
                    added[s][LABELS[k[0]]] += 1
                row.update({f'{s}_removed_by_shared_cap': len(mine-sysk), f'{s}_added_by_freed_slots': len(sysk-mine)})
            trace.append(row)
        jsonl(cdir/'predictions.jsonl', c2)
        jsonl(cdir/'trace.jsonl', trace)
        off = {r['image_id']: r['predictions'] for r in c2}
        par = {iid: online[iid] == off[iid] for iid in fixed}
        okc = all(v == 40 for v in qa.values()) and len(qa) == 4 and all(exact_raw) and all(par.values()) and sorted(off) == sorted(i['id'] for i in coco['images'])
        write_json(RS(seed)/'merge_trace_summary.json', dict(at=now(), status='PASS' if okc else 'FAIL', seed=seed, C2_predictions_sha256=sha(cdir/'predictions.jsonl'), FT2_predictions_sha256=sha(vdir/'predictions.jsonl'),
                                                             raw_reproduces_FT2_s_predictions=sum(exact_raw), qa_images_passing=dict(qa), online_equals_offline_fixed_images=par,
                                                             images_at_500=sum(t['output'] == 500 for t in trace), mean_output=dict(FT2=float(np.mean([t['output_FT2'] for t in trace])), B0=float(np.mean([t['output_B0'] for t in trace]))),
                                                             routed_class_boxes_removed_by_shared_cap={s: dict(v) for s, v in removed.items()}, routed_class_boxes_added_from_freed_slots={s: dict(v) for s, v in added.items()},
                                                             FT2_inference=dict(images=len(recs), max_output=max(len(r['predictions']) for r in recs), repeat_first_exact=again == recs[0], cap2000_hit_images=sum(t['cap2000_hit'] for t in traces))))
    done = all(read_json(RS(s)/'merge_trace_summary.json')['status'] == 'PASS' for s in SEEDS_NEW if (RS(s)/'merge_trace_summary.json').exists())
    task('S-09', 'DONE' if done and all((RS(s)/'merge_trace_summary.json').exists() for s in SEEDS_NEW) else 'IN_PROGRESS', f'seed {seed}: export verified, FT2_s raw/predictions, C2_s built (QA {okc}), online==offline {par}')
    print('INFER', seed, okc, par, dict(qa), sum(exact_raw), again == recs[0], flush=True)
    assert okc and again == recs[0]


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, required=True)
    main(ap.parse_args().seed)
