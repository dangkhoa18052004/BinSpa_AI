"""F2-08 export verification (EMA60 primary, live technical on train only) and F2-09 P0 inference of FT2 on 40 val + reproduction
of the B0/NB1/C1/FT1 reference caches and threshold results (no reference re-inference needed when hashes and metrics match)."""
import csv
import gc
import numpy as np
import torch
from .common import *
from scripts.post_pilot_inference_audit_v1.engine import PassPredictor, flatten, merge_trace, record, merged_record, load_image
from scripts.skin_multicondition_v4.cache import Cache
from scripts.skin_multicondition_v1.evaluation.evaluator import coco_metrics, validate_predictions

T = UF/'train'


def verify_exports():
    man = read_json(T/'run_manifest.json')
    assert man['status'] == 'COMPLETE' and man['updates'] == UPDATES and man['epochs'] == EPOCHS and man['EMA_updates'] == UPDATES and man['criterion_updates'] == EPOCHS
    ck = torch.load(T/'last.pt', map_location='cpu', weights_only=False)
    out = dict(run_manifest_status=man['status'], updates=man['updates'], EMA_updates=man['EMA_updates'], criterion_updates=man['criterion_updates'], retries=man['retries'],
               attempted_windows=man['attempted_windows'], BN_counter=man['BN_counter'])
    for name, key in [('EMA', 'ema'), ('live', 'model')]:
        p = T/f'final_{name}.pt'
        assert sha(p) == man['checkpoints'][p.name]
        ex = torch.load(p, map_location='cpu', weights_only=False)['model']
        ref = ck[key].half().state_dict()
        diff = max(float((ex.state_dict()[k].float()-v.float()).abs().max()) for k, v in ref.items() if v.is_floating_point())
        out[name] = dict(path=str(p), sha256=sha(p), dtype=str(next(ex.parameters()).dtype), matches_last_checkpoint_fp16=diff == 0., max_abs_diff=diff, nc=ex.model[-1].nc,
                         names=list(ex.names.values()) == LABELS, tensors=len(ex.state_dict()))
    ema, live = (torch.load(T/f'final_{n}.pt', map_location='cpu', weights_only=False)['model'].state_dict() for n in ['EMA', 'live'])
    out['EMA_differs_from_live'] = any(not torch.equal(ema[k], live[k]) for k in ema if ema[k].is_floating_point())
    b0 = torch.load(B0, map_location='cpu', weights_only=False)['ema'].state_dict()
    out['EMA_differs_from_B0'] = any(not torch.equal(ema[k], b0[k]) for k in ema if ema[k].is_floating_point())
    ft1 = torch.load(FT1, map_location='cpu', weights_only=False)['model'].state_dict()
    out['EMA_differs_from_FT1'] = any(not torch.equal(ema[k], ft1[k]) for k in ema if ema[k].is_floating_point())
    return out


def ref_metrics(coco):
    """Recompute B0/NB1/C1 metrics from cached predictions and stored threshold results; compare with their reports."""
    folds = read_json(FOLDS)['folds']
    src = dict(B0=(B0_REC, PP/'threshold_search', 'B0_P0'), NB1=(NB1_REC, NB1R/'threshold_search', 'NB1'), C1=(C1_REC, C1R/'threshold_search', 'SYS'), FT1=(FT1_REC, FT1R/'threshold_search', 'FT1'))
    rep = {('B0', s): r for r in csv.DictReader(open(NB1R/'comparison.csv', encoding='utf8')) if r['model'] == 'B0' for s in [r['scope']]}
    rep.update({('NB1', r['scope']): r for r in csv.DictReader(open(NB1R/'comparison.csv', encoding='utf8')) if r['model'] == 'NB1_EMA60'})
    rep.update({('C1', r['scope']): r for r in csv.DictReader(open(C1R/'comparison.csv', encoding='utf8')) if r['model'] == 'B0+NB1_routed'})
    rep.update({('FT1', r['scope']): dict(r, AP500=r['AP50_95_500']) for r in csv.DictReader(open(FT1R/'comparison.csv', encoding='utf8')) if r['model'] == 'FT1_B0-FT-NB1_EMA60'})
    il = dict(read_json(RF/'input_lock.json')['references'], FT1_predictions=dict(sha256=read_json(RF/'input_lock.json')['FT1']['predictions_sha256']))
    out = {}
    for k, (rec, tdir, pre) in src.items():
        recs = read_jsonl(rec)
        if k == 'C1':
            recs = [dict(r, predictions=[{a: b for a, b in p.items() if a != 'source'} for p in r['predictions']]) for r in recs]
        c = Cache(coco, recs)
        ap = coco_metrics(coco, validate_predictions(coco, recs, 500), 500)
        full = read_json(tdir/f'{pre}_full/result.json')
        held = {}
        for f in folds:
            r = read_json(tdir/f"{pre}_{f['name']}/result.json")
            assert not set(r['fit_ids']) & set(f['held_ids'])
            held.update({iid: r['thresholds'] for iid in f['held_ids']})
        m = dict(full40_fixed=c.metrics(THRESHOLDS), full40_refit=c.metrics(full['thresholds']), merged_held40=c.metrics(held))
        cmp = {s: dict(TP=m[s]['TP'], FP=m[s]['FP'], reported_TP=int(rep[(k, s)]['TP']), reported_FP=int(rep[(k, s)]['FP']), AP_reported=float(rep[(k, s)]['AP500']), AP=ap['AP50_95'],
                       match=m[s]['TP'] == int(rep[(k, s)]['TP']) and m[s]['FP'] == int(rep[(k, s)]['FP']) and abs(ap['AP50_95']-float(rep[(k, s)]['AP500'])) <= 1e-9) for s in m}
        out[k] = dict(predictions=str(rec), sha256=sha(rec), sha_matches_input_lock=sha(rec) == il[f'{k}_predictions']['sha256'] if f'{k}_predictions' in il else sha(rec) == read_json(RF/'input_lock.json')['C1']['predictions_sha256'],
                      thresholds_dir=str(tdir), scopes=cmp, full_refit_equals_fit_metrics=m['full40_refit']['TP'] == full['fit_metrics']['TP'] and m['full40_refit']['FP'] == full['fit_metrics']['FP'],
                      profile='P0 (B0/NB1 single detector; C1 locked routing pipeline)', reinference=False)
    return out


def main():
    quiet_ultralytics()
    protected_check()
    assert_locked()
    task('F2-08', 'IN_PROGRESS', 'export verification')
    with session('cpu', 'F2-08_export_verify'):
        ver = verify_exports()
    coco = read_json(DATA/'coco/val.json')
    train = read_json(DATA/'coco/train.json')
    out = RF/'validation/FT2'
    assert not (out/'predictions.jsonl').exists(), 'FT2 val inference already done'
    with session('gpu', 'F2-08_09_infer'):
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
        ok8 = ver['EMA']['matches_last_checkpoint_fp16'] and ver['live']['matches_last_checkpoint_fp16'] and ver['EMA_differs_from_live'] and ver['EMA_differs_from_B0'] and ver['EMA_differs_from_FT1'] and all(v['train_repeat_identical'] for v in tech.values())
        write_json(RF/'export_verification.json', dict(at=now(), **ver, primary='final_EMA.pt', candidate_locked=ok8))
        task('F2-08', 'DONE' if ok8 else 'BLOCKED', f"export_verification.json; final_EMA sha {ver['EMA']['sha256'][:12]} locked as the only candidate")
        assert ok8
        task('F2-09', 'IN_PROGRESS', 'val inference')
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
            traces.append(dict(image_id=im['id'], passes=len(ps), raw=len(pr), after_nms=len(kept), cap2000_hit=len(kept) > 2000, output=len(top), decode_events=len(ev),
                               decode_invalidations=sum(bool(e.get('invalidated')) for e in ev)))
        im0 = coco['images'][0]
        pr0 = flatten(pred.predict_image(load_image(im0), im0['id'], include_detail=False)[0])
        again = record(im0['id'], im0['width'], im0['height'], pr0, merge_trace(pr0)[2])
        del pred
    jsonl(out/'predictions.jsonl', recs)
    jsonl(out/'passes.jsonl', traces)
    with session('cpu', 'F2-09_reference_reproduction'):
        refs = ref_metrics(coco)
        write_json(RF/'reference_reproduction.json', dict(at=now(), references=refs, all_match=all(all(s['match'] for s in v['scopes'].values()) and v['full_refit_equals_fit_metrics'] for v in refs.values()),
                                                          note='B0/NB1/C1/FT1 predictions and threshold results reused (no re-inference): hashes, folds, search, evaluator unchanged; metrics recomputed and compared'))
    ids = sorted(r['image_id'] for r in recs)
    integ = dict(images=len(recs), ids_equal_val=ids == sorted(i['id'] for i in coco['images']), max_output=max(len(r['predictions']) for r in recs), repeat_first_exact=again == recs[0],
                 predictions_sha256=sha(out/'predictions.jsonl'), weights_sha256=sha(T/'final_EMA.pt'), cap2000_hit_images=sum(t['cap2000_hit'] for t in traces))
    write_json(out/'inference_summary.json', dict(at=now(), profile='P0', **integ))
    rr = read_json(RF/'reference_reproduction.json')['all_match']
    ok = integ['ids_equal_val'] and integ['max_output'] <= 500 and integ['repeat_first_exact'] and rr
    task('F2-09', 'DONE' if ok else 'BLOCKED', f"validation/FT2/predictions.jsonl (40 images, cap500, repeat exact {integ['repeat_first_exact']}), reference_reproduction.json (all match {rr})")
    print('INFER', integ, rr, flush=True)
    assert ok


if __name__ == '__main__':
    main()
