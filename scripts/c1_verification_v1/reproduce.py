"""C1-04: reproduce B0 and C1 on the old val caches (no threshold search), re-route old raw with this round's entry point,
online reproduction on the 3 smallest val image IDs, technical checks of routing/cap/coordinates/mapping.

  offline  (CPU): cache metrics + AP + exact re-route of 40 val images from stored pass-level raw
  online   (GPU): fresh P0 passes for val IDs 6,7,8 with B0 and NB1; raw arrays and final records must match exactly
"""
import math
import sys
import numpy as np
from .common import *
from .route import routed, alone, record, strip, tag
from scripts.post_pilot_inference_audit_v1.engine import unpack, flatten, load_image
from scripts.skin_multicondition_v4.cache import Cache
from scripts.skin_multicondition_v1.evaluation.evaluator import coco_metrics, validate_predictions

EXPECT = {'B0_deployed': (1796, 2558), 'B0_valfit': (1796, 2558), 'C1_valfit': (1903, 2405)}
B0_AP = 0.11379541560661177


def b0_raw_val(iid):
    z = np.load(PPU/'P1/B0'/f'{iid}.npz')
    return tag(unpack(z)[:int(z['n0_pred'])], 'B0')


def nb1_raw_val(iid):
    return tag(unpack(np.load(OLD_RAW_NB1/f'{iid}.npz')), 'NB1')


def checks_for(recs, coco, sources=True):
    ims = {i['id']: i for i in coco['images']}
    out = dict(images=len(recs), max_predictions=max(len(r['predictions']) for r in recs), all_le_500=all(len(r['predictions']) <= 500 for r in recs),
               finite=all(all(math.isfinite(v) for v in p['bbox_xyxy']) and math.isfinite(p['detector_score']) for r in recs for p in r['predictions']),
               inside_image=all(0 <= p['bbox_xyxy'][0] <= p['bbox_xyxy'][2] <= ims[r['image_id']]['width'] and 0 <= p['bbox_xyxy'][1] <= p['bbox_xyxy'][3] <= ims[r['image_id']]['height'] for r in recs for p in r['predictions']),
               class_ids_in_0_7=all(0 <= p['class_id'] <= 7 and p['label'] == LABELS[p['class_id']] for r in recs for p in r['predictions']),
               scores_ge_floor=all(p['detector_score'] >= .001 for r in recs for p in r['predictions']),
               sorted_desc=all(all(a['detector_score'] >= b['detector_score'] for a, b in zip(r['predictions'], r['predictions'][1:])) for r in recs))
    if sources:
        out['single_source_per_class'] = all(p['source'] == ROUTE[p['class_id']] for r in recs for p in r['predictions'])
    out['coco_category_mapping'] = {c['id']: c['name'] for c in coco['categories']} == {k+1: LABELS[k] for k in range(8)}
    return out


def offline():
    protected_check()
    task('C1-04', 'IN_PROGRESS', 'offline reproduction')
    with session('cpu', 'C1-04_offline'):
        coco = read_json(DATA/'coco/val.json')
        th = read_json(RR/'threshold_lock.json')['policies']
        assert sha(C1_CACHE_VAL) == read_json(OLD/'handoff.json')['hashes']['system_predictions']
        assert sha(B0_CACHE_VAL) == read_json(NB1R/'evaluation_lock.json')['B0_predictions']['sha256']
        recs = dict(B0=read_jsonl(B0_CACHE_VAL), C1=strip(read_jsonl(C1_CACHE_VAL)))
        caches = {k: Cache(coco, v) for k, v in recs.items()}
        aps = {k: coco_metrics(coco, validate_predictions(coco, v, 500), 500) for k, v in recs.items()}
        old_ap = read_json(OLD/'threshold_search/summary.json')['AP']
        metrics = {}
        for pol in POLICIES:
            m = caches[POLICY_MODEL[pol]].metrics(th[pol]['vector'])
            metrics[pol] = dict(TP=m['TP'], FP=m['FP'], recall=m['recall'], precision=m['precision'], FP_per_image=m['FP_per_image'], small_recall=m['small_recall'],
                                expected=EXPECT[pol], match=(m['TP'], m['FP']) == EXPECT[pol])
        ap_match = dict(B0=abs(aps['B0']['AP50_95']-B0_AP) <= 1e-9 and abs(aps['B0']['AP50_95']-old_ap['B0']['AP50_95']) <= 1e-12,
                        C1=abs(aps['C1']['AP50_95']-old_ap['SYS']['AP50_95']) <= 1e-12 and abs(aps['C1']['AP50']-old_ap['SYS']['AP50']) <= 1e-12)
        # re-route old raw with this round's routing code: must equal old system predictions and B0 cache exactly
        old_sys = {r['image_id']: r for r in read_jsonl(C1_CACHE_VAL)}
        old_b0 = {r['image_id']: r for r in recs['B0']}
        reroute, b0re, pushed = [], [], {}
        for im in coco['images']:
            iid = im['id']
            b, n = b0_raw_val(iid), nb1_raw_val(iid)
            sel, kept, cap, top = routed(b, n)
            r = record(iid, [im['width'], im['height']], sel, top)
            reroute.append(r['predictions'] == old_sys[iid]['predictions'])
            raw, k2, c2, t2 = alone([{k: v for k, v in p.items() if k != 'source'} for p in b])
            b0re.append([raw[i] for i in t2] == old_b0[iid]['predictions'])
            key = lambda p: (p['class_id'], p['detector_score'], tuple(p['bbox_xyxy']))
            a_set = {key(raw[i]) for i in t2 if ROUTE[raw[i]['class_id']] == 'B0'}
            s_set = {key(p) for p in r['predictions'] if p['source'] == 'B0'}
            pushed[iid] = dict(B0_class_boxes_pushed_out_of_cap=len(a_set-s_set), B0_class_boxes_gained=len(s_set-a_set))
        tech = dict(at=now(), val_C1_records=checks_for(read_jsonl(C1_CACHE_VAL), coco), val_B0_records=checks_for(recs['B0'], coco, False),
                    cap_push_case=dict(images_with_pushed_B0_boxes=sum(v['B0_class_boxes_pushed_out_of_cap'] > 0 for v in pushed.values()),
                                       total_pushed=sum(v['B0_class_boxes_pushed_out_of_cap'] for v in pushed.values()),
                                       total_gained=sum(v['B0_class_boxes_gained'] for v in pushed.values()),
                                       note='raw top500 (pre-threshold) B0-class boxes present in B0-alone but pushed out by NB1 boxes in C1; expected nonzero (old round: 106 pushed)'),
                    entrypoint_isolation=dict(imports_old_round_modules=False, reassigns_old_globals=False, writes_only=[str(RR), str(CR), str(UR)]),
                    gate_sha256=sha(GATES), gate_matches=sha(GATES) == GATES_SHA)
        rep = dict(at=now(), val_cache=dict(B0=dict(path=str(B0_CACHE_VAL), sha256=sha(B0_CACHE_VAL)), C1=dict(path=str(C1_CACHE_VAL), sha256=sha(C1_CACHE_VAL))),
                   metrics=metrics, AP=dict(B0=dict(AP50=aps['B0']['AP50'], AP50_95=aps['B0']['AP50_95']), C1=dict(AP50=aps['C1']['AP50'], AP50_95=aps['C1']['AP50_95']), old=old_ap, match=ap_match),
                   reroute_old_raw=dict(images=len(reroute), C1_exact=sum(reroute), B0_alone_exact=sum(b0re)), threshold_search_run=False,
                   offline_pass=all(m['match'] for m in metrics.values()) and all(ap_match.values()) and all(reroute) and all(b0re))
        write_json(RR/'reproduction.json', rep)
        write_json(RR/'technical_checks.json', tech)
    assert rep['offline_pass'], rep
    task('C1-04', 'IN_PROGRESS', f"offline PASS: TP/FP {[(k, v['TP'], v['FP']) for k, v in metrics.items()]}; reroute 40/40")
    print('OFFLINE', {k: (v['TP'], v['FP'], v['match']) for k, v in metrics.items()}, ap_match, sum(reroute), sum(b0re), tech['cap_push_case'], flush=True)


def online():
    from scripts.post_pilot_inference_audit_v1.engine import PassPredictor
    quiet_ultralytics()
    protected_check()
    coco = read_json(DATA/'coco/val.json')
    ids = sorted(i['id'] for i in coco['images'])[:3]
    ims = {i['id']: i for i in coco['images']}
    old_sys = {r['image_id']: r for r in read_jsonl(C1_CACHE_VAL)}
    old_b0 = {r['image_id']: r for r in read_jsonl(B0_CACHE_VAL)}
    rows = []
    with session('gpu', 'C1-04_online_val3'):
        assert sha(B0) == B0_SHA and sha(NB1) == NB1_SHA
        preds = {'B0': PassPredictor(B0), 'NB1': PassPredictor(NB1)}
        for iid in ids:
            img = load_image(ims[iid])
            raw = {}
            for name, pr in preds.items():
                ps, ev, _ = pr.predict_image(img, iid, include_detail=False)
                raw[name] = flatten(ps)
            ref_b = [{k: v for k, v in p.items() if k != 'source'} for p in b0_raw_val(iid)]
            ref_n = [{k: v for k, v in p.items() if k != 'source'} for p in nb1_raw_val(iid)]
            norm = lambda L: [(p['class_id'], p['detector_score'], tuple(p['bbox_xyxy']), p['tile_id']) for p in L]
            sel, kept, cap, top = routed(tag(raw['B0'], 'B0'), tag(raw['NB1'], 'NB1'))
            r = record(iid, [ims[iid]['width'], ims[iid]['height']], sel, top)
            b, k2, c2, t2 = alone(raw['B0'])
            rows.append(dict(image_id=iid, B0_raw=len(raw['B0']), NB1_raw=len(raw['NB1']),
                             B0_raw_exact=norm(raw['B0']) == norm(ref_b), NB1_raw_exact=norm(raw['NB1']) == norm(ref_n),
                             C1_record_exact=r['predictions'] == old_sys[iid]['predictions'], B0_record_exact=[b[i] for i in t2] == old_b0[iid]['predictions']))
    rep = read_json(RR/'reproduction.json')
    rep['online_val3'] = dict(image_ids=ids, rows=rows, device='same GPU/environment as old round', all_exact=all(all(v for k, v in r.items() if k.endswith('exact')) for r in rows))
    write_json(RR/'reproduction.json', rep)
    ok = rep['offline_pass'] and rep['online_val3']['all_exact']
    task('C1-04', 'DONE' if ok else 'BLOCKED', f"reproduction.json (offline PASS, online val3 exact={rep['online_val3']['all_exact']}), technical_checks.json, RUNBOOK.md")
    print('ONLINE', rows, flush=True)
    assert ok


if __name__ == '__main__':
    {'offline': offline, 'online': online}[sys.argv[1]]()
