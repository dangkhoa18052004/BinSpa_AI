"""Step 0 (after lock, before any new analysis): reproduce historical records and metrics from caches.
  python -m scripts.c2_operating_point_audit_v1.reproduce"""
import csv
import numpy as np
from scripts.post_pilot_inference_audit_v1.engine import merge_trace, record, unpack
from scripts.c2_ft2_b0_routing_v1.route import routed, ft2_raw, b0_raw, strip, tag
from scripts.skin_multicondition_v1.evaluation.evaluator import coco_metrics, validate_predictions
from scripts.c2_post_lineage_development_v1.sensitivity import subset_coco
from .common import *

HIST = {('B0', 'S0'): (1780, 2580), ('C2', 'S0'): (1962, 2306), ('B0', 'S3'): (1615, 2297), ('C2', 'S3'): (1802, 2099)}


def main():
    with session('reproduce'):
        assert_locked()
        coco = read_json(VAL)
        ims = {i['id']: i for i in coco['images']}
        ids0 = sorted(ims)
        ids3 = [i for i in ids0 if i not in S3_DROP]
        out = dict(at=now(), checks={})
        # 1. file hashes vs the A/B round
        base = read_json(ABR/'protected_baseline.json')['files']
        hs = {}
        hs['B0'] = dict(got=sha(B0_REC), expected=base[rel(B0_REC)])
        hs['C2'] = dict(got=sha(C2_REC), expected=base[rel(C2_REC)])
        for c in CELLS:
            q = read_json(AB/'predictions'/c/'inference_qa.json')
            hs[c] = dict(got=sha(record_path(c)), expected=q['detector_sha256'])
            hs[f'C2-{c}'] = dict(got=sha(record_path(f'C2-{c}')), expected=q['system_sha256'])
        for v in hs.values():
            v['ok'] = v['got'] == v['expected']
        out['checks']['record_sha256'] = dict(files=hs, ok=all(v['ok'] for v in hs.values()))
        # 2. recompose from raw caches
        recs = {n: {r['image_id']: r for r in records(n)} for n in ['B0', 'C2']+CELLS+SYSTEMS}
        rc = {n: 0 for n in ['B0', 'C2']+CELLS+SYSTEMS}
        for iid in ids0:
            im = ims[iid]
            ft = ft2_raw(iid)
            b0 = b0_raw(iid)
            fr = [dict(p) for p in b0]
            for p in fr:
                p.pop('source')
            rc['B0'] += record(iid, im['width'], im['height'], fr, merge_trace(fr)[2])['predictions'] == recs['B0'][iid]['predictions']
            sel, kept, cap, top = routed(ft, b0)
            rc['C2'] += strip([sel[i] for i in top]) == recs['C2'][iid]['predictions']
            for c in CELLS:
                cr = unpack(np.load(AB/'raw'/c/f'{iid}.npz'))
                rc[c] += record(iid, im['width'], im['height'], cr, merge_trace(cr)[2])['predictions'] == recs[c][iid]['predictions']
                sel, kept, cap, top = routed(ft, tag(cr, 'B0'))
                rc[f'C2-{c}'] += strip([sel[i] for i in top]) == recs[f'C2-{c}'][iid]['predictions']
        out['checks']['recompose_from_raw'] = dict(per_model={k: f'{v}/40' for k, v in rc.items()}, ok=all(v == 40 for v in rc.values()))
        # 3. fold thresholds
        fo = {}
        for n in ['B0', 'C2']+CELLS+SYSTEMS:
            try:
                held, fold_of = merged_held(n)
                fo[n] = dict(ok=len(held) == 40)
            except Exception as e:
                fo[n] = dict(ok=False, error=repr(e)[:300])
        out['checks']['fold_thresholds'] = dict(per_model=fo, ok=all(v['ok'] for v in fo.values()))
        # 4. metrics vs metrics_by_seed.csv (merged_held40, S0/S3)
        hist = {}
        with open(ABR/'metrics_by_seed.csv', encoding='utf-8') as f:
            for r in csv.DictReader(f):
                if r['threshold_scope'] == 'merged_held40':
                    hist[(r['model'], r['subset'])] = r
        cocos = dict(S0=coco, S3=subset_coco(coco, ids3))
        mrep = {}
        apsave = {}
        for n in ['B0', 'C2']+CELLS+SYSTEMS:
            held, _ = merged_held(n)
            C = cache_of(n, coco)
            for s, ids in (('S0', ids0), ('S3', ids3)):
                m = flat(C.metrics(held, ids))
                ap = coco_metrics(cocos[s], validate_predictions(cocos[s], [r for r in recs[n].values() if r['image_id'] in set(ids)], 500), 500)
                apsave[f'{n}|{s}'] = dict(AP50_95=ap['AP50_95'], nodule=ap['per_class']['nodule']['AP50_95'], hyp=ap['per_class']['hypertrophic_scar']['AP50_95'])
                h = hist[(n, s)]
                diffs = []
                for k in ['TP', 'FP']+[f'TP_{l}' for l in LABELS]+[f'FP_{l}' for l in LABELS]:
                    if int(float(h[k])) != m[k]:
                        diffs.append((k, h[k], m[k]))
                for k, v in [('AP50_95', ap['AP50_95']), ('AP50_95_nodule', apsave[f'{n}|{s}']['nodule']), ('AP50_95_hypertrophic_scar', apsave[f'{n}|{s}']['hyp'])]:
                    if abs(float(h[k])-v) > 1e-9:
                        diffs.append((k, h[k], v))
                mrep[f'{n}|{s}'] = dict(ok=not diffs, diffs=diffs, TP=m['TP'], FP=m['FP'], TP_hyp=m['TP_hypertrophic_scar'], FP_hyp=m['FP_hypertrophic_scar'])
        hh = {f'{k}_{s}': dict(expected=list(v), got=[mrep[f'{k}|{s}']['TP'], mrep[f'{k}|{s}']['FP']]) for (k, s), v in HIST.items()}
        for v in hh.values():
            v['ok'] = v['expected'] == v['got']
        out['checks']['historical_B0_C2_TP_FP'] = dict(values=hh, ok=all(v['ok'] for v in hh.values()))
        out['checks']['metrics_by_seed_csv'] = dict(per_model=mrep, ok=all(v['ok'] for v in mrep.values()))
        out['AP_reproduced'] = apsave
        out['ok'] = all(v['ok'] for v in out['checks'].values())
        out['status'] = 'PASS' if out['ok'] else 'FAIL'
        write_json(RF/'reference_reproduction.json', out)
        print('REPRODUCTION', out['status'], {k: v['ok'] for k, v in out['checks'].items()}, flush=True)


if __name__ == '__main__':
    main()
