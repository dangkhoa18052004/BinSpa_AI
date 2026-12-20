"""D02: CPU reproduction of S1 records, selector traces, held metrics, AP and per-GT TP for three seeds."""
from .core import *
import csv


def cmp_metrics(a, b, tol=1e-9):
    err = []
    for k in ['TP', 'FP', 'FN', 'GT', 'images']:
        if a[k] != b[k]: err.append(k)
    for k in ['recall', 'small_recall', 'precision', 'FP_per_image', 'macro_F1', 'macro_recall', 'macro_acne_recall']:
        if (a[k] is None) != (b[k] is None) or (a[k] is not None and abs(a[k]-b[k]) > tol): err.append(k)
    for i, (x, y) in enumerate(zip(a['per_class'], b['per_class'])):
        for k in ['TP', 'FP', 'FN', 'GT']:
            if x[k] != y[k]: err.append(f'class{i}:{k}')
        for k in ['recall', 'precision', 'F1']:
            if (x[k] is None) != (y[k] is None) or (x[k] is not None and abs(x[k]-y[k]) > tol): err.append(f'class{i}:{k}')
    for s in SIZES:
        if a['per_size'][s]['TP'] != b['per_size'][s]['TP'] or a['per_size'][s]['GT'] != b['per_size'][s]['GT']: err.append(f'size:{s}')
    return err


def main():
    assert (CF/'AUDIT_PROTOCOL.json').exists() and not (RF/'REFERENCE_REPRODUCTION.json').exists()
    with session('D02_reproduce') as check:
        coco, ims = load_coco(); ids = [im['id'] for im in ims]
        scopes = dict(VAL40=ids, VAL38=[i for i in ids if i not in VAL38_DROP])
        M = read_json(CONT/'metrics.json')
        gtcsv = list(csv.DictReader((CONT/'GT_seed_stability.csv').open(encoding='utf8')))
        out = dict(at=now(), protocol_sha256=sha(CF/'AUDIT_PROTOCOL.json'), seeds={})
        for s in SEEDS:
            check()
            traces, records = build_seed(s, coco, ims)
            ref = read_jsonl(CONT/f'seed{s}/predictions.jsonl')
            rec_exact = all(a['image_id'] == b['image_id'] and a['predictions'] == b['predictions'] for a, b in zip(records, ref)) and len(ref) == 40
            tr_exact = True
            for im in ims:
                with np.load(CONT/f'seed{s}/selector_trace/{im["id"]}.npz') as z:
                    t = traces[im['id']]
                    tr_exact &= z['NMS'].tolist() == t['NMS'] and z['S1'].tolist() == t['S1'] and \
                        z['raw_index'].tolist() == [p['raw_index'] for p in t['pp']] and z['source'].tolist() == [int(p['source'] == 'B0') for p in t['pp']]
            hm = held_thresholds(s); cache = Cache(coco, records)
            merr = {sc: cmp_metrics(cache.metrics(hm, ii), M['metrics'][str(s)][sc]) for sc, ii in scopes.items()}
            aperr = {}
            for sc, ii in scopes.items():
                co, rr = subset(coco, records, ii); ap = coco_metrics(co, validate_predictions(co, rr, 500), 500); refap = M['AP'][str(s)][sc]
                e = [k for k in ['AP50', 'AP50_95'] if abs(ap[k]-refap[k]) > 1e-9]
                e += [f'{lab}:{k}' for lab in LABELS for k in ['AP50', 'AP50_95'] if abs(ap['per_class'][lab][k]-refap['per_class'][lab][k]) > 1e-9]
                aperr[sc] = e
            matched = cache.matched_ids(hm)
            gt_err = [r['annotation_id'] for r in gtcsv if (int(r['annotation_id']) in matched) != (r[f'TP_seed{s}'] == 'True')]
            m = cache.metrics(hm)
            out['seeds'][str(s)] = dict(records_exact=rec_exact, selector_trace_exact=tr_exact, metric_errors=merr, AP_errors=aperr, GT_TP_mismatches=len(gt_err),
                                        TP=m['TP'], FP=m['FP'], FN=m['FN'], recall=m['recall'], small_recall=m['small_recall'], precision=m['precision'],
                                        FP_per_image=m['FP_per_image'], AP50_95=M['AP'][str(s)]['VAL40']['AP50_95'],
                                        status='PASS' if rec_exact and tr_exact and not any(merr.values()) and not any(aperr.values()) and not gt_err else 'MISMATCH')
            print(s, out['seeds'][str(s)]['status'], m['TP'], m['FP'], flush=True)
        out['status'] = 'PASS' if all(v['status'] == 'PASS' for v in out['seeds'].values()) else 'REFERENCE_MISMATCH'
        out['tolerance'] = 'counts/IDs exact; floats atol 1e-9 against unrounded artifacts'
        write_once(RF/'REFERENCE_REPRODUCTION.json', out)
        print(out['status'])


if __name__ == '__main__':
    main()
