"""NB1-06: reproduce B0 historical/refit/held provenance before the main run; 8-val reload sanity vs the B0 cache only."""
from .common import *
from scripts.skin_multicondition_v4.cache import Cache
from scripts.skin_multicondition_v1.evaluation.evaluator import coco_metrics, validate_predictions
from scripts.optimization_stability_diagnostic.state import compare_records


def main():
    from .common import quiet_ultralytics
    quiet_ultralytics()
    task('NB1-06', 'IN_PROGRESS', 'B0 reproduction')
    coco = read_json(DATA/'coco/val.json')
    cache_path = PILOT_R/'validation/B0/predictions.jsonl'
    recs = read_jsonl(cache_path)
    with session('cpu', 'NB1-06_B0_cache'):
        m = read_json(PILOT_R/'validation/B0/metrics.json')
        fixed = Cache(coco, recs).metrics(THRESHOLDS)
        ap = coco_metrics(coco, validate_predictions(coco, recs, 500), 500)
        hist = read_json(ROOT/'reports/skin_multicondition_v4/baseline.json')['metrics']
        counts_exact = all(fixed[k] == hist[k] == m['fixed_metrics'][k] for k in ['TP', 'FP', 'FN', 'GT'])
        dev = max(abs(ap['AP50_95']-m['AP500']), abs(ap['AP50']-m['AP50']), *[abs(fixed[k]-hist[k]) for k in ['recall', 'precision', 'small_recall', 'FP_per_image', 'macro_F1']])
        pp = read_json(PP/'threshold_search/summary.json')
        refit = read_json(PP/'threshold_search/B0_P0_full/result.json')
        held_ok = pp['P0_equivalence_with_pilot']['B0_P0']['all_equal']
        comp = [r for r in __import__('csv').DictReader(open(PP/'comparison.csv', encoding='utf8')) if r['cell'] == 'B0_P0']
    from scripts.post_pilot_inference_audit_v1.engine import PassPredictor, flatten, merge_trace, record, load_image
    rows = []
    with session('gpu', 'NB1-06_B0_reload8'):
        pred = PassPredictor(B0)
        for im, ref in zip(coco['images'][:8], recs[:8]):
            img = load_image(im)
            ps, ev, _ = pred.predict_image(img, im['id'], include_detail=False)
            pr = flatten(ps)
            r = record(im['id'], img.shape[1], img.shape[0], pr, merge_trace(pr)[2])
            rows.append(dict(image_id=im['id'], exact=r['predictions'] == ref['predictions'], parity=compare_records([r], [ref], 1e-6)))
    ok = counts_exact and dev <= 1e-6 and held_ok and all(r['exact'] for r in rows)
    write_json(RN/'B0_reproduction.json', dict(at=now(), status='PASS' if ok else 'FAIL', cache=str(cache_path), cache_sha256=sha(cache_path), weights_sha256=sha(B0),
                                               historical=dict(TP=hist['TP'], FP=hist['FP'], FN=hist['FN']), recomputed=dict(TP=fixed['TP'], FP=fixed['FP'], FN=fixed['FN'], AP50_95=ap['AP50_95']),
                                               counts_exact=counts_exact, metric_max_abs_dev=dev, refit_source=str(PP/'threshold_search'), refit_full_thresholds=refit['thresholds'],
                                               refit_and_held_equal_pilot=held_ok, comparison_rows_B0_P0=comp, reload8=rows, note='8-val reload compared only to the B0 cache; not used to tune NB1'))
    write_json(RN/'evaluation_lock.json', dict(at=now(), B0_predictions=dict(path=str(cache_path), sha256=sha(cache_path)), B0_threshold_search=str(PP/'threshold_search'),
                                               B0_threshold_hashes={p.parent.name: sha(p) for p in sorted((PP/'threshold_search').glob('B0_P0_*/result.json'))},
                                               folds=dict(path=str(FOLDS), sha256=sha(FOLDS)), evaluator=read_json(RN/'input_manifest.json')['evaluator_code'],
                                               profile='P0', wrapper='scripts.post_pilot_inference_audit_v1.engine.PassPredictor', primary_checkpoint='final_EMA.pt (epoch 60)', locked_before_training=True))
    task('NB1-06', 'DONE' if ok else 'BLOCKED', 'B0 counts exact, metric dev<=1e-6, refit/held = pilot, 8-val reload exact; evaluation_lock.json')
    assert ok
    print('B0 REPRO PASS', flush=True)


if __name__ == '__main__':
    main()
