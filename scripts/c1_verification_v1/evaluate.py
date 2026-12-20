"""C1-07: score the three fixed policies on the locked cohort; AP from raw top500; the original gate on same-cohort B0 metrics.
No refit, no threshold change, no new folds."""
from .common import *
from .route import strip
from scripts.skin_multicondition_v4.cache import Cache
from scripts.skin_multicondition_v4.gates import gate
from scripts.skin_multicondition_v1.evaluation.evaluator import coco_metrics, validate_predictions

KEYS = ['TP', 'FP', 'FN', 'GT', 'images', 'recall', 'small_recall', 'precision', 'FP_per_image', 'macro_recall', 'macro_acne_recall', 'macro_F1']


def gate_status(g):
    nulls = [k for k, v in g['checks'].items() if v is None]
    fails = [k for k, v in g['checks'].items() if v is False]
    status = 'FAIL' if fails else 'INSUFFICIENT_SUPPORT' if nulls else 'PASS'
    return dict(status=status, passes=g['passes'], checks={k: ('NOT_ESTIMABLE' if v is None else v) for k, v in g['checks'].items()}, failed=fails, not_estimable=nulls)


def load():
    coco = read_json(DATA/'coco/test.json')
    cohort = read_json(RR/'cohort_lock.json')
    assert sha(DATA/'coco/test.json') == cohort['annotation_file']['sha256']
    assert sorted(i['id'] for i in coco['images']) == cohort['image_ids']
    led = read_json(RR/'inference_ledger.json')
    recs = dict(B0=read_jsonl(RR/'predictions/B0_predictions.jsonl'), C1=strip(read_jsonl(RR/'predictions/C1_predictions.jsonl')))
    assert sha(RR/'predictions/B0_predictions.jsonl') == led['predictions']['B0'] and sha(RR/'predictions/C1_predictions.jsonl') == led['predictions']['C1']
    assert all(sorted(r['image_id'] for r in v) == cohort['image_ids'] for v in recs.values())
    th = {k: v['vector'] for k, v in read_json(RR/'threshold_lock.json')['policies'].items()}
    assert th == PLAN_THRESHOLDS
    return coco, cohort, recs, th


def main():
    protected_check()
    lock = assert_locked()
    assert sha(GATES) == GATES_SHA
    task('C1-07', 'IN_PROGRESS', 'scoring')
    with session('cpu', 'C1-07_evaluate'):
        coco, cohort, recs, th = load()
        caches = {k: Cache(coco, v) for k, v in recs.items()}
        aps = {k: coco_metrics(coco, validate_predictions(coco, v, 500), 500) for k, v in recs.items()}
        m = {pol: caches[POLICY_MODEL[pol]].metrics(th[pol]) for pol in POLICIES}
        ap = {pol: aps[POLICY_MODEL[pol]] for pol in POLICIES}
        rows, per_class, per_size = [], [], []
        for pol in POLICIES:
            rows.append(dict(policy=pol, model=POLICY_MODEL[pol], thresholds=' '.join(f'{x:.6g}' for x in th[pol]), groups=cohort['groups']['n'], **{k: m[pol][k] for k in KEYS},
                             AP50=ap[pol]['AP50'], AP50_95_500=ap[pol]['AP50_95']))
            per_class += [dict(policy=pol, source=('C1:'+ROUTE[k] if pol == 'C1_valfit' else 'B0'), images_with_class=cohort['counts']['images_per_class'][LABELS[k]],
                               groups_with_class=cohort['counts']['groups_per_class'][LABELS[k]], threshold=th[pol][k], **m[pol]['per_class'][k],
                               AP50=ap[pol]['per_class'][LABELS[k]]['AP50'], AP50_95=ap[pol]['per_class'][LABELS[k]]['AP50_95']) for k in range(8)]
            per_size += [dict(policy=pol, size=s, **v) for s, v in m[pol]['per_size'].items()]
        write_csv(RR/'comparison.csv', rows, list(rows[0]))
        write_csv(RR/'per_class.csv', per_class, list(per_class[0]))
        write_csv(RR/'per_size.csv', per_size, list(per_size[0]))
        g_dep = gate(m['C1_valfit'], m['B0_deployed'], ap['C1_valfit']['AP50_95'], ap['B0_deployed']['AP50_95'])
        g_fit = gate(m['C1_valfit'], m['B0_valfit'], ap['C1_valfit']['AP50_95'], ap['B0_valfit']['AP50_95'], True)
        s_dep, s_fit = gate_status(g_dep), gate_status(g_fit)
        agg = 'PASS' if s_dep['status'] == s_fit['status'] == 'PASS' else 'FAIL' if 'FAIL' in (s_dep['status'], s_fit['status']) else 'INSUFFICIENT_SUPPORT'
        b, c = m['B0_deployed'], m['C1_valfit']
        targets = dict(recall_gain=dict(required=b['recall']+.02, observed=c['recall']), small_recall=dict(required=b['small_recall']+.02, observed=c['small_recall']),
                       precision=dict(required=b['precision']+.01, observed=c['precision']), FP_per_image=dict(required_max=b['FP_per_image']*.95, observed=c['FP_per_image']),
                       **{f'recall_{LABELS[k]}': dict(required=b['per_class'][k]['recall']-(0 if k in [4, 7] else .01 if k == 6 else .02), observed=c['per_class'][k]['recall']) for k in range(8)},
                       **{f'precision_{LABELS[k]}': dict(required=b['per_class'][k]['precision']-.02, observed=c['per_class'][k]['precision']) for k in PROTECTED},
                       macro_acne=dict(required=b['macro_acne_recall'], observed=c['macro_acne_recall']), macro_F1=dict(required=b['macro_F1'], observed=c['macro_F1']),
                       AP500_raw=dict(required=ap['B0_deployed']['AP50_95'], observed=ap['C1_valfit']['AP50_95']))
        bf = m['B0_valfit']
        targets_fit = dict(recall_gain=dict(required=bf['recall']+.01, observed=c['recall']), small_recall=dict(required=bf['small_recall'], observed=c['small_recall']),
                           precision=dict(required=bf['precision'], observed=c['precision']), FP_per_image=dict(required_max=bf['FP_per_image'], observed=c['FP_per_image']),
                           **{f'recall_{LABELS[k]}': dict(required=bf['per_class'][k]['recall']-(0 if k in [4, 7] else .01), observed=c['per_class'][k]['recall']) for k in PROTECTED},
                           **{f'precision_{LABELS[k]}': dict(required=bf['per_class'][k]['precision']-.02, observed=c['per_class'][k]['precision']) for k in PROTECTED})
        write_json(RR/'gates.json', dict(at=now(), gate_function='skin_multicondition_v4.gates.gate (unchanged)', gate_sha256=sha(GATES), cohort=read_json(RR/'branch_decision.json')['evidence_type'],
                                         comparators='same-cohort B0 metrics (no val absolute targets)',
                                         C1_vs_B0_deployed=dict(new_weights=False, **s_dep, targets=targets), C1_vs_B0_valfit=dict(new_weights=True, **s_fit, targets=targets_fit),
                                         aggregate=agg, note='Aggregate PASS requires both comparisons PASS; None checks -> NOT_ESTIMABLE -> INSUFFICIENT_SUPPORT.'))
        write_json(RR/'metrics.json', dict(at=now(), cohort_sha256=cohort['cohort_sha256'], images=len(cohort['image_ids']), groups=cohort['groups']['n'], GT=cohort['counts']['GT'],
                                           policies={pol: dict(thresholds=th[pol], **m[pol], AP50=ap[pol]['AP50'], AP50_95_500=ap[pol]['AP50_95'], AP_per_class=ap[pol]['per_class']) for pol in POLICIES},
                                           AP_shared_by_B0_policies=aps['B0']['AP50_95'] == ap['B0_deployed']['AP50_95'] == ap['B0_valfit']['AP50_95'],
                                           annotation_completeness='source-stated, not independently verified; FP counted against source labels only',
                                           refit=False, threshold_search=False))
    task('C1-07', 'DONE', f"comparison.csv, per_class.csv, per_size.csv, gates.json (dep={s_dep['status']}, valfit={s_fit['status']}, aggregate={agg}), metrics.json")
    for r in rows:
        print(r['policy'], r['TP'], r['FP'], round(r['recall'], 4), round(r['small_recall'], 4), round(r['precision'], 4), round(r['FP_per_image'], 2), round(r['macro_F1'], 4), round(r['AP50_95_500'], 4), flush=True)
    print('GATES', s_dep['status'], s_dep['failed'], s_fit['status'], s_fit['failed'], agg, flush=True)


if __name__ == '__main__':
    main()
