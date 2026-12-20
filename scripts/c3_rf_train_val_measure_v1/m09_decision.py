"""M09: mechanical evaluation of plan R1 section 9 (a)-(c). Written BEFORE M05-M08 outputs existed.
Heuristics (N_B, opportunity vs 45/30) are reported only and never enter the decision."""
from .common import *


def main():
    lockp = CF/'MEASUREMENT_PROTOCOL.json'; assert read_json(RF/'MEASUREMENT_PROTOCOL.sha256.json')['sha256'] == sha(lockp)
    assert not (RF/'DECISION.json').exists()
    with session('M09_decision', 'CPU'):
        U = read_json(RF/'UNCERTAINTY.json'); C = read_json(RF/'COVERAGE_SUMMARY.json'); D = U['density_effect']
        sets = ['train', 'val']
        a = {s: D['uncovered_geom']['pass_density_all_RF'][s]['state'] == 'ASSOCIATED_HIGHER' for s in sets}
        b = {}
        for s in sets:
            pt = C['passes'][s]
            shared = D['all_covering_shared_ref']['pass_density_all_RF'][s]['state'] == 'ASSOCIATED_HIGHER'
            deficit = pt['pass_tertile_high']['o2o_deficit_per_covered'] > max(pt['pass_tertile_low']['o2o_deficit_per_covered'], 0)
            capacity = pt['GT_over_capacity'] > 0
            hung = D['hung_ref_IoU_lt_0_1']['pass_density_all_RF'][s]['state']
            b[s] = dict(shared_queries_density=shared, o2o_deficit_high_gt_low=deficit, over_capacity=capacity, hungarian_state_supportive_only=hung,
                        signal=bool(shared or deficit or capacity))
        lbs = D['uncovered_geom']['pass_density_all_RF']['train_lb']; rect = D['uncovered_geom']['pass_density_all_RF']['train']
        c = dict(train_in_pool_density=D['uncovered_geom']['pass_density_in_pool']['train']['state'] == 'ASSOCIATED_HIGHER',
                 letterbox_not_reversing=(lbs['state'] != 'ASSOCIATED_LOWER' and (lbs['high_minus_low_size_std'] or 0)*(rect['high_minus_low_size_std'] or 0) > 0),
                 train_dense_uncovered=U['rates']['uncovered_geom']['RF_density_high']['train'])
        A = all(a.values()); B = all(v['signal'] for v in b.values()); Cc = c['train_in_pool_density'] and c['letterbox_not_reversing']
        status = 'MEASURED_AB_CANDIDATE' if A and B and Cc else 'MEASURED_NO_AB'
        out = dict(at=now(), protocol_sha256=sha(lockp), conditions=dict(a_density_both=a, b_competition_capacity=b, c_train_and_controls=c),
                   a=A, b=B, c=Cc, status=status, heuristics_reported_only=C['heuristics'],
                   note='Hungarian is descriptive of the final checkpoint only; heuristics never decide; NOT_DISTINGUISHED is not equivalence')
        write_once(RF/'DECISION.json', out)
        print(json.dumps(out, indent=1, default=str)[:3000])


if __name__ == '__main__':
    main()
