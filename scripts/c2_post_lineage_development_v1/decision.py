"""Apply the locked E1 decision rules R1-R4 to sensitivity_metrics.csv / sensitivity_by_class.csv.
python -m scripts.c2_post_lineage_development_v1.decision"""
import csv
from .common import *

C2S = ['C2_2026', 'C2_43', 'C2_44']


def load(name):
    return list(csv.DictReader(open(RF/name, encoding='utf-8')))


def main():
    assert_locked()
    with cpu_session('E1_decision'):
        met = load('sensitivity_metrics.csv')
        cls = load('sensitivity_by_class.csv')
        out = {}
        for sc in ['merged_held40', 'full40_refit_fixed']:
            M = {(r['subset'], r['model']): r for r in met if r['scope'] == sc}
            fails = [dict(model=m, subset=s) for m in C2S for s in SUBSETS if M[(s, m)]['locked5_all'] != 'True']
            r1 = 'GAIN_HOLDS_ALL_SUBSETS' if all(M[(s, 'C2_2026')]['locked5_all'] == 'True' for s in SUBSETS) and \
                all(M[('S3', m)]['locked5_all'] == 'True' for m in ['C2_43', 'C2_44']) else 'GAIN_SUBSET_SENSITIVE'
            ratios = {m: {k: float(M[('S3', m)][f'd_{k}'])/float(M[('S0', m)][f'd_{k}']) for k in ['recall', 'tiny_recall', 'precision', 'FP_per_image']} for m in C2S}
            r2 = 'ATTENUATED' if any(v < .5 for v in ratios['C2_2026'].values()) else 'MAGNITUDE_STABLE'
            C = {(r['subset'], r['model'], r['label']): r for r in cls if r['scope'] == sc}
            r3 = {}
            for m in ['B0']+C2S:
                for k in LABELS:
                    s0, s3 = C[('S0', m, k)], C[('S3', m, k)]
                    share = 1-int(s3['GT'])/int(s0['GT'])
                    dr = float(s3['recall'])-float(s0['recall'])
                    flag = dict(GT_S0=int(s0['GT']), GT_S3=int(s3['GT']), removed_GT_share=share, recall_S0=float(s0['recall']),
                                recall_S3=float(s3['recall']), d_recall=dr, REMOVAL_SENSITIVE=abs(dr) >= .05 or share >= .10,
                                LOW_COUNT_S0=s0['LOW_COUNT'] == 'True', LOW_COUNT_S3=s3['LOW_COUNT'] == 'True')
                    if m != 'B0':
                        a, b = float(s0['d_recall_vs_B0']), float(s3['d_recall_vs_B0'])
                        flag.update(d_vs_B0_S0=a, d_vs_B0_S3=b, SIGN_CHANGE=(a > 0 and b < 0) or (a < 0 and b > 0),
                                    DELTA_TO_ZERO=(a != 0 and b == 0))
                    r3[f'{m}|{k}'] = flag
            out[sc] = dict(R1=r1, R1_failures=fails, R2=r2, R2_ratios_S3_over_S0=ratios,
                           R3_removal_sensitive=sorted({k.split('|')[1] for k, v in r3.items() if v['REMOVAL_SENSITIVE']}),
                           R3_sign_change=[k for k, v in r3.items() if v.get('SIGN_CHANGE')],
                           R3_delta_to_zero=[k for k, v in r3.items() if v.get('DELTA_TO_ZERO')],
                           R4_low_count=sorted({k.split('|')[1] for k, v in r3.items() if v['LOW_COUNT_S3'] or v['LOW_COUNT_S0']}),
                           R3_detail=r3)
        write_json(RF/'e1_decision.json', dict(at=now(), rules='protocol.json E1_sensitivity.decision_rules', scopes=out,
                   interpretation_limits=read_json(PROTOCOL)['E1_sensitivity']['decision_rules']['interpretation_limits']))
        for sc, d in out.items():
            print(sc, d['R1'], d['R2'], 'sensitive:', d['R3_removal_sensitive'], 'sign:', d['R3_sign_change'], 'to0:', d['R3_delta_to_zero'], 'low:', d['R4_low_count'])


if __name__ == '__main__':
    main()
