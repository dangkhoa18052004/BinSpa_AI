"""D08: evaluate the LOCKED section-7 screens (AUDIT_PROTOCOL.decision_rules) from D03-D07 tables. No new measurement."""
from .common import *
import csv

TG = ['papule', 'tiny_RF', 'atrophic', 'hypertrophic']
BANDKEY = dict(papule='papule', tiny_RF='tiny_RF(pred box<8)', atrophic='atrophic_scar', hypertrophic='hypertrophic_scar')
NO_SAME = ['WRONG_CLASS_CANDIDATE', 'LOCALIZATION_NEAR_MISS', 'NO_MATCHING_CACHED_PROPOSAL']


def main():
    assert read_json(RF/'AUDIT_PROTOCOL.sha256.json')['sha256'] == sha(CF/'AUDIT_PROTOCOL.json')
    assert not (RF/'DECISION.json').exists()
    with session('D08_decision'):
        F = read_json(RF/'FN_SUMMARY.json'); P = read_json(RF/'FP_SUMMARY.json'); C = read_json(RF/'COUNTERFACTUALS.json')['results']
        T = read_json(RF/'TRAIN_SIDE_EVIDENCE.json'); bands = list(csv.DictReader((RF/'SCORE_BANDS.csv').open(encoding='utf8')))
        seeds = [str(s) for s in SEEDS]; rules = {}
        # A ranking
        A = {}
        for g in TG:
            per = {}
            for s in seeds:
                v = F['per_seed'][s][g]; bt = v['primary']['BELOW_THRESHOLD']
                b5 = next(r for r in bands if r['seed'] == s and r['group'] == BANDKEY[g] and r['multiplier'] == '0.5')
                per[s] = dict(BT=bt['n'], FN=v['FN'], share=bt['share'], images=bt['images'], screen=bt['share'] >= .5 and bt['images'] >= 3,
                              marginal_precision_half_to_t=float(b5['marginal_precision_vs_t']), operating_precision=float(next(r for r in bands if r['seed'] == s and r['group'] == BANDKEY[g] and r['multiplier'] == '1.0')['precision']))
                per[s]['band_adds_FP'] = per[s]['marginal_precision_half_to_t'] < per[s]['operating_precision']
            n = sum(x['screen'] and x['band_adds_FP'] for x in per.values())
            A[g] = dict(per_seed=per, seeds_passing=n, screen_pass=n >= 2)
        rules['A_ranking'] = dict(groups=A, train_side_signal=False,
                                  train_side_note='D07: no class-specific exposure/scale/label-conflict signal that names a loss or sampling change for papule/atrophic; papule exposure share 17.3%, 0 train cross-class IoU>=.5 pairs',
                                  qualifies=any(v['screen_pass'] for v in A.values()) and False)
        # B tiny scale
        per = {}
        for s in seeds:
            v = F['per_seed'][s]['tiny_RF']; ns = sum(v['primary'][k]['n'] for k in NO_SAME)
            per[s] = dict(no_same=ns, FN=v['FN'], share=ns/v['FN'], images=v['no_same_class_hit']['images'], screen=ns/v['FN'] >= .3 and v['no_same_class_hit']['images'] >= 3,
                          descriptive_NB2_only_no_hit_share=(ns+v['primary']['ROUTING_REMOVED']['n'])/v['FN'])
        gap = {r['label']: dict(train_tile_median=r['median_input_side_tile'], val_best_median=r['val_median_best_input_side']) for r in T['per_class'] if r['class_id'] in RF_CLASSES}
        scale_gap = any(abs(x['val_best_median']/x['train_tile_median']-1) > .25 for x in gap.values())
        rules['B_tiny_scale'] = dict(per_seed=per, seeds_passing=sum(x['screen'] for x in per.values()), train_inference_scale_gap=scale_gap, scale_table=gap,
                                     qualifies=sum(x['screen'] for x in per.values()) >= 2 and scale_gap,
                                     note='descriptive_NB2_only_no_hit_share counts ROUTING_REMOVED (B0-only hit) as no hit; NOT the locked definition, not used')
        # C wrong class
        Cw = {}
        for g in TG:
            per = {}
            for s in seeds:
                v = F['per_seed'][s][g]; wc = v['primary']['WRONG_CLASS_CANDIDATE']; pairs = v['wrong_class_pairs']
                top = max(pairs.values()) if pairs else 0
                per[s] = dict(n=wc['n'], share=wc['share'], images=wc['images'], top_pair_share=top/wc['n'] if wc['n'] else None,
                              screen=wc['share'] >= .2 and wc['images'] >= 3 and wc['n'] and top/wc['n'] >= .5)
            Cw[g] = dict(per_seed=per, seeds_passing=sum(bool(x['screen']) for x in per.values()))
        rules['C_wrong_class'] = dict(groups=Cw, qualifies=any(v['seeds_passing'] >= 2 for v in Cw.values()))
        # D postprocess
        D = {}
        for name in ['NMS_keep_without_S1', 'routed_raw_without_NMS']:
            per = {s: dict(delta_TP=C[s][name]['delta_TP'], delta_FP=C[s][name]['delta_FP'], precision=C[s][name]['precision'], base_precision=C[s][name]['base_precision'],
                           screen=C[s][name]['delta_TP'] >= 45 and C[s][name]['precision'] >= C[s][name]['base_precision']) for s in seeds}
            D[name] = dict(per_seed=per, seeds_passing=sum(x['screen'] for x in per.values()))
        rules['D_postprocess'] = dict(variants=D, qualifies=any(v['seeds_passing'] >= 2 for v in D.values()))
        # E label review
        per = {}
        for s in seeds:
            k = P['per_seed'][s]['all']['kinds']; top = max(k, key=k.get)
            per[s] = dict(kinds=k, largest=top, UNMATCHED_share=k['UNMATCHED_UNVERIFIED']/P['per_seed'][s]['all']['FP'], nonTarget=P['per_seed'][s]['all']['nonTarget_overlap'],
                          images=P['per_seed'][s]['all']['images'], screen=top == 'UNMATCHED_UNVERIFIED' and P['per_seed'][s]['all']['images'] >= 3)
        rules['E_label_review'] = dict(per_seed=per, seeds_passing=sum(x['screen'] for x in per.values()), qualifies=sum(x['screen'] for x in per.values()) >= 2)
        train_branches = [k for k in ['A_ranking', 'B_tiny_scale', 'C_wrong_class', 'D_postprocess'] if rules[k]['qualifies']]
        out = dict(at=now(), protocol_sha256=sha(CF/'AUDIT_PROTOCOL.json'), rules=rules, qualifying_train_or_ab_branches=train_branches,
                   selected_branch='E_label_review (design only, no training)' if not train_branches and rules['E_label_review']['qualifies'] else (train_branches[0] if train_branches else None),
                   status='NO_TRAIN_JUSTIFICATION_YET' if not train_branches else 'AB_CANDIDATE', stage_B_activated=bool(train_branches))
        write_once(RF/'DECISION.json', out)
        print(json.dumps(dict(status=out['status'], selected=out['selected_branch'],
                              A={g: (v['seeds_passing'], [round(x['share'], 3) for x in v['per_seed'].values()]) for g, v in A.items()},
                              B=[round(x['share'], 3) for x in rules['B_tiny_scale']['per_seed'].values()], B_gap=scale_gap,
                              C={g: [round(x['share'], 3) for x in v['per_seed'].values()] for g, v in Cw.items()},
                              D={k: [x['delta_TP'] for x in v['per_seed'].values()] for k, v in D.items()},
                              E=[(x['largest'], round(x['UNMATCHED_share'], 3)) for x in per.values()]), indent=1))


if __name__ == '__main__':
    main()
