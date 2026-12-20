"""Amendment 02 tests on separate synthetic data only; never read real answers.

Never reads the real ITEM_KEY.csv or any real answer file. Writes only under --workdir (outside reports/).
python scripts/c3_blind_label_review_v1/test_analyze.py --workdir <scratch dir>
"""
import argparse
import csv
import json
import random
import shutil
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_amendment02 as AN  # noqa: E402
import analyze as OLD  # historical counterfactual, synthetic inputs only

CL = AN.CLASSES8
COLS = ['item', 'reviewer_id', 'reviewed_at', 'K1_presence', 'K2_class', 'K3_second_class', 'comment']
IMAGES = [155, 86] + list(range(2001, 2039))  # includes the two VAL38-drop ids to exercise the sensitivity
GROUPS = {str(i): f'sg{k//5}' for k, i in enumerate(IMAGES)}


def synth_key(path, seed=7):
    """Structure mirrors the real build (A60, C58 paired same-image, A'47, PP30=21+9, B1 40, B2 40, F80 with 12 other-image, 36 repeats, 9 short gaps)."""
    rng = random.Random(seed); U = []
    def add(branch, img, **kw):
        U.append(dict(uid=f'{branch}:s{len(U)}', branch=branch, image_id=img, **kw))
    six = ['atrophic_scar', 'closed_comedo', 'melasma', 'papule', 'open_comedo', 'hypertrophic_scar']
    for i in range(60):
        add('A', IMAGES[i % 40], src_class=six[i % 6])
    A = [u for u in U if u['branch'] == 'A']
    for a in A[:58]:
        add('C_placebo', a['image_id'], src_class='', paired_A=a['uid'])
    for i in range(47):
        add('A_prime', IMAGES[(3*i) % 40], src_class=CL[i % 8])
    for i in range(30):
        add('PP', IMAGES[(7*i) % 40], src_class='papule', nearest_GT_label='pustule' if i < 21 else 'closed_comedo')
    for i in range(40):
        add('B1', IMAGES[(5*i+1) % 40], src_class='papule')
    for i in range(40):
        add('B2', IMAGES[(11*i+2) % 40], src_class=['closed_comedo', 'open_comedo', 'atrophic_scar', 'melasma'][i % 4])
    B = [u for u in U if u['branch'] in ('B1', 'B2')]
    other = set(rng.sample(range(80), 12))
    for j, b in enumerate(B):
        img = b['image_id'] if j not in other else IMAGES[(IMAGES.index(b['image_id'])+13) % 40]
        add('F', img, src_class=b['src_class'], matched_to=b['uid'], match='exact_' + ('other_image' if j in other else 'same_image'))
    rng.shuffle(U)
    seq = [(u, False) for u in U]
    early = [u for u in U[:200]][:27]; late = U[-60:-51]  # 27 long gaps, 9 short gaps
    for u in early:
        i = seq.index((u, False)); seq.insert(i+100+rng.randint(0, 30), (u, True))
    for u in late:
        seq.append((u, True))
    rows = []
    for p, (u, rep) in enumerate(seq, 1):
        rows.append(dict(code=f'SY-{p:03d}', position=p, uid=u['uid'], branch=u['branch'], repeat=rep, image_id=u['image_id'], key='', box_xyxy='[]', src='syn',
                         src_class=u.get('src_class', ''), recurrence='', size='', tiny='', nearest_GT_label=u.get('nearest_GT_label', ''), nonTarget_label='',
                         members='', matched_to=u.get('matched_to', ''), match=u.get('match', ''), paired_A=u.get('paired_A', ''), shift='', VAL38=u['image_id'] not in (155, 86)))
    with open(path, 'w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    return rows


def synth_answers(key_rows, path, rid, p_lesion, seed, sens=.9, spec=.9, unsure=.05, na=.02, random_reader=False, overrides=None):
    rng = random.Random(seed); latent = {}; lat_rng = random.Random(12345)  # latent truth shared by readers
    for r in key_rows:
        if r['uid'] not in latent:
            latent[r['uid']] = lat_rng.random() < p_lesion[r['branch']]
    first = {}; out = []
    for r in key_rows:
        if r['repeat'] and r['uid'] in first and rng.random() < .9:
            k1 = first[r['uid']]
        elif random_reader:
            k1 = rng.choice(['yes', 'no'])
        else:
            x = rng.random()
            if x < na:
                k1 = 'na'
            elif x < na+unsure:
                k1 = 'unsure'
            else:
                k1 = ('yes' if rng.random() < sens else 'no') if latent[r['uid']] else ('no' if rng.random() < spec else 'yes')
        if overrides and r['code'] in overrides:
            k1 = overrides[r['code']]
        first.setdefault(r['uid'], k1)
        k2 = k3 = ''
        if k1 in ('yes', 'unsure'):
            k2 = r['src_class'] if (r['src_class'] and rng.random() < .8) else rng.choice(CL)
            k3 = 'none'
            if r['branch'] == 'PP' and rng.random() < .4:
                k3 = r['nearest_GT_label'] if k2 != r['nearest_GT_label'] else 'papule'
        out.append(dict(item=r['code'], reviewer_id=rid, reviewed_at='2000-01-01T00:00:00Z', K1_presence=k1, K2_class=k2, K3_second_class=k3, comment=''))
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, COLS); w.writeheader(); w.writerows(out)
    return {o['item']: o['K1_presence'] for o in out}


BASE = dict(A=.6, C_placebo=.1, A_prime=.5, PP=.9, B1=.85, B2=.8, F=.9)
GOOD = dict(sens=.98, spec=.98, unsure=.02, na=.01)


def run(wd, name, key, files):
    return AN.main(['--synthetic', '--key', str(key), '--groups', str(wd/'groups.json'), '--out', str(wd/'out'/name)] + [str(f) for f in files])


def brute_rate(key_rows, k1s, branch, uids=None):
    """independent re-implementation: both readers yes / both assessable, first presentation only"""
    n = k = 0
    for r in key_rows:
        if r['repeat'] or r['branch'] != branch or (uids is not None and r['uid'] not in uids):
            continue
        v = [k1[r['code']] for k1 in k1s]
        if 'na' in v:
            continue
        n += 1; k += all(x == 'yes' for x in v)
    return k/n


def brute_kappa(x, y):
    n = len(x); po = sum(a == b for a, b in zip(x, y))/n
    p1, p2 = sum(x)/n, sum(y)/n
    return (po-(p1*p2+(1-p1)*(1-p2)))/(1-(p1*p2+(1-p1)*(1-p2)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--workdir', required=True); a = ap.parse_args()
    wd = Path(a.workdir).resolve()
    assert AN.ROOT/'reports' != wd and AN.ROOT/'reports' not in wd.parents, 'workdir must be outside reports/'
    assert not wd.exists(), 'Use a fresh scratch directory; never delete existing work'
    wd.mkdir(parents=True); (wd/'groups.json').write_text(json.dumps(GROUPS))
    key = wd/'SYN_KEY.csv'; kr = synth_key(key)
    for r in kr:
        r['repeat'] = r['repeat'] in (True, 'True')
    passed = []

    def ok(name):
        passed.append(name); print('PASS', name, flush=True)

    # structure of the synthetic key mirrors the real one
    items, reps = AN.load_key(key)
    from collections import Counter
    assert Counter(i['branch'] for i in items.values()) == Counter(A=60, C_placebo=58, A_prime=47, PP=30, B1=40, B2=40, F=80)
    assert sum(r['gap'] >= 100 for r in reps) == 27 and sum(r['gap'] < 100 for r in reps) == 9
    assert sum(not i['same_image'] for i in items.values() if i['branch'] == 'F') == 12
    ok('synthetic_key_structure')

    # T1 planted strong signal; arithmetic vs independent brute force
    f1, f2 = wd/'syn1.csv', wd/'syn2.csv'
    k1 = synth_answers(kr, f1, 'SYN01', BASE, 1, **GOOD); k2 = synth_answers(kr, f2, 'SYN02', BASE, 2, **GOOD)
    res = run(wd, 't1', key, [f1, f2]); E = res['primary_image_clusters']
    assert abs(E['E1_A_all']['primary']['rate']-brute_rate(kr, [k1, k2], 'A')) < 1e-12
    assert abs(E['E3_B_F']['B1']['primary']['F_B1']['rate']-brute_rate(kr, [k1, k2], 'F', {i['uid'] for i in items.values() if i['branch'] == 'F' and i['matched_to'].startswith('B1:')})) < 1e-12
    xs, ys = [], []
    for r in kr:
        if r['repeat'] or 'na' in (k1[r['code']], k2[r['code']]):
            continue
        xs.append(k1[r['code']] == 'yes'); ys.append(k2[r['code']] == 'yes')
    assert abs(E['kappa']['overall']['kappa']-brute_kappa(xs, ys)) < 1e-12
    d = res['decisions']
    assert d['D0'] != 'PASS' and d['D1'] == 'REFERENCE_INCOMPLETE_SUSPECTED_LOCATION_SPECIFIC', d
    assert set(d['D2'].values()) == {'NO_RECOGNISABILITY_ISSUE_DETECTED_AT_THIS_SAMPLE_SIZE'}, d
    assert E['E2_A_C_pairs']['pairs_complete'] == 58 and E['E2_A_C_pairs']['same_image_all'] and len(E['E2_A_C_pairs']['A_without_placebo']) == 2
    assert E['E1_A_all']['primary']['n'] <= 60 and E['E2_A_C_pairs']['pairs_used'] <= 58
    lo, hi, nrep = E['E1_A_all']['primary']['ci95']; assert lo <= E['E1_A_all']['primary']['rate'] <= hi and nrep == 2000
    assert (wd/'out/t1/ANALYSIS_REPORT.md').exists()
    ok('T1_planted_signal_and_bruteforce_arithmetic')

    # T2 A equals control -> not yet distinguishable (never 'not specific')
    p = dict(BASE, A=.45, C_placebo=.45)
    synth_answers(kr, f1, 'SYN01', p, 3, sens=.97, spec=.97, unsure=0, na=0); synth_answers(kr, f2, 'SYN02', p, 4, sens=.97, spec=.97, unsure=0, na=0)
    res = run(wd, 't2', key, [f1, f2]); d = res['decisions']
    assert d['D1'] == 'REFERENCE_INCOMPLETE_SUSPECTED_NOT_YET_DISTINGUISHABLE_FROM_CONTROL', d
    assert 'NOT_LOCATION_SPECIFIC' not in json.dumps(res, ensure_ascii=False)
    ok('T2_not_yet_distinguishable_wording')

    # T3 single reader -> descriptive only
    synth_answers(kr, f1, 'SYN01', BASE, 1)
    res = run(wd, 't3', key, [f1])
    assert res['decisions']['overall'] == 'SINGLE_READER_DESCRIPTIVE' and 'kappa' not in res['primary_image_clusters']
    assert 'YES' in res['primary_image_clusters']['status_shares']['A'] or 'NO' in res['primary_image_clusters']['status_shares']['A']
    ok('T3_single_reader_descriptive')

    # T4 >30% unsure in A for one reader -> A INCONCLUSIVE -> D1 INCONCLUSIVE
    A_codes = [r['code'] for r in kr if r['branch'] == 'A' and not r['repeat']]
    synth_answers(kr, f1, 'SYN01', BASE, 1, overrides={c: 'unsure' for c in A_codes[:20]}); synth_answers(kr, f2, 'SYN02', BASE, 2)
    res = run(wd, 't4', key, [f1, f2])
    assert res['primary_image_clusters']['flags']['A']['INCONCLUSIVE'] and res['decisions']['D1'] == 'INCONCLUSIVE'
    ok('T4_unsure_over_30pct_inconclusive')

    # T5 random readers -> kappa ~0 -> warning only, old override kept separately
    synth_answers(kr, f1, 'SYN01', BASE, 5, random_reader=True); synth_answers(kr, f2, 'SYN02', BASE, 6, random_reader=True)
    res = run(wd, 't5', key, [f1, f2]); d = res['decisions']
    assert d['D0'] == 'AGREEMENT_WARNING' and 'D1' in d and 'D2' in d
    assert 'D1_reported_but_overridden' in res['legacy_D0_comparison']['decisions']
    old_e = OLD.endpoints(items, OLD.load_answers([f1, f2]), ['SYN01', 'SYN02'], lambda i: i)
    assert res['legacy_D0_comparison']['decisions'] == OLD.decide(old_e, ['SYN01', 'SYN02'])
    ok('T5_disagreement_warning_and_exact_legacy_counterfactual')

    # T6 na on one A item of a complete pair: pair dropped from delta, A still has the other 59 in E1
    a_paired = next(i for i in items.values() if i['branch'] == 'A' and any(c['paired_A'] == i['uid'] for c in items.values() if c['branch'] == 'C_placebo'))
    synth_answers(kr, f1, 'SYN01', BASE, 3, unsure=0, na=0); synth_answers(kr, f2, 'SYN02', BASE, 4, unsure=0, na=0, overrides={a_paired['code']: 'na'})
    E = run(wd, 't6', key, [f1, f2])['primary_image_clusters']
    assert E['E2_A_C_pairs']['pairs_used'] == 57 and E['E2_A_C_pairs']['dropped_na'] == 1 and E['E1_A_all']['primary']['n'] == 59
    assert E['E2_A_C_pairs']['primary']['A58']['n'] == 57 == E['E2_A_C_pairs']['primary']['C58']['n']
    ok('T6_58_pairs_and_A_all_reported_separately')

    # T7 unsure is not a negative
    assert AN.item_status(['yes', 'unsure']) == 'UNCONFIRMED' and AN.item_status(['no', 'unsure']) == 'UNCONFIRMED'
    assert AN.item_status(['no', 'no']) == 'CONFIRMED_NO' and AN.item_status(['unsure', 'na']) == 'NOT_ASSESSABLE' and AN.item_status(['unsure']) == 'UNSURE'
    fake = dict(code='X'); ans = {'r1': {'X': ('no', '', '')}, 'r2': {'X': ('unsure', 'papule', 'none')}}
    assert AN.unit(fake, ans, ['r1', 'r2'], 'no_or_na') == (1, 0)  # D2 counts only both no/na
    assert AN.unit(fake, ans, ['r1', 'r2'], 'S1') == (0, 0) and AN.unit(fake, ans, ['r1', 'r2'], 'primary') == (1, 0)
    ok('T7_unsure_is_unconfirmed_not_negative')

    # T8 repeats never enter main estimates; gap split 27 / 9
    synth_answers(kr, f1, 'SYN01', BASE, 1); synth_answers(kr, f2, 'SYN02', BASE, 2)
    r_a = run(wd, 't8a', key, [f1, f2])
    rep_codes = {r['code'] for r in kr if r['repeat']}
    for f in (f1, f2):
        rows = list(csv.DictReader(open(f, encoding='utf-8-sig')))
        for r in rows:
            if r['item'] in rep_codes:
                r.update(K1_presence='no', K2_class='', K3_second_class='')
        with open(f, 'w', newline='', encoding='utf-8-sig') as fh:
            w = csv.DictWriter(fh, COLS); w.writeheader(); w.writerows(rows)
    r_b = run(wd, 't8b', key, [f1, f2])
    for k in ('E1_A_all', 'E2_A_C_pairs', 'E3_B_F', 'status_shares', 'kappa'):
        assert json.dumps(r_a['primary_image_clusters'][k], sort_keys=True, default=float) == json.dumps(r_b['primary_image_clusters'][k], sort_keys=True, default=float), k
    ir = r_a['intra_reader']['SYN01']
    assert ir['primary_gap_ge_100']['n'] <= 27 and ir['short_gap_lt_100']['n'] <= 9 and ir['all_repeats']['n'] == ir['primary_gap_ge_100']['n']+ir['short_gap_lt_100']['n']
    ok('T8_repeats_excluded_and_gap_split')

    # T9 cross-image B-F pairs: each item in its OWN image cluster; shared resampling
    F_other = [i for i in items.values() if i['branch'] == 'F' and not i['same_image']]
    ans = AN.load_answers([f1, f2]); rids = sorted(ans)
    for fo in F_other:
        b = items[fo['matched_to']]; assert fo['image'] != b['image']
        tab = AN.cluster_table([fo], ans, rids, 'S2', lambda i: i)
        assert set(tab) == {fo['image']}, 'F item must sit in its own image cluster'
    two = [dict(code='p', image=1), dict(code='q', image=2)]
    a2 = {'r1': {'p': ('yes', 'papule', 'none'), 'q': ('no', '', '')}, 'r2': {'p': ('yes', 'papule', 'none'), 'q': ('no', '', '')}}
    bt = AN.boot({'X': [two[0]], 'Y': [two[1]]}, a2, ['r1', 'r2'], 'primary', lambda i: i, diffs=[('X', 'Y')], reps=500)
    assert bt['_meta']['clusters_total'] == 2 and bt['X']['rate'] == 1 and bt['Y']['rate'] == 0 and bt['X-Y']['diff'] == 1
    assert bt['X-Y']['ci95'][2] < 500  # replicates missing one image are undefined for one arm and dropped, i.e. images resampled jointly, not pairs
    ok('T9_cross_image_pairs_own_clusters')

    # T10 group-cluster and VAL38 sensitivities present and consistent
    E = r_a['sensitivity_group_clusters']; V = r_a['sensitivity_VAL38']
    assert E['E1_A_all']['primary']['rate'] == r_a['primary_image_clusters']['E1_A_all']['primary']['rate']
    assert E['E1_A_all']['primary']['clusters'] <= 8
    n38 = sum(1 for i in items.values() if i['VAL38'])
    assert sum(v['n'] for v in V['status_shares'].values()) == n38 < len(items)
    ok('T10_group_and_VAL38_sensitivities')

    # T11 D2 concern when B is mostly not recognised
    p = dict(BASE, B1=.05)
    synth_answers(kr, f1, 'SYN01', p, 1, unsure=0, na=0); synth_answers(kr, f2, 'SYN02', p, 2, unsure=0, na=0)
    d = run(wd, 't11', key, [f1, f2])['decisions']
    assert d['D2']['B1'] == 'REFERENCE_RECOGNISABILITY_CONCERN', d
    ok('T11_D2_recognisability_concern')

    # T13 per-class clause no longer suppresses D1/D2
    synth_answers(kr, f1, 'SYN01', BASE, 1); synth_answers(kr, f2, 'SYN02', BASE, 2)
    res = run(wd, 't13', key, [f1, f2]); d = res['decisions']; ko = res['primary_image_clusters']['kappa']['overall']
    assert d['D0'] == 'AGREEMENT_WARNING' and 'D1' in d and 'D2' in d and ko['kappa'] >= .40, (d, ko)
    assert res['legacy_D0_comparison']['decisions']['D0_via_per_class_clause_only']
    assert 'Amendment 02' in (wd/'out/t13/ANALYSIS_REPORT.md').read_text(encoding='utf8') and len(ko['yes_prevalence']) == 2
    ok('T13_kappa_prevalence_flag')

    # High agreement with imbalanced marginal distributions: no raw-agreement gate.
    ag = AN.agreement_pairs([('yes', 'yes')]*90+[('yes', 'no')]*5+[('no', 'yes')]*5, ['SYN01', 'SYN02'])
    assert ag['agreement'] == .9 and abs(ag['kappa'] + 1/19) < 1e-12
    assert ag['positive_agreement']['value'] == 180/190 and ag['negative_agreement']['value'] == 0
    assert ag['raw_distribution']['SYN01']['yes']['count'] == 95
    ok('T14_high_agreement_imbalanced_prevalence')

    # All same category: undefined kappa must not be PASS or current label ambiguity.
    for value in ('yes', 'no', 'unsure', 'na'):
        for file, rid in [(f1, 'SYN01'), (f2, 'SYN02')]:
            synth_answers(kr, file, rid, BASE, 1, overrides={r['code']: value for r in kr})
        result = run(wd, 'constant_'+value, key, [f1, f2])
        ag = result['primary_image_clusters']['kappa']['overall']
        assert ag['status'] == 'NOT_ESTIMABLE' and ag['kappa'] is None and ag['reason']
        assert result['decisions']['D0'] == 'NOT_ESTIMABLE'
        assert 'D1' in result['decisions'] and 'D2' in result['decisions']
        assert 'INCONCLUSIVE_LABEL_AMBIGUITY' not in json.dumps(result['decisions'])
        if value == 'unsure':
            assert result['decisions']['D1'] == 'INCONCLUSIVE'
            assert all(s['D1'] == 'INCONCLUSIVE' for s in result['decision_sensitivity']['image_clusters'].values())
        if value == 'na':
            assert ag['reason'] == 'NO_ELIGIBLE_PAIRS' and ag['n'] == 0 and ag['raw_agreement'] == 1
            assert result['primary_image_clusters']['E1_A_all']['na_not_yes']['n'] == 60
        if value == 'yes':
            assert ag['negative_agreement']['status'] == 'NOT_ESTIMABLE'
            assert ag['negative_agreement']['reason'] == 'NO_RATINGS_IN_CATEGORY'
        old_e = OLD.endpoints(items, OLD.load_answers([f1, f2]), ['SYN01', 'SYN02'], lambda i: i)
        if value != 'na':
            assert result['legacy_D0_comparison']['decisions'] == OLD.decide(old_e, ['SYN01', 'SYN02'])
        else:
            assert result['legacy_D0_comparison']['old_executable_status'] == 'ERROR_NO_ELIGIBLE_PAIRS'
            assert result['decisions']['D1'] == 'NOT_ESTIMABLE'
            try:
                OLD.decide(old_e, ['SYN01', 'SYN02'])
            except TypeError:
                pass
            else:
                raise AssertionError('Historical no-pairs limitation was not reproduced')
    ok('T15_constant_yes_no_unsure_na_not_estimable')

    # A complete 4x4 table preserves unsure and na, with explicit binary denominators.
    pairs = [('yes', 'yes'), ('yes', 'unsure'), ('unsure', 'no'), ('no', 'no'), ('na', 'yes'), ('unsure', 'unsure')]
    ag = AN.agreement_pairs(pairs, ['SYN01', 'SYN02'])
    assert ag['n_total'] == 6 and ag['n'] == 5 and ag['excluded_na'] == 1
    assert ag['raw_contingency']['yes']['unsure'] == 1 and ag['raw_contingency']['unsure']['unsure'] == 1
    assert sum(sum(row.values()) for row in ag['raw_contingency'].values()) == 6
    assert ag['agreement'] == 4/5 and ag['raw_agreement'] == 3/6
    assert ag['positive_agreement']['value'] == 2/3 and ag['negative_agreement']['value'] == 6/7
    assert ag['S1_exclude_unsure']['n'] == 2 and ag['S1_exclude_unsure']['excluded_unsure'] == 3
    assert ag['S1_exclude_unsure']['kappa'] == 1 and ag['S1_exclude_unsure']['negative_agreement']['value'] == 1
    assert ag['S2_unsure_as_yes']['n'] == 5
    ok('T16_four_category_table_and_specific_agreement_denominators')

    # Small branches/classes remain visible, no global gate or invented cutoff.
    synth_answers(kr, f1, 'SYN01', BASE, 1); synth_answers(kr, f2, 'SYN02', BASE, 2)
    sparse = dict(items)
    pp = [u for u, it in sparse.items() if it['branch'] == 'PP']
    for u in pp[2:]:
        del sparse[u]
    sparse_e = AN.endpoints(sparse, AN.load_answers([f1, f2]), ['SYN01', 'SYN02'], lambda i: i)
    assert sparse_e['kappa']['by_branch']['PP']['n_total'] == 2
    assert sparse_e['kappa']['by_branch']['PP']['small_sample']
    assert set(AN.CLASSES8) <= set(sparse_e['kappa']['by_class'])
    sparse_d = AN.decide(sparse_e, ['SYN01', 'SYN02'])
    assert 'D1' in sparse_d and any(w['scope'] == 'by_branch/PP' and w['code'] == 'SMALL_SAMPLE' for w in sparse_d['warnings'])
    empty = AN.agreement_pairs([], ['SYN01', 'SYN02'])
    assert empty['status'] == 'NOT_ESTIMABLE' and empty['reason'] == 'NO_ELIGIBLE_PAIRS'
    ok('T17_small_branch_and_empty_agreement')

    # Preserve original answer bytes and rows including unsure, repeat presentations.
    res = run(wd, 'preservation', key, [f1, f2])
    assert (wd/'out/preservation/raw_answers/reader_1.csv').read_bytes() == f1.read_bytes()
    assert (wd/'out/preservation/raw_answers/reader_2.csv').read_bytes() == f2.read_bytes()
    raw = list(csv.DictReader((wd/'out/preservation/ORIGINAL_ANSWERS.csv').open(encoding='utf-8-sig')))
    assert len(raw) == 2*391 and sum(r['is_repeat'] == 'True' for r in raw) == 72
    assert any(r['K1_presence'] == 'unsure' for r in raw)
    for name in ('image_clusters', 'group_clusters', 'VAL38'):
        assert set(res['decision_sensitivity'][name]) == {'primary', 'S1', 'S2', 'na_not_yes'}
    assert res['decisions']['allowed_actions'] == []
    assert all(x in res['decisions']['forbidden_actions'] for x in ('automatic_relabel', 'corrected_metrics', 'open_training'))
    assert AN.THR == OLD.THR
    ok('T18_preservation_sensitivity_and_unchanged_thresholds')

    # T12 guards
    def refused(fn, word='REFUSED'):
        try:
            fn()
        except (AssertionError, FileExistsError) as ex:
            return word in str(ex) or isinstance(ex, FileExistsError)
        return False
    assert refused(lambda: AN.main(['--synthetic', '--key', str(AN.REAL_KEY), '--groups', str(wd/'groups.json'), '--out', str(wd/'out/g1'), str(f1)]))
    assert refused(lambda: AN.main(['--synthetic', '--key', str(key), '--groups', str(wd/'groups.json'), '--out', str(AN.RF/'tmp_should_not_exist'), str(f1)]))
    g = wd/'nonsyn.csv'; synth_answers(kr, g, 'BS01', BASE, 1)
    assert refused(lambda: AN.main(['--synthetic', '--key', str(key), '--groups', str(wd/'groups.json'), '--out', str(wd/'out/g3'), str(g)]))
    assert refused(lambda: run(wd, 't1', key, [f1, f2]))  # existing output -> refused
    # Stub only the lock location. Refuse before loading any real item/key/answer.
    old_lock = AN.LOCK
    try:
        AN.LOCK = wd/'MISSING_LOCK.json'
        assert refused(lambda: AN.main(['--real', str(f1)]))
        AN.LOCK = wd/'BAD_LOCK.json'
        AN.LOCK.write_text(json.dumps({'files': {str(key): 'incorrect_hash'}}))
        assert refused(lambda: AN.main(['--real', str(f1)]))
    finally:
        AN.LOCK = old_lock
    assert not (AN.RF/'tmp_should_not_exist').exists() and not AN.REAL_OUT.exists()
    ok('T12_guards')

    summary = dict(data='SYNTHETIC_ONLY', passed=passed, n=len(passed), failed=0,
        tested_files={str(p.relative_to(AN.ROOT)).replace('\\', '/'): AN.sha(p) for p in
                      [Path(AN.__file__), Path(__file__), Path(OLD.__file__)]})
    (wd/'TEST_RESULTS.json').write_text(json.dumps(summary, indent=2), encoding='utf8')
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
