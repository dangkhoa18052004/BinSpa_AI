"""Amendment 02 analysis; analyze.py and ANALYSIS_LOCK.json remain historical.

Real mode (once, after every planned reviewer returned a COMPLETE file):
    python scripts/c3_blind_label_review_v1/analyze_amendment02.py --real ket_qua_phan_mu_BS01_....csv [ket_qua_phan_mu_BS02_....csv]
Synthetic mode (tests only; synthetic key, synthetic images, reviewer ids SYN*; never under reports/):
    python scripts/c3_blind_label_review_v1/analyze.py --synthetic --key K.csv --groups G.json --out DIR a.csv [b.csv]

Never computes corrected precision / FP per image / AP / recall. 'unsure' is NOT CONFIRMED, never negative.
"""
import argparse
import csv
import copy
import hashlib
import importlib.util
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
V = 'c3_blind_label_review_v1'
RF = ROOT/'reports'/V
REAL_KEY = RF/'internal/ITEM_KEY.csv'
REAL_OUT = RF/'analysis_amendment02'
LOCK = RF/'ANALYSIS_LOCK_AMENDMENT_02.json'
CLASSES8 = ['closed_comedo', 'open_comedo', 'papule', 'pustule', 'nodule', 'melasma', 'atrophic_scar', 'hypertrophic_scar']
REPS, SEED = 2000, 2026
VAL38_DROP = {155, 86}
THR = dict(p_A=.30, r_B=.70, BF_margin=.15, kappa=.40, unsure=.30, na=.10, min_class=8, repeat_gap=100)
PROHIBITED = ('Không tính precision, FP/ảnh, AP hay recall "đã hiệu chỉnh" từ các câu trả lời. "Không chắc" là chưa xác nhận, không phải âm tính. '
              'Vùng đối chứng không phải âm tính thật; A − C là chênh lệch giữa hai loại vùng. Không đổi nhãn, không tạo hard negative, không chọn ngưỡng/checkpoint.')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _check_answers_module():
    spec = importlib.util.spec_from_file_location('ca', Path(__file__).with_name('check_answers.py'))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


# ---------------------------------------------------------------- loading
def load_key(path):
    rows = list(csv.DictReader(open(path, encoding='utf8')))
    items, repeats = {}, []
    for r in rows:
        if r['repeat'] == 'False':
            items[r['uid']] = dict(uid=r['uid'], code=r['code'], pos=int(r['position']), branch=r['branch'], image=int(r['image_id']),
                                   src_class=r['src_class'], nearest=r['nearest_GT_label'], paired_A=r['paired_A'], matched_to=r['matched_to'],
                                   same_image=('same_image' in r['match']) if r['branch'] == 'F' else None, VAL38=int(r['image_id']) not in VAL38_DROP)
    for r in rows:
        if r['repeat'] == 'True':
            repeats.append(dict(uid=r['uid'], code=r['code'], gap=int(r['position'])-items[r['uid']]['pos']))
    return items, repeats


def load_answers(paths):
    out = {}
    for p in paths:
        rows = list(csv.DictReader(open(p, encoding='utf-8-sig', newline='')))
        rid = {r['reviewer_id'] for r in rows if r['reviewer_id']}
        assert len(rid) == 1, f'{p}: expected one reviewer id, got {rid}'
        rid = rid.pop(); assert rid not in out, f'duplicate reviewer {rid}'
        out[rid] = {r['item']: (r['K1_presence'], r['K2_class'], r['K3_second_class']) for r in rows}
    return out


# ---------------------------------------------------------------- per-item status
def item_status(reads):
    """reads: list of K1 per reader. Two readers: CONFIRMED_YES / CONFIRMED_NO / UNCONFIRMED / NOT_ASSESSABLE.
    One reader: YES / NO / UNSURE / NOT_ASSESSABLE. 'unsure' is never a negative."""
    if 'na' in reads:
        return 'NOT_ASSESSABLE'
    if len(reads) == 1:
        return dict(yes='YES', no='NO', unsure='UNSURE')[reads[0]]
    if all(k == 'yes' for k in reads):
        return 'CONFIRMED_YES'
    if all(k == 'no' for k in reads):
        return 'CONFIRMED_NO'
    return 'UNCONFIRMED'


def unit(item, ans, rids, crit):
    """(den, num) for one item under criterion crit in {'primary','S1','S2','no_or_na','class_match'}."""
    k1 = [ans[r][item['code']][0] for r in rids]
    if crit == 'no_or_na':  # D2: both readers no or na; denominator = all items
        return 1, int(all(k in ('no', 'na') for k in k1))
    if crit == 'na_not_yes':
        return 1, int(all(k == 'yes' for k in k1))
    if 'na' in k1:
        return 0, 0
    if crit == 'primary':
        return 1, int(all(k == 'yes' for k in k1))
    if crit == 'S1':
        return (0, 0) if 'unsure' in k1 else (1, int(all(k == 'yes' for k in k1)))
    if crit == 'S2':
        return 1, int(all(k in ('yes', 'unsure') for k in k1))
    if crit == 'class_match':
        return 1, int(all(k == 'yes' and ans[r][item['code']][1] == item['src_class'] for r, k in zip(rids, k1)))
    raise ValueError(crit)


# ---------------------------------------------------------------- bootstrap (cluster = image of EACH item)
def cluster_table(arm_items, ans, rids, crit, cluster_of):
    """per cluster (den, num) sums; each item contributes to the cluster of its OWN image (never the pair)."""
    t = defaultdict(lambda: [0, 0])
    for it in arm_items:
        d, n = unit(it, ans, rids, crit); c = cluster_of(it['image'])
        t[c][0] += d; t[c][1] += n
    return t


def boot(arms, ans, rids, crit, cluster_of, diffs=(), reps=REPS, seed=SEED):
    """arms: {name: [items]}. One resampled multiset of clusters is shared by every arm and every difference."""
    tabs = {a: cluster_table(v, ans, rids, crit, cluster_of) for a, v in arms.items()}
    cl = sorted({c for t in tabs.values() for c in t})
    D = {a: np.array([tabs[a].get(c, [0, 0])[0] for c in cl], float) for a in arms}
    N = {a: np.array([tabs[a].get(c, [0, 0])[1] for c in cl], float) for a in arms}
    rng = np.random.default_rng(seed)
    W = np.stack([np.bincount(rng.integers(0, len(cl), len(cl)), minlength=len(cl)) for _ in range(reps)]).astype(float) if cl else np.zeros((0, 0))
    out = {}
    with np.errstate(invalid='ignore', divide='ignore'):
        R = {a: (W@N[a])/(W@D[a]) if cl else np.array([]) for a in arms}
    for a in arms:
        den, num = D[a].sum(), N[a].sum()
        out[a] = dict(n=int(den), k=int(num), rate=None if den == 0 else num/den, ci95=_ci(R[a]), clusters=int((D[a] > 0).sum()))
    for a, b in diffs:
        dr = R[a]-R[b]; pa, pb = out[a]['rate'], out[b]['rate']
        out[f'{a}-{b}'] = dict(diff=None if pa is None or pb is None else pa-pb, ci95=_ci(dr))
    out['_meta'] = dict(clusters_total=len(cl), reps=reps, seed=seed)
    return out


def _ci(x):
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return None
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5)), int(len(x))]


# ---------------------------------------------------------------- agreement
def kappa(a, b):
    a, b = np.asarray(a, int), np.asarray(b, int)
    assert len(a) == len(b) and np.isin(a, [0, 1]).all() and np.isin(b, [0, 1]).all()
    n = int(len(a))
    yy = int(((a == 1) & (b == 1)).sum()); yn = int(((a == 1) & (b == 0)).sum())
    ny = int(((a == 0) & (b == 1)).sum()); nn = int(((a == 0) & (b == 0)).sum())
    po = (yy+nn)/n if n else None
    pa, pb = ((yy+yn)/n, (yy+ny)/n) if n else (None, None)
    # Integer arithmetic avoids treating rounding near Pe=1 as non-estimability.
    pe_num = (yy+yn)*(yy+ny)+(nn+ny)*(nn+yn)
    den = n*n-pe_num
    reason = 'NO_ELIGIBLE_PAIRS' if not n else 'EXPECTED_AGREEMENT_ONE_CONSTANT_SAME_CATEGORY' if not den else None
    def specific(num, denom):
        return dict(value=num/denom if denom else None, numerator=num, denominator=denom,
                    status='ESTIMABLE' if denom else 'NOT_ESTIMABLE', reason=None if denom else 'NO_RATINGS_IN_CATEGORY')
    return dict(n=n, status='NOT_ESTIMABLE' if reason else 'ESTIMABLE', reason=reason,
                agreement=po, agreement_numerator=yy+nn, agreement_denominator=n,
                expected_agreement=pe_num/(n*n) if n else None, yes_prevalence=[pa, pb],
                kappa=((yy+nn)*n-pe_num)/den if den else None,
                contingency={'yes': {'yes': yy, 'not_yes': yn}, 'not_yes': {'yes': ny, 'not_yes': nn}},
                positive_agreement=specific(2*yy, 2*yy+yn+ny),
                negative_agreement=specific(2*nn, 2*nn+yn+ny))


def agreement_pairs(pairs, labels):
    """Preserve four K1 categories. Binary complement is NOT a confirmed negative."""
    categories = ('yes', 'no', 'unsure', 'na')
    table = {a: {b: 0 for b in categories} for a in categories}
    for a, b in pairs:
        table[a][b] += 1
    eligible = [(a, b) for a, b in pairs if 'na' not in (a, b)]
    out = kappa([a == 'yes' for a, b in eligible], [b == 'yes' for a, b in eligible])
    out.update(n_total=len(pairs), excluded_na=len(pairs)-len(eligible), reader_order=labels,
               raw_categories=list(categories), raw_contingency=table,
               raw_agreement=sum(table[c][c] for c in categories)/len(pairs) if pairs else None,
               raw_agreement_denominator=len(pairs),
               raw_distribution={r: {c: dict(count=sum(p[i] == c for p in pairs),
                    share=sum(p[i] == c for p in pairs)/len(pairs) if pairs else None) for c in categories}
                    for i, r in enumerate(labels)},
               binary_definition='yes vs not_yes (no + unsure); exclude pair if either na. Negative agreement here means not_yes agreement, NOT confirmed absence.',
               binary_denominator='n = pairs with neither na; includes unsure as NOT CONFIRMED',
               small_sample=len(pairs) < THR['min_class'],
               small_sample_note='n_total < 8: descriptive warning using existing support convention; no new decision gate' if len(pairs) < THR['min_class'] else None)
    strict = [(a, b) for a, b in eligible if 'unsure' not in (a, b)]
    out['S1_exclude_unsure'] = dict(kappa([a == 'yes' for a, b in strict], [b == 'yes' for a, b in strict]),
        excluded_na=out['excluded_na'], excluded_unsure=len(eligible)-len(strict),
        binary_definition='yes vs no; exclude pair if either na or unsure; negative agreement is explicit no/no')
    out['S2_unsure_as_yes'] = dict(kappa([a in ('yes', 'unsure') for a, b in eligible],
        [b in ('yes', 'unsure') for a, b in eligible]), binary_definition='yes + unsure vs no; exclude pair if either na; sensitivity only')
    return out


def inter_kappa(items, ans, rids):
    return agreement_pairs([tuple(ans[r][it['code']][0] for r in rids) for it in items], rids)


def intra(repeats, items, ans, rid, gap_filter):
    pairs = []
    for rp in repeats:
        if not gap_filter(rp['gap']):
            continue
        k0, k1 = ans[rid][items[rp['uid']]['code']][0], ans[rid][rp['code']][0]
        pairs.append((k0, k1))
    return agreement_pairs(pairs, [rid+':original', rid+':repeat'])


# ---------------------------------------------------------------- analysis
def shares(items, ans, rids):
    c = Counter(item_status([ans[r][it['code']][0] for r in rids]) for it in items)
    n = len(items)
    return dict(n=n, **{k: dict(k=v, share=v/n) for k, v in sorted(c.items())})


def flags(items, ans, rids):
    f = {}
    for r in rids:
        k1 = [ans[r][it['code']][0] for it in items]
        f[r] = dict(unsure_share=k1.count('unsure')/len(k1) if k1 else None, na_share=k1.count('na')/len(k1) if k1 else None)
    return dict(per_reader=f, INCONCLUSIVE=any(v['unsure_share'] is not None and v['unsure_share'] > THR['unsure'] for v in f.values()),
                NA_REPORT_SEPARATELY=any(v['na_share'] is not None and v['na_share'] > THR['na'] for v in f.values()))


def endpoints(items, ans, rids, cluster_of):
    by = defaultdict(list)
    for it in items.values():
        by[it['branch']].append(it)
    two = len(rids) == 2
    E = dict(status_shares={b: shares(v, ans, rids) for b, v in sorted(by.items())},
             flags={b: flags(v, ans, rids) for b, v in sorted(by.items())})
    crits = ['primary', 'S1', 'S2', 'na_not_yes']
    # E1: A all 60
    E['E1_A_all'] = {c: boot({'A': by['A']}, ans, rids, c, cluster_of)['A'] for c in crits}
    # E2: 58 complete pairs, both items assessable
    pairs = [(items[c['paired_A']], c) for c in by['C_placebo']]
    def assessable(it):
        return 'na' not in [ans[r][it['code']][0] for r in rids]
    used = [(a, c) for a, c in pairs if assessable(a) and assessable(c)]
    E['E2_A_C_pairs'] = dict(pairs_complete=len(pairs), pairs_used=len(used), dropped_na=len(pairs)-len(used),
                             A_without_placebo=sorted(set(it['uid'] for it in by['A'])-set(a['uid'] for a, _ in pairs)),
                             same_image_all=all(a['image'] == c['image'] for a, c in pairs),
                             **{crit: boot({'A58': [a for a, _ in (pairs if crit == 'na_not_yes' else used)],
                                            'C58': [c for _, c in (pairs if crit == 'na_not_yes' else used)]},
                                           ans, rids, crit, cluster_of, diffs=[('A58', 'C58')]) for crit in crits})
    # E3: B strata vs matched F (items pooled per arm; each item in its own image cluster)
    E['E3_B_F'] = {}
    for s in ('B1', 'B2'):
        F = [f for f in by['F'] if f['matched_to'].startswith(s+':')]
        same = [(items[f['matched_to']], f) for f in F if f['same_image']]
        same = [(b, f) for b, f in same if assessable(b) and assessable(f)]
        E['E3_B_F'][s] = dict(
            n_B=len(by[s]), n_F=len(F), F_other_image=sum(not f['same_image'] for f in F),
            **{c: boot({s: by[s], 'F_'+s: F}, ans, rids, c, cluster_of, diffs=[(s, 'F_'+s)]) for c in crits + ['class_match']},
            no_or_na=boot({s: by[s], 'F_'+s: F}, ans, rids, 'no_or_na', cluster_of),
            same_image_pairs=dict(n=len(same), **boot({s: [b for b, _ in same], 'F_'+s: [f for _, f in same]}, ans, rids, 'primary', cluster_of, diffs=[(s, 'F_'+s)])))
    # E4: A' descriptive
    E['E4_A_prime'] = dict(primary=boot({'A_prime': by['A_prime']}, ans, rids, 'primary', cluster_of)['A_prime'],
                           K2_by_reader={r: dict(Counter(ans[r][it['code']][1] for it in by['A_prime'] if ans[r][it['code']][1])) for r in rids})
    # E5: PP descriptive
    pp = {}
    for it in by['PP']:
        cats = []
        for r in rids:
            k1, k2, k3 = ans[r][it['code']]
            names = {k2, k3} - {'', 'none', 'unsure_class'}
            g, p = it['nearest'] in names, 'papule' in names
            cats.append('not_assessable' if k1 == 'na' else 'no_or_no_class' if not names else 'both_GT_and_papule' if g and p else 'GT_class' if g else 'papule' if p else 'other_class')
        pp[it['uid']] = cats
    E['E5_PP'] = dict(n=len(pp), per_reader={r: dict(Counter(v[i] for v in pp.values())) for i, r in enumerate(rids)},
                      all_readers_same_category=dict(Counter(v[0] for v in pp.values() if len(set(v)) == 1)) if two else None,
                      by_GT_class={g: sum(1 for it in by['PP'] if it['nearest'] == g) for g in ('pustule', 'closed_comedo')})
    # per class
    E['per_class'] = {}
    for b in ('A', 'A_prime', 'B1', 'B2', 'F', 'PP'):
        cl = defaultdict(list)
        for it in by[b]:
            cl[it['src_class']].append(it)
        E['per_class'][b] = {k: (boot({k: v}, ans, rids, 'primary', cluster_of)[k] if len(v) >= THR['min_class'] else dict(n_items=len(v), note='không đủ mẫu'))
                             for k, v in sorted(cl.items())}
    # agreement
    if two:
        uni = [it for it in items.values()]
        E['kappa'] = dict(overall=inter_kappa(uni, ans, rids), by_branch={b: inter_kappa(v, ans, rids) for b, v in sorted(by.items())})
        cls = defaultdict(list)
        for it in uni:
            if it['src_class']:
                cls[it['src_class']].append(it)
        E['kappa']['by_class'] = {k: inter_kappa(cls[k], ans, rids) for k in sorted(set(CLASSES8) | set(cls))}
    return E


def decide_legacy(E, rids):
    """Frozen historical D0 behavior, including its erroneous interpretation of undefined kappa.

    ONLY a counterfactual comparison; never used as current evidence or a gate.
    If n=0, reconstruct the old undefined-kappa clause; the old executable instead raised TypeError.
    """
    if len(rids) < 2:
        return dict(overall='SINGLE_READER_DESCRIPTIVE' if rids else 'NOT_RUN', note='không áp ngưỡng, không tính κ (amendment #3)')
    d = {}
    k = E['kappa']; low_cls = [c for c, v in k['by_class'].items() if v and v['n_total'] >= THR['min_class'] and v['kappa'] is not None and v['kappa'] < THR['kappa']]
    d['D0'] = 'INCONCLUSIVE_LABEL_AMBIGUITY' if (k['overall']['kappa'] is None or k['overall']['kappa'] < THR['kappa'] or len(low_cls) >= 3) else 'PASS'
    d['D0_low_kappa_classes'] = low_cls
    d['D0_via_per_class_clause_only'] = bool(k['overall']['kappa'] is not None and k['overall']['kappa'] >= THR['kappa'] and len(low_cls) >= 3)  # AMENDMENT_01 A8
    fl = E['flags']
    pA = E['E1_A_all']['primary']['rate']
    if fl['A']['INCONCLUSIVE']:
        d1 = 'INCONCLUSIVE'
    elif pA is None or pA < THR['p_A']:
        d1 = 'BELOW_0.30 (chưa đạt ngưỡng nghi tham chiếu thiếu)'
    else:
        ci = E['E2_A_C_pairs']['primary']['A58-C58']['ci95']
        suf = '_CONTROL_INCONCLUSIVE' if fl['C_placebo']['INCONCLUSIVE'] else '_LOCATION_SPECIFIC' if (ci and ci[0] > 0) else '_NOT_YET_DISTINGUISHABLE_FROM_CONTROL'
        d1 = 'REFERENCE_INCOMPLETE_SUSPECTED' + suf
    d['D1'] = d1
    d['D2'] = {}
    for s in ('B1', 'B2'):
        e = E['E3_B_F'][s]
        if fl[s]['INCONCLUSIVE'] or fl['F']['INCONCLUSIVE']:
            d['D2'][s] = 'INCONCLUSIVE'; continue
        nn = e['no_or_na'][s]['rate']; rb = e['primary'][s]['rate']; rf = e['primary']['F_'+s]['rate']
        if nn is not None and nn >= THR['p_A']:
            d['D2'][s] = 'REFERENCE_RECOGNISABILITY_CONCERN'
        elif rb is not None and rf is not None and rb >= THR['r_B'] and rb >= rf-THR['BF_margin']:
            d['D2'][s] = 'NO_RECOGNISABILITY_ISSUE_DETECTED_AT_THIS_SAMPLE_SIZE'
        else:
            d['D2'][s] = 'MIXED'
    if d['D0'] != 'PASS':
        d['note'] = 'D0 overrides D1-D2'
        d['D1_reported_but_overridden'] = d.pop('D1'); d['D2_reported_but_overridden'] = d.pop('D2')
    d['overall'] = 'TWO_READERS_ANALYSED'
    return d


def decide(E, rids):
    historical = decide_legacy(E, rids)
    if len(rids) < 2:
        return historical
    warnings = []
    scopes = [('overall', E['kappa']['overall'])]
    scopes += [(f'{kind}/{key}', v) for kind in ('by_branch', 'by_class') for key, v in E['kappa'][kind].items()]
    for scope, v in scopes:
        if v['status'] == 'NOT_ESTIMABLE':
            warnings.append(dict(scope=scope, code='NOT_ESTIMABLE', reason=v['reason'], n=v['n'], n_total=v['n_total']))
        elif v['kappa'] < THR['kappa']:
            warnings.append(dict(scope=scope, code='LOW_KAPPA', kappa=v['kappa'], n=v['n'], n_total=v['n_total']))
        if v['small_sample']:
            warnings.append(dict(scope=scope, code='SMALL_SAMPLE', n=v['n'], n_total=v['n_total']))
    d1 = historical.get('D1', historical.get('D1_reported_but_overridden'))
    if E['E1_A_all']['primary']['rate'] is None and not E['flags']['A']['INCONCLUSIVE']:
        d1 = 'NOT_ESTIMABLE'
    return dict(overall='RESEARCH_SIGNALS_ONLY',
        D0='NOT_ESTIMABLE' if E['kappa']['overall']['status'] == 'NOT_ESTIMABLE' else 'AGREEMENT_WARNING' if warnings else 'NO_LOW_KAPPA_WARNING',
        D0_role='agreement warning only; never overrides D1/D2; no raw-agreement cutoff',
        D1=d1,
        D2=historical.get('D2', historical.get('D2_reported_but_overridden')),
        warnings=warnings, branch_flags=E['flags'],
        interpretation='D1/D2 are research signals conditional on agreement, uncertainty and sensitivity. Undefined kappa is neither PASS nor evidence of ambiguous labels.',
        allowed_actions=[], forbidden_actions=['automatic_relabel', 'corrected_metrics', 'open_training', 'new_audit_round'])


def decision_sensitivity(E, rids):
    out = {}
    for crit in ('primary', 'S1', 'S2', 'na_not_yes'):
        e = copy.deepcopy(E)
        e['E1_A_all']['primary'] = e['E1_A_all'][crit]
        e['E2_A_C_pairs']['primary'] = e['E2_A_C_pairs'][crit]
        for v in e['E3_B_F'].values():
            v['primary'] = v[crit]
        out[crit] = decide(e, rids)
    return out


def analyse(key_path, answer_paths, group_map, out_dir, mode):
    assert not out_dir.exists(), 'REFUSED: output already exists'
    items, repeats = load_key(key_path)
    ans = load_answers(answer_paths)
    rids = sorted(ans)
    assert len(rids) in (1, 2), 'REFUSED: exactly one or two distinct readers required'
    codes = {it['code'] for it in items.values()} | {r['code'] for r in repeats}
    for r in rids:
        assert set(ans[r]) == codes, f'{r}: item set differs from key'
    res = dict(mode=mode, readers=rids, n_unique=len(items), n_repeats=len(repeats), thresholds=THR, prohibited=PROHIBITED,
               key_sha256=sha(key_path), answers_sha256={Path(p).name: sha(p) for p in answer_paths})
    res['primary_image_clusters'] = endpoints(items, ans, rids, lambda i: i)
    res['decisions'] = decide(res['primary_image_clusters'], rids)
    res['legacy_D0_comparison'] = dict(historical_only=True,
        warning='Old D0 rule counterfactual, including old undefined-kappa handling. Not the Amendment 02 interpretation.',
        old_executable_status='ERROR_NO_ELIGIBLE_PAIRS' if len(rids) == 2 and res['primary_image_clusters']['kappa']['overall']['n'] == 0 else 'COMPARABLE',
        empty_pair_note='For n=0 the old executable raised TypeError; decisions below reconstruct its undefined-kappa rule, not a successfully executed old result.',
        decisions=decide_legacy(res['primary_image_clusters'], rids))
    res['sensitivity_group_clusters'] = endpoints(items, ans, rids, lambda i: group_map[str(i)])
    v38 = {u: it for u, it in items.items() if it['VAL38']}
    res['sensitivity_VAL38'] = endpoints(v38, ans, rids, lambda i: i)
    res['sensitivity_VAL38']['decisions'] = decide(res['sensitivity_VAL38'], rids)
    res['decision_sensitivity'] = {name: decision_sensitivity(res[key], rids) for name, key in
        [('image_clusters', 'primary_image_clusters'), ('group_clusters', 'sensitivity_group_clusters'), ('VAL38', 'sensitivity_VAL38')]}
    res['analysis_version'] = 'AMENDMENT_02'
    res['analysis_lock_sha256'] = sha(LOCK) if mode == 'real' else None
    res['denominators'] = dict(primary='Neither reader na; unsure remains unconfirmed in denominator.',
        S1='Neither reader na or unsure.', S2='Neither reader na; unsure as yes is upper-bound sensitivity only.',
        na_not_yes='All items, na as not_yes; never true negative.',
        D2_no_or_na='All items; numerator only when BOTH readers chose no or na; unsure excluded from numerator.',
        A_C='Complete same-image pairs; primary/S1/S2 first exclude pair if either item has any na; per-arm S1 denominators are reported separately.',
        agreement='See n_total, n, excluded_na, raw_contingency and explicit specific-agreement denominators in every scope.')
    res['intra_reader'] = {r: dict(primary_gap_ge_100=intra(repeats, items, ans, r, lambda g: g >= THR['repeat_gap']),
                                   short_gap_lt_100=intra(repeats, items, ans, r, lambda g: g < THR['repeat_gap']),
                                   all_repeats=intra(repeats, items, ans, r, lambda g: True)) for r in rids}
    out_dir.mkdir(parents=True)
    raw_dir = out_dir/'raw_answers'; raw_dir.mkdir()
    for rid, path in zip([next(iter(load_answers([p]))) for p in answer_paths], answer_paths):
        # Byte-preserved inputs, including unsure, comments and repeated presentations.
        (raw_dir/f'reader_{rids.index(rid)+1}.csv').write_bytes(Path(path).read_bytes())
    with (out_dir/'ORIGINAL_ANSWERS.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['reader', 'item', 'K1_presence', 'K2_class', 'K3_second_class', 'is_repeat'])
        rep_codes = {r['code'] for r in repeats}
        for rid in rids:
            for code, values in ans[rid].items():
                writer.writerow([rid, code, *values, code in rep_codes])
    (out_dir/'ANALYSIS_RESULTS.json').write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding='utf8')
    (out_dir/'ANALYSIS_REPORT.md').write_text(report(res), encoding='utf8')
    return res


def _f(x):
    return '—' if x is None else f'{x:.3f}'


def _ci_s(ci):
    return '—' if not ci else f'[{ci[0]:.3f}, {ci[1]:.3f}]'


def report(res):
    E = res['primary_image_clusters']; d = res['decisions']; two = len(res['readers']) == 2
    L = [f"# Kết quả review mù C3 ({res['mode']})", '', f"Người review: {', '.join(res['readers'])}. Mục duy nhất: {res['n_unique']}; mục lặp: {res['n_repeats']}.", '',
         f"**Quyết định:** `{json.dumps(d, ensure_ascii=False)}`", '', f'> {PROHIBITED}', '',
         'Cụm bootstrap chính: ảnh của **từng** mục (cặp B−F khác ảnh nằm ở hai cụm). Độ nhạy: 8 nhóm, VAL38.', '',
         '## Trạng thái mục theo nhánh', '', '| Nhánh | n | ' + ('Xác nhận có | Xác nhận không | Chưa xác nhận' if two else 'Có | Không | Không chắc') + ' | Không đánh giá được |', '|---|---:|---:|---:|---:|---:|']
    keys = ['CONFIRMED_YES', 'CONFIRMED_NO', 'UNCONFIRMED'] if two else ['YES', 'NO', 'UNSURE']
    for b, s in E['status_shares'].items():
        L.append(f"| {b} | {s['n']} | " + ' | '.join(_f(s.get(k, {}).get('share', 0)) for k in keys+['NOT_ASSESSABLE']) + ' |')
    a = E['E1_A_all']['primary']; p = E['E2_A_C_pairs']
    L += ['', '"Chưa xác nhận" (có người chọn không chắc, hoặc hai người khác nhau) không phải âm tính.', '',
          '## A và đối chứng', '', f"- p_A trên toàn bộ A: {_f(a['rate'])} {_ci_s(a['ci95'])}, n = {a['n']} (dùng cho D1).",
          f"- Cặp A−C đầy đủ: {p['pairs_complete']}; dùng {p['pairs_used']}; bỏ vì không đánh giá được: {p['dropped_na']}.",
          f"- p_A58 = {_f(p['primary']['A58']['rate'])}, p_C58 = {_f(p['primary']['C58']['rate'])}, Δ = {_f(p['primary']['A58-C58']['diff'])} {_ci_s(p['primary']['A58-C58']['ci95'])}."]
    L += ['', '## B so với đối chứng dương F', '']
    for s, e in E['E3_B_F'].items():
        L.append(f"- {s}: r_B = {_f(e['primary'][s]['rate'])}, r_F = {_f(e['primary']['F_'+s]['rate'])}, Δ = {_f(e['primary'][s+'-F_'+s]['diff'])} "
                 f"{_ci_s(e['primary'][s+'-F_'+s]['ci95'])}; F khác ảnh: {e['F_other_image']}; chỉ cặp cùng ảnh (n = {e['same_image_pairs']['n']}): "
                 f"Δ = {_f(e['same_image_pairs'][s+'-F_'+s]['diff'])} {_ci_s(e['same_image_pairs'][s+'-F_'+s]['ci95'])}.")
    if two:
        L += ['', '## Amendment 02: độ đồng thuận', '',
              'D0 chỉ cảnh báo; không phủ quyết D1/D2. Không có ngưỡng đồng thuận thô mới. '
              'κ không xác định là NOT_ESTIMABLE, không phải PASS hay bằng chứng nhãn mơ hồ.', '',
              'Bảng gốc giữ cả không chắc và không đánh giá được trong `ORIGINAL_ANSWERS.csv`; '
              '`raw_answers/` giữ nguyên byte của các file đầu vào. Thứ tự hàng/cột theo reader_order. '
              'yes=có; no=không; unsure=không chắc; na=không đánh giá được.', '',
              'Nhị phân chính: yes so với not_yes=no+unsure, loại cặp có na. '
              'Đồng thuận riêng dương = 2YY/(2YY+YN+NY); riêng âm = 2NN/(2NN+YN+NY). '
              'Ở phép chính, âm chỉ là not_yes, không phải xác nhận không có tổn thương. '
              'S1 loại unsure và na, so yes/no; mẫu số bằng 0 luôn ghi NOT_ESTIMABLE. '
              'Đồng thuận thô bốn đáp án dùng tất cả mục; đồng thuận thô nhị phân dùng n sau loại na.', '']
        scopes = [('chung', E['kappa']['overall'])]
        scopes += [(f'{kind}/{key}', v) for kind in ('by_branch', 'by_class') for key, v in E['kappa'][kind].items()]
        for scope, v in scopes:
            L += [f'### {scope}', '',
                  f"n tổng={v['n_total']}; n nhị phân={v['n']}; loại na={v['excluded_na']}; "
                  f"κ={_f(v['kappa'])}; {v['status']}; nguyên nhân={v['reason'] or '—'}. "
                  f"Đồng thuận thô bốn đáp án={_f(v['raw_agreement'])}; nhị phân={_f(v['agreement'])}. "
                  f"{v['small_sample_note'] or ''}", '',
                  '| Người 1 \\ Người 2 | yes | no | unsure | na |', '|---|---:|---:|---:|---:|']
            for c, cells in v['raw_contingency'].items():
                L.append('| '+c+' | '+' | '.join(str(cells[k]) for k in v['raw_categories'])+' |')
            L += ['', '| Người | yes | no | unsure | na |', '|---|---:|---:|---:|---:|']
            for rid, dist in v['raw_distribution'].items():
                L.append('| '+rid+' | '+' | '.join(f"{dist[c]['count']} ({_f(dist[c]['share'])})" for c in v['raw_categories'])+' |')
            for name, block in [('Chính: yes/not_yes', v), ('S1: yes/no', v['S1_exclude_unsure']), ('S2: yes+unsure/no', v['S2_unsure_as_yes'])]:
                L += ['', f"{name}: n={block['n']}, κ={_f(block['kappa'])} ({block['status']}; {block['reason'] or '—'})."]
                for key, label in [('positive_agreement', 'dương'), ('negative_agreement', 'âm')]:
                    z = block[key]
                    L.append(f"- Đồng thuận riêng {label}: {_f(z['value'])}; {z['numerator']}/{z['denominator']}; {z['status']}; {z['reason'] or '—'}.")
        L += ['', '## Đối chiếu D0 cũ (chỉ lịch sử)', '',
              'Quyết định dưới đây tái hiện quy tắc cũ, kể cả cách xử lý sai κ không xác định. Không dùng làm kết luận hiện hành.', '',
              '```json', json.dumps(res['legacy_D0_comparison'], ensure_ascii=False, indent=2), '```']
    L += ['', '## Tín hiệu nghiên cứu và độ nhạy', '',
          'D1/D2 chỉ là tín hiệu nghiên cứu kèm cảnh báo và độ nhạy, không tự sửa nhãn, công bố metric đã hiệu chỉnh, mở train hoặc thêm vòng audit. '
          'Giữ ngưỡng p_A≥0,30; no+na≥0,30; r_B≥0,70 và r_B≥r_F−0,15. '
          'Quy tắc >30% không chắc và >10% na giữ nguyên trong mọi độ nhạy. '
          'Cụm nhóm chỉ có 8 nhóm: CI thô và hạn chế. Độ nhạy S2 là cận trên cho có, không phải xác nhận có.', '',
          '| Cụm/tập | Cách tính | n A | p_A | Δ A−C (CI95) | D1 | D2 |', '|---|---|---:|---:|---|---|---|']
    for name, key in [('image_clusters', 'primary_image_clusters'), ('group_clusters', 'sensitivity_group_clusters'), ('VAL38', 'sensitivity_VAL38')]:
        for crit, dec in res['decision_sensitivity'][name].items():
            ep = res[key]; ar = ep['E1_A_all'][crit]; delta = ep['E2_A_C_pairs'][crit]['A58-C58']
            L.append(f"| {name} | {crit} | {ar['n']} | {_f(ar['rate'])} | {_f(delta['diff'])} {_ci_s(delta['ci95'])} | "
                     f"{dec.get('D1', dec['overall'])} | {json.dumps(dec.get('D2', {}), ensure_ascii=False)} |")
    L += ['', 'Mẫu số: '+json.dumps(res['denominators'], ensure_ascii=False), '',
          'Cảnh báo theo từng phạm vi, phân bố đáp án, bảng 2×2, số mục/cụm, mẫu số B/F và độ nhạy đầy đủ nằm trong `ANALYSIS_RESULTS.json`.']
    L += ['', 'CI chứa 0 nghĩa là chưa phát hiện khác biệt ở cỡ mẫu này, không phải tương đương. Chi tiết: `ANALYSIS_RESULTS.json`.']
    return '\n'.join(L)+'\n'


# ---------------------------------------------------------------- guards / CLI
def lock_ok():
    if not LOCK.exists():
        return False, 'ANALYSIS_LOCK.json missing'
    lk = json.loads(LOCK.read_text(encoding='utf8'))
    bad = [f for f, h in lk['files'].items() if not (ROOT/f).is_file() or sha(ROOT/f) != h]
    return (not bad), (f'locked files changed: {bad}' if bad else 'ok')


def main(argv=None):
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--real', action='store_true'); g.add_argument('--synthetic', action='store_true')
    ap.add_argument('--key'); ap.add_argument('--groups'); ap.add_argument('--out')
    ap.add_argument('answers', nargs='+')
    a = ap.parse_args(argv)
    if a.real:
        ok, msg = lock_ok(); assert ok, f'REFUSED: {msg}'
        assert not REAL_OUT.exists(), 'REFUSED: analysis already exists (one analysis only)'
        assert not (RF/'analysis').exists(), 'REFUSED: historical real analysis exists; no second analysis'
        assert a.key is None and a.out is None and a.groups is None, 'REFUSED: real mode uses fixed key/out'
        assert len(a.answers) in (1, 2), 'REFUSED: one or two planned readers only'
        ca = _check_answers_module(); items, cols = ca.load_items()
        for p in a.answers:
            r = ca.check(p, items, cols)
            assert r['status'] == 'COMPLETE', f'REFUSED: {p} is {r["status"]}'
            assert not any(x.upper().startswith('SYN') for x in r['reviewer_id']), 'REFUSED: synthetic reviewer id in real mode'
        gm = {}
        for r in csv.DictReader((ROOT/'reports/c3_recall_precision_audit_v1/SEED_ERROR_OVERLAP.csv').open(encoding='utf8')):
            gm[r['image_id']] = r['group']
        res = analyse(REAL_KEY, a.answers, gm, REAL_OUT, 'real')
    else:
        key, out = Path(a.key).resolve(), Path(a.out).resolve()
        assert key != REAL_KEY.resolve(), 'REFUSED: synthetic mode must not use the real key'
        assert (ROOT/'reports').resolve() not in out.parents and out != (ROOT/'reports').resolve(), 'REFUSED: synthetic output must stay outside reports/'
        ans = load_answers(a.answers)
        assert all(r.upper().startswith('SYN') for r in ans), 'REFUSED: synthetic mode needs SYN* reviewer ids'
        res = analyse(key, a.answers, json.loads(Path(a.groups).read_text()), out, 'synthetic')
    print(json.dumps({k: v for k, v in res['decisions'].items() if k in ('overall', 'D0', 'D1', 'D2')}, ensure_ascii=True, indent=1))
    return res


if __name__ == '__main__':
    main()
