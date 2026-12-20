"""c3_blind_label_review_v1: locked analysis of returned blind-module answers (PROTOCOL.json + AMENDMENT_01.json).

Real mode (once, after every planned reviewer returned a COMPLETE file):
    python scripts/c3_blind_label_review_v1/analyze.py --real ket_qua_phan_mu_BS01_....csv [ket_qua_phan_mu_BS02_....csv]
Synthetic mode (tests only; synthetic key, synthetic images, reviewer ids SYN*; never under reports/):
    python scripts/c3_blind_label_review_v1/analyze.py --synthetic --key K.csv --groups G.json --out DIR a.csv [b.csv]

Never computes corrected precision / FP per image / AP / recall. 'unsure' is NOT CONFIRMED, never negative.
"""
import argparse
import csv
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
REAL_OUT = RF/'analysis'
LOCK = RF/'ANALYSIS_LOCK.json'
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
    if len(a) == 0:
        return None
    po = float((a == b).mean()); pa, pb = a.mean(), b.mean(); pe = pa*pb+(1-pa)*(1-pb)
    return dict(n=int(len(a)), agreement=po, yes_prevalence=[float(pa), float(pb)], kappa=None if pe >= 1 else (po-pe)/(1-pe))


def inter_kappa(items, ans, rids):
    a, b = [], []
    for it in items:
        k = [ans[r][it['code']][0] for r in rids]
        if 'na' in k:
            continue
        a.append(k[0] == 'yes'); b.append(k[1] == 'yes')
    return kappa(a, b)


def intra(repeats, items, ans, rid, gap_filter):
    a, b = [], []
    for rp in repeats:
        if not gap_filter(rp['gap']):
            continue
        k0, k1 = ans[rid][items[rp['uid']]['code']][0], ans[rid][rp['code']][0]
        if 'na' in (k0, k1):
            continue
        a.append(k0 == 'yes'); b.append(k1 == 'yes')
    return kappa(a, b)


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
    crits = ['primary', 'S1', 'S2']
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
                             **{c: boot({'A58': [a for a, _ in used], 'C58': [c for _, c in used]}, ans, rids, c, cluster_of, diffs=[('A58', 'C58')]) for c in crits})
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
        E['kappa']['by_class'] = {k: inter_kappa(v, ans, rids) for k, v in sorted(cls.items()) if len(v) >= THR['min_class']}
    return E


def decide(E, rids):
    if len(rids) < 2:
        return dict(overall='SINGLE_READER_DESCRIPTIVE' if rids else 'NOT_RUN', note='không áp ngưỡng, không tính κ (amendment #3)')
    d = {}
    k = E['kappa']; low_cls = [c for c, v in k['by_class'].items() if v and v['kappa'] is not None and v['kappa'] < THR['kappa']]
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


def analyse(key_path, answer_paths, group_map, out_dir, mode):
    items, repeats = load_key(key_path)
    ans = load_answers(answer_paths)
    rids = sorted(ans)
    codes = {it['code'] for it in items.values()} | {r['code'] for r in repeats}
    for r in rids:
        assert set(ans[r]) == codes, f'{r}: item set differs from key'
    res = dict(mode=mode, readers=rids, n_unique=len(items), n_repeats=len(repeats), thresholds=THR, prohibited=PROHIBITED,
               key_sha256=sha(key_path), answers_sha256={Path(p).name: sha(p) for p in answer_paths})
    res['primary_image_clusters'] = endpoints(items, ans, rids, lambda i: i)
    res['decisions'] = decide(res['primary_image_clusters'], rids)
    res['sensitivity_group_clusters'] = endpoints(items, ans, rids, lambda i: group_map[str(i)])
    v38 = {u: it for u, it in items.items() if it['VAL38']}
    res['sensitivity_VAL38'] = endpoints(v38, ans, rids, lambda i: i)
    res['sensitivity_VAL38']['decisions'] = decide(res['sensitivity_VAL38'], rids)
    res['intra_reader'] = {r: dict(primary_gap_ge_100=intra(repeats, items, ans, r, lambda g: g >= THR['repeat_gap']),
                                   short_gap_lt_100=intra(repeats, items, ans, r, lambda g: g < THR['repeat_gap']),
                                   all_repeats=intra(repeats, items, ans, r, lambda g: True)) for r in rids}
    out_dir.mkdir(parents=True)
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
        ko = E['kappa']['overall']
        L += ['', f"κ chung: {_f(ko['kappa'])} (đồng thuận thô {_f(ko['agreement'])}; tỉ lệ 'có' của từng người {', '.join(_f(x) for x in ko['yes_prevalence'])})."]
        if d.get('D0_via_per_class_clause_only'):
            L.append('**Lưu ý (AMENDMENT_01 A8):** D0 kích hoạt chỉ do điều kiện κ theo lớp, trong khi κ chung ≥ 0,40. Có thể là nghịch lý tỉ lệ; xem κ, đồng thuận thô và tỉ lệ "có" theo lớp trong `ANALYSIS_RESULTS.json`.')
    L += ['', 'CI chứa 0 nghĩa là chưa phát hiện khác biệt ở cỡ mẫu này, không phải tương đương. Chi tiết: `ANALYSIS_RESULTS.json`.']
    return '\n'.join(L)+'\n'


# ---------------------------------------------------------------- guards / CLI
def lock_ok():
    if not LOCK.exists():
        return False, 'ANALYSIS_LOCK.json missing'
    lk = json.loads(LOCK.read_text(encoding='utf8'))
    bad = [f for f, h in lk['files'].items() if sha(ROOT/f) != h]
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
        assert a.key is None and a.out is None and a.groups is None, 'REFUSED: real mode uses fixed key/out'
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
        assert RF.resolve() not in out.parents and out != RF.resolve(), 'REFUSED: synthetic output must stay outside reports/'
        ans = load_answers(a.answers)
        assert all(r.upper().startswith('SYN') for r in ans), 'REFUSED: synthetic mode needs SYN* reviewer ids'
        res = analyse(key, a.answers, json.loads(Path(a.groups).read_text()), out, 'synthetic')
    print(json.dumps(res['decisions'], ensure_ascii=True, indent=1))  # ascii: Windows console safe; files are UTF-8
    return res


if __name__ == '__main__':
    main()
