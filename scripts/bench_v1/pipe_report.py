"""M5 step 3 (CPU): benchmark report and the pipeline choice (plan section 7).

Inputs: pipe_policy.py results of the 6 pipelines x 3 seeds, the detector checkpoints' val_select scores
(eval_val_select.json) and the classifiers' completed.json.

Pipeline choice, on val_select only (written to runs/bench_v1/pipeline_selection.json before any T-set number is
read; the rule is fixed before any pipeline result):
  1. counts of the three seeds are pooled per lineage group (seed-averaged metrics);
  2. eligible = every val_select source meets its acceptance.yaml precision target (ACNE-DET, ACNE04: T1 targets;
     DetectDataSkin-2: T2) for location precision and for tier A / tier B precision where the tier is shown;
     no eligible pipeline -> all are ranked and the report says no pipeline met every target;
  3. criteria in order: mean per-source location recall, mean per-source coverage A+B on found, correct labels (A
     right type + B right group) per typed photo. At each step the leader is kept together with every pipeline whose
     paired bootstrap difference to it (1000 resamples of lineage groups, 95 %) contains 0; one left -> chosen;
     still tied after the last criterion -> the leader of the last criterion.
Seed spread (mean +- SD over 3 seeds) and data uncertainty (bootstrap CI) are reported separately. T1/T2/T3/T4 are
development sets (seen before); the served hyb_d1 bundle and the legacy pipeline are quoted from their own reports
(same evaluator).
Writes runs/bench_v1/pipeline_selection.json, reports/bench_v1/{results.json, summary.md}.
Usage: venv/Scripts/python.exe scripts/bench_v1/pipe_report.py
"""
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[0] / 'phase1'))
sys.path.insert(0, str(HERE.parents[0] / 'evaluation_v2'))
from common_bench import ARCHS, ROOT, RUNS, read_json, run_dir, write_json  # noqa: E402
from pipe_cache import CLS, PIPE, chosen, tag  # noqa: E402

SEEDS = (42, 43, 44)
OUT = ROOT / 'reports/bench_v1'
SELECTION = RUNS / 'pipeline_selection.json'
ACCEPT = ROOT / 'configs/selfie_v1/acceptance.yaml'
TARGET_SET = dict(acnedet_author='T1', acne04='T1', detectdataskin2='T2')
CRITERIA = ('location_recall_mean_source', 'coverage_AB_mean_source', 'correct_labels_per_typed_photo')
RESAMPLES, SEED = 1000, 0
NAME = dict(yolo26s='YOLO26s', rtdetr='RT-DETR-L', frcnn='Faster R-CNN', effnet='EfficientNet-B0', convnext='ConvNeXt-Tiny')


def pipes():
    return [(d, c) for d in ARCHS for c in CLS]


def pooled_counts(set_name, d, c):
    """{group: (source, Counter)} summed over the three seeds."""
    out = {}
    for s in SEEDS:
        for g, e in read_json(PIPE / tag(d, c, s) / 'counts.json')[set_name].items():
            src, cnt = out.setdefault(g, (e['source'], Counter()))
            cnt.update(e['counts'])
    return out


def criteria(by_source):
    """by_source: {source: dict of counts} -> the three choice criteria."""
    rec = [v.get('tp', 0) / v['gt'] for v in by_source.values() if v.get('gt', 0)]
    cov = [(v.get('found_A', 0) + v.get('found_B', 0)) / v['tp'] for v in by_source.values() if v.get('tp', 0)]
    typed = sum(v.get('typed_photos', 0) for v in by_source.values())
    lab = sum(v.get('a_correct', 0) + v.get('b_correct', 0) for v in by_source.values())
    return dict(location_recall_mean_source=float(np.mean(rec)) if rec else None,
                coverage_AB_mean_source=float(np.mean(cov)) if cov else None,
                correct_labels_per_typed_photo=lab / typed if typed else None)


def per_source(groups):
    tot = {}
    for src, cnt in groups.values():
        tot.setdefault(src, Counter()).update(cnt)
    return tot


def paired_diff(set_name, pairs, ref, keys=CRITERIA):
    """Paired bootstrap over lineage groups of (pipeline - ref) for each criterion -> {pipe: {crit: [lo, hi]}}."""
    data = {p: pooled_counts(set_name, *p) for p in set(pairs) | {ref}}
    groups = sorted(data[ref])
    src = [data[ref][g][0] for g in groups]
    counter_keys = sorted({k for p in data for _, c in data[p].values() for k in c})
    mats = {p: np.array([[data[p].get(g, ('', Counter()))[1].get(k, 0) for k in counter_keys] for g in groups], float) for p in data}
    rng = np.random.default_rng(SEED)
    W = np.stack([np.bincount(d, minlength=len(groups)) for d in rng.integers(0, len(groups), size=(RESAMPLES, len(groups)))])
    sources = sorted(set(src))
    masks = {s: np.array([x == s for x in src]) for s in sources}

    def crit_draws(M):
        out = []
        for w in W:
            by = {s: dict(zip(counter_keys, (w[masks[s]] @ M[masks[s]]))) for s in sources}
            out.append(criteria(by))
        return out

    ref_d = crit_draws(mats[ref])
    res = {}
    for p in pairs:
        if p == ref:
            continue
        d = crit_draws(mats[p])
        res[p] = {}
        for k in keys:
            v = [a[k] - b[k] for a, b in zip(d, ref_d) if a[k] is not None and b[k] is not None]
            res[p][k] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else None
    return res


def eligible(by_source, targets):
    from evaluate_pipeline import summarize
    fails = []
    for s, cnt in by_source.items():
        m, t = summarize(cnt), targets[TARGET_SET[s]]
        if m['location_precision'] is None or m['location_precision'] < t['location_precision']:
            fails.append(f'{s}: location precision')
        for tier in 'AB':
            v = m[f'tier_{tier}_precision']
            if m[f'tier_{tier}_shown'] and v < t[f'tier_{tier}_precision']:
                fails.append(f'{s}: tier {tier} precision')
    return fails


def choose(targets):
    stats = {}
    for p in pipes():
        by = per_source(pooled_counts('val_select', *p))
        stats[p] = dict(criteria=criteria(by), fails=eligible(by, targets))
    cand = [p for p in pipes() if not stats[p]['fails']]
    note = 'eligible pipelines ranked'
    if not cand:
        cand, note = pipes(), 'no pipeline met every val_select precision target; all ranked (trade-offs reported)'
    steps = []
    for k in CRITERIA:
        lead = max(cand, key=lambda p: stats[p]['criteria'][k] if stats[p]['criteria'][k] is not None else -1)
        ci = paired_diff('val_select', cand, lead, (k,)) if len(cand) > 1 else {}
        keep = [lead] + [p for p in cand if p != lead and ci[p][k] is not None and ci[p][k][1] >= 0]
        steps.append(dict(criterion=k, leader='+'.join(lead), kept=['+'.join(p) for p in keep],
                          diff_ci={'+'.join(p): v[k] for p, v in ci.items()}))
        cand = keep
        if len(cand) == 1:
            break
    pick = cand[0] if len(cand) == 1 else max(cand, key=lambda p: stats[p]['criteria'][CRITERIA[-1]] or -1)
    return pick, dict(note=note, steps=steps, stats={'+'.join(p): v for p, v in stats.items()})


def mean_sd(vals):
    v = [x for x in vals if x is not None]
    return (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, len(v)) if v else (None, None, 0)


def fmt(ms, pct=True, digits=1):
    m, s, n = ms
    if m is None:
        return '–'
    k = 100 if pct else 1
    return f'{m * k:.{digits}f} ± {s * k:.{digits}f}' + ('' if n == len(SEEDS) else f' (n={n})')


def metric(res, set_name, key, iou='0.3'):
    return res[set_name]['by_iou'][iou]['overall']['metrics'][key]


def labels_per_photo(m):
    return (m['tier_A_precision'] or 0) * m['tier_A_shown'] / m['typed_photos'] + (m['tier_B_precision'] or 0) * m['tier_B_shown'] / m['typed_photos'] if m['typed_photos'] else None


def reference(path, *keys):
    f = ROOT / path
    if not f.exists():
        return None
    r = read_json(f)
    for k in keys:
        r = r.get(k) if isinstance(r, dict) else None
        if r is None:
            return None
    return r


def main():
    from common2 import digest
    acc = yaml.safe_load(ACCEPT.read_text(encoding='utf-8'))
    missing = [tag(d, c, s) for d, c in pipes() for s in SEEDS if not (PIPE / tag(d, c, s) / 'results.json').exists()]
    if missing:
        raise SystemExit(f'pipelines not scored yet: {missing}')
    # ---- choice on val_select only, locked before the T sets are read
    if SELECTION.exists():
        sel = read_json(SELECTION)
        pick = tuple(sel['chosen'].split('+'))
    else:
        pick, log = choose(acc['targets'])
        sel = dict(chosen='+'.join(pick), rule=__doc__.split('Pipeline choice')[1].split('Seed spread')[0].strip(), log=log,
                   locked_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'), acceptance_sha256=digest(ACCEPT))
        write_json(SELECTION, sel)
    print('chosen pipeline:', sel['chosen'], flush=True)
    res = {tag(d, c, s): read_json(PIPE / tag(d, c, s) / 'results.json') for d, c in pipes() for s in SEEDS}
    det_recipe, cls_recipe = chosen()
    out = dict(utc=datetime.now(timezone.utc).isoformat(timespec='seconds'), selection=sel, recipes=dict(detector=det_recipe, classifier=cls_recipe))
    # ---- detectors and classifiers alone
    out['detectors'] = {}
    for d in ARCHS:
        ev = [read_json(run_dir(d, det_recipe[d], s, 'C') / 'eval_val_select.json') for s in SEEDS]
        out['detectors'][d] = dict(mean_source_mAP50_95=mean_sd([e['mean_source_mAP50_95'] for e in ev]),
                                   mean_source_mAP50=mean_sd([e['mean_source_mAP50'] for e in ev]),
                                   per_source={src: mean_sd([e['per_source'][src]['mAP50_95'] for e in ev]) for src in ev[0]['per_source']},
                                   recall_by_size={k: mean_sd([e['recall_by_size_at_pooled_op'][k]['recall'] for e in ev]) for k in ('small', 'medium', 'large')},
                                   photos_at_box_cap=[e['photos_at_box_cap'] for e in ev])
    out['classifiers'] = {}
    for c in CLS:
        best = [read_json(ROOT / 'runs/selfie_v1' / f'bench_v1_cls_{c}_{cls_recipe[c]}_s{s}' / 'completed.json')['best'] for s in SEEDS]
        out['classifiers'][c] = {k: mean_sd([b[k] for b in best]) for k in best[0] if k.startswith('val_')}
    # ---- pipelines: seed mean +- SD per set
    keys = ('location_precision', 'location_recall', 'fp_per_photo', 'tier_A_precision', 'tier_A_shown', 'tier_B_precision',
            'tier_B_shown', 'coverage_A_or_B_on_found', 'ece_displayed', 'macro_f1_box_type')
    out['pipelines'] = {}
    for d, c in pipes():
        rs = [res[tag(d, c, s)] for s in SEEDS]
        e = {}
        for set_name in ('val_select', 'T1', 'T2'):
            ms = [r[set_name]['by_iou']['0.3']['overall']['metrics'] for r in rs]
            e[set_name] = {k: mean_sd([m[k] for m in ms]) for k in keys}
            e[set_name]['correct_labels_per_typed_photo'] = mean_sd([labels_per_photo(m) for m in ms])
            if set_name != 'val_select':
                e[set_name]['acceptance'] = [r[set_name]['by_iou']['0.3']['acceptance'] for r in rs]
        e['val_select_per_source'] = {src: {k: mean_sd([r['val_select']['by_iou']['0.3']['per_source'][src]['metrics'][k] for r in rs])
                                            for k in ('location_precision', 'location_recall', 'tier_A_precision', 'tier_B_precision', 'coverage_A_or_B_on_found')}
                                      for src in rs[0]['val_select']['by_iou']['0.3']['per_source']}
        e['T3'] = {v: Counter(r['T3'][v]['status'] for r in rs) for v in rs[0]['T3']}
        e['T4_auc'] = mean_sd([r['T4']['auc'] for r in rs])
        e['seconds_p95'] = mean_sd([r['seconds_det_plus_cls']['p95'] for r in rs])
        e['thresholds'] = [{risk: {t: g[f'tau_{t}'] for t in 'CAB'} for risk, g in read_json(PIPE / tag(d, c, s) / 'display_policy.json')['groups'].items()}
                           for s in SEEDS]
        out['pipelines']['+'.join((d, c))] = e
    # ---- chosen vs every other pipeline, paired bootstrap on each set (seed-pooled)
    out['paired_vs_chosen'] = {s: {'+'.join(p): v for p, v in paired_diff(s, pipes(), pick).items()} for s in ('val_select', 'T1', 'T2')}
    out['references'] = dict(
        hyb_d1_served=dict(T1=reference('reports/selfie_v1/final_evaluation/results.json', 'T1', 'by_iou', '0.3', 'overall', 'metrics'),
                           T2=reference('reports/selfie_v1/final_evaluation/results.json', 'T2', 'by_iou', '0.3', 'overall', 'metrics'),
                           T4_auc=reference('reports/selfie_v1/final_evaluation/results.json', 'T4', 'auc'),
                           source='reports/selfie_v1/final_evaluation/results.json (P11)'),
        legacy_normal=dict(T1=reference('reports/selfie_v1/baseline/baseline_results.json', 'normal', 'T1', 'by_iou', '0.3', 'overall', 'metrics'),
                           source='reports/selfie_v1/baseline/baseline_results.json (P05)'),
        legacy_demo=dict(T1=reference('reports/selfie_v1/baseline/baseline_results.json', 'demo', 'T1', 'by_iou', '0.3', 'overall', 'metrics'),
                         source='reports/selfie_v1/baseline/baseline_results.json (P05)'))
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / 'results.json', out)
    write_summary(out, acc)
    print('->', OUT / 'summary.md')


def pct1(v):
    return '–' if v is None else f'{v * 100:.1f}'


def ref_row(name, m):
    if not m:
        return f'| {name} | – | – | – | – | – | – |'
    lab = labels_per_photo(m)
    return (f"| {name} | {pct1(m['location_precision'])} | {pct1(m['location_recall'])} | {pct1(m['tier_A_precision'])} ({m['tier_A_shown']}) | "
            f"{pct1(m['tier_B_precision'])} ({m['tier_B_shown']}) | {pct1(m['coverage_A_or_B_on_found'])} | "
            f"{'–' if lab is None else f'{lab:.2f}'} |")


def write_summary(out, acc):
    sel = out['selection']
    L = ['# Benchmark bench_v1 — kết quả', '', f"Tạo lúc {out['utc']} (UTC). Recipe đã khóa: detector {out['recipes']['detector']}, "
         f"classifier {out['recipes']['classifier']}. Số liệu dạng trung bình ± độ lệch chuẩn qua 3 seed (42/43/44); "
         'pipeline chấm ở IoU 0,3 bằng `scripts/evaluation_v2/evaluate_pipeline.py`.', '',
         '## 1. Detector (val_select, evaluator chung)', '',
         '| Detector | mAP50-95 TB nguồn | mAP50 TB nguồn | acne04 | acnedet_author | detectdataskin2 | Recall nhỏ / vừa / lớn | Ảnh chạm 300 box |',
         '| --- | --- | --- | --- | --- | --- | --- | --- |']
    for d, e in out['detectors'].items():
        ps = e['per_source']
        L.append(f"| {NAME[d]} | {fmt(e['mean_source_mAP50_95'], False, 3)} | {fmt(e['mean_source_mAP50'], False, 3)} | "
                 + ' | '.join(fmt(ps[s], False, 3) if s in ps else '–' for s in ('acne04', 'acnedet_author', 'detectdataskin2'))
                 + f" | {' / '.join(fmt(e['recall_by_size'][k], True, 1) for k in ('small', 'medium', 'large'))} | {e['photos_at_box_cap']} |")
    L += ['', '## 2. Classifier (crop GT val_select)', '', '| Classifier | Macro-F1 TB nguồn | Macro-F1 gộp | acne04 | acnedet_author | detectdataskin2 |',
          '| --- | --- | --- | --- | --- | --- |']
    for c, e in out['classifiers'].items():
        L.append(f"| {NAME[c]} | {fmt(e['val_mean_source_macro_f1'], False, 3)} | {fmt(e['val_macro_f1'], False, 3)} | "
                 + ' | '.join(fmt(e.get(f'val_f1_{s}', (None, None, 0)), False, 3) for s in ('acne04', 'acnedet_author', 'detectdataskin2')) + ' |')
    head = ('| Pipeline | P vị trí | R vị trí | FP/ảnh | P tầng A (box) | P tầng B (box) | Coverage A+B | Nhãn đúng/ảnh có loại | ECE |\n'
            '| --- | --- | --- | --- | --- | --- | --- | --- | --- |')
    for set_name, title in (('val_select', '3. Pipeline trên val_select (dùng để chọn)'), ('T1', '5. T1 — ACNE-DET, nhãn bác sĩ'),
                            ('T2', '6. T2 — DetectDataSkin-2, nhãn chưa xác minh')):
        L += ['', f'## {title}', '', head]
        for p, e in out['pipelines'].items():
            m = e[set_name]
            name = ' + '.join(NAME[x] for x in p.split('+')) + (' **(chọn)**' if p == sel['chosen'] else '')
            L.append(f"| {name} | {fmt(m['location_precision'])} | {fmt(m['location_recall'])} | {fmt(m['fp_per_photo'], False, 2)} | "
                     f"{fmt(m['tier_A_precision'])} ({fmt(m['tier_A_shown'], False, 0)}) | {fmt(m['tier_B_precision'])} ({fmt(m['tier_B_shown'], False, 0)}) | "
                     f"{fmt(m['coverage_A_or_B_on_found'])} | {fmt(m['correct_labels_per_typed_photo'], False, 2)} | {fmt(m['ece_displayed'], False, 3)} |")
        if set_name != 'val_select':
            L += ['', 'Nghiệm thu theo `acceptance.yaml` (3 seed): ' + '; '.join(
                f"{' + '.join(NAME[x] for x in p.split('+'))}: " + ', '.join(
                    f"{k} {sum(a.get(k) == 'pass' for a in e[set_name]['acceptance'])}/3" for k in e[set_name]['acceptance'][0])
                for p, e in out['pipelines'].items())]
            ref = out['references']
            L += ['', f'Tham chiếu cùng evaluator ({set_name}, một lần chạy):', '',
                  '| Hệ thống | P vị trí | R vị trí | P tầng A (box) | P tầng B (box) | Coverage A+B | Nhãn đúng/ảnh |', '| --- | --- | --- | --- | --- | --- | --- |',
                  ref_row('hyb_d1 đang phục vụ (P11)', ref['hyb_d1_served'].get(set_name))]
            if set_name == 'T1':
                L += [ref_row('legacy thường (P05)', ref['legacy_normal']['T1']), ref_row('legacy demo (P05)', ref['legacy_demo']['T1'])]
        if set_name == 'val_select':
            L += ['', '## 4. Lựa chọn (chỉ dựa trên val_select, đã khóa)', '', f"Chọn: **{' + '.join(NAME[x] for x in sel['chosen'].split('+'))}**. "
                  f"{sel['log']['note']}.", '']
            for st in sel['log']['steps']:
                L.append(f"- Tiêu chí `{st['criterion']}`: dẫn đầu {st['leader']}; giữ lại (CI chênh lệch chứa 0) {st['kept']}; CI 95% so với dẫn đầu {st['diff_ci']}")
            L += ['', 'Không đạt mục tiêu precision trên val_select: ' + '; '.join(
                f"{p}: {v['fails'] or 'đạt'}" for p, v in sel['log']['stats'].items())]
    L += ['', '## 7. T3 (T1 mô phỏng điện thoại), T4 (SCIN), thời gian', '', '| Pipeline | T3: số biến thể đạt (pass/3 seed) | T4 AUC | Giây/ảnh p95 (detector + classifier) |', '| --- | --- | --- | --- |']
    for p, e in out['pipelines'].items():
        t3 = ', '.join(f"{v} {n.get('pass', 0)}/3" for v, n in e['T3'].items())
        L.append(f"| {' + '.join(NAME[x] for x in p.split('+'))} | {t3} | {fmt(e['T4_auc'], False, 3)} | {fmt(e['seconds_p95'], False, 2)} |")
    L += ['', '## 8. Chênh lệch so với pipeline đã chọn (bootstrap ghép cặp theo lineage group, gộp 3 seed, CI 95%)', '',
          'CI chứa 0 → chưa phân biệt rõ.', '']
    for s, v in out['paired_vs_chosen'].items():
        L.append(f'**{s}**')
        L += [f"- {p}: " + ', '.join(f"{k} [{x[0]:+.3f}, {x[1]:+.3f}]" if x else f'{k} –' for k, x in d.items()) for p, d in v.items()]
        L.append('')
    L += ['## Ghi chú', '', '- T1/T2/T3/T4 đã được xem ở các bước trước (P05–P11): là tập đánh giá phát triển, không phải test độc lập mới.',
          '- Ngưỡng hiển thị và calibration của mỗi pipeline chọn trên val_cal; không chỉnh gì trên val_select hay tập T.',
          '- Thời gian chỉ gồm detector + classifier trên GPU laptop; bước kiểm tra ảnh đầu vào dùng chung cho mọi pipeline.']
    (OUT / 'summary.md').write_text('\n'.join(L) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
