"""M5 step 2 (CPU): display policy of one pipeline (detector x classifier x seed) fitted on val_cal, then scored once
on val_select, T1, T2, T3 and T4 with the selfie_v1 evaluator (scripts/evaluation_v2/evaluate_pipeline.py).

Policy rule = select_display_policy.py (P08a/P08b, the rule of the served hyb_d1 policy), with val replaced by
val_cal (plan section 7: training and checkpoint choice never read val_cal; the pipeline choice reads val_select):
  - risk: input check + domain score (median crop distance of the boxes above the detector's val_select max-F1
    confidence, >= 3 boxes) <= domain_max = 95th percentile of the val_cal ACNE-DET/ACNE04 photo domain scores;
  - candidate boxes: score above the cache floor (pipe_cache.py); calibrators per risk group on val_cal boxes (IoU 0.3),
    thresholds on 5-fold out-of-fold probabilities by lineage group, every source with >= 10 photos in the group must
    meet its acceptance.yaml target (point value and 95 % bootstrap lower bound >= target - slack, >= 30 boxes
    shown); tier A/B off when no threshold does; nodule never at tier A when it is unmeasurable.
Nothing is tuned on val_select or the T sets. Per-lineage-group counts (IoU 0.3) are stored for the paired bootstrap
of pipe_report.py.
Writes runs/bench_v1/pipe/<tag>/{display_policy.json, val_cal_curves.json, results.json, counts.json}.
Usage: venv/Scripts/python.exe -u scripts/bench_v1/pipe_policy.py --tag rtdetr_convnext_s42
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[0] / 'phase1'))
sys.path.insert(0, str(HERE.parents[0] / 'phase2'))
sys.path.insert(0, str(HERE.parents[0] / 'evaluation_v2'))
from common_bench import BENCH_DATA, ROOT, read_json, write_json  # noqa: E402
from pipe_cache import PIPE  # noqa: E402

CLINICAL = ('acnedet_author', 'acne04')
ACCEPT = ROOT / 'configs/selfie_v1/acceptance.yaml'


def val_halves():
    """lineage group -> 'val_select' | 'val_cal' (datasets/selfie_v1/bench_v1/val_split.json)."""
    from build_splits import parse
    lineage = [json.loads(x) for x in (ROOT / 'datasets/selfie_v1/lineage.jsonl').read_text(encoding='utf-8').splitlines()]
    key = {(r['source'], Path(r['path']).stem): r['lineage_group_id'] for r in lineage}
    return {key[parse(n)[:2]]: h for n, h in read_json(BENCH_DATA / 'val_split.json')['split'].items()}


def load(tag, name):
    out = {}
    for line in (PIPE / tag / f'{name}.jsonl').read_text(encoding='utf-8').splitlines():
        r = json.loads(line)
        out.setdefault(r['key'], r)
    return out


def val_items():
    from evaluate_pipeline import eval_items
    half = val_halves()
    items = eval_items('val')
    missing = [it['path'] for it in items if it['lineage_group_id'] not in half]
    if missing:
        raise SystemExit(f'{len(missing)} val photos outside val_select/val_cal, e.g. {missing[:3]}')
    return [it for it in items if half[it['lineage_group_id']] == 'val_cal'], [it for it in items if half[it['lineage_group_id']] == 'val_select']


def fit_policy(tag, meta, cal_items, cache, acc):
    import select_display_policy as sdp
    from common2 import digest
    from display_policy import photo_risk
    from evaluate_pipeline import evaluate
    risk_cfg = dict(box_conf=meta['box_floor'], domain_conf=meta['detector_val_select_conf'], min_boxes=3, domain_max=None)
    doms = [photo_risk(cache[it['path']], dict(risk_cfg, domain_max=np.inf))[1] for it in cal_items if it['source'] in CLINICAL]
    risk_cfg['domain_max'] = float(np.percentile([d for d in doms if d is not None], 95))
    sdp.RISK = risk_cfg  # training_rows reads the module's candidate-box floor
    policy = dict(version=f'bench_v1-{tag}-policy-1', detector_path=meta['detector'], detector_sha256=meta['detector_sha256'],
                  classifier_path=meta['classifier'], classifier_sha256=meta['classifier_sha256'], domain_stats=meta['domain_stats'],
                  temperature=meta['temperature'], classes=meta['classes'], risk=risk_cfg, groups={})
    by_risk = defaultdict(list)
    for it in cal_items:
        by_risk[photo_risk(cache[it['path']], risk_cfg)[0]].append(it)
    selection, curves = {}, []
    for risk in ('low', 'high'):
        items = by_risk[risk]
        rows = sdp.training_rows(items, cache, {}, policy)
        nodule_gt = sum(1 for it in items if it['typed'] for b in it['boxes'] if b['label'] == 'nodule')
        policy['groups'][risk] = dict(cal=sdp.fit_cals(rows), tau_A=None, tau_B=None, tau_C=None,
                                      no_type_A=['nodule'] if nodule_gt < sdp.NODULE_MIN_GT else [])
        if not items:
            selection[risk] = dict(photos=0, C_status='off')
            continue
        qmap = defaultdict(list)
        for r, qq in zip(rows, sdp.oof_q(rows)):
            qmap[r['path']].append(qq)
        selection[risk] = sdp.choose(items, cache, policy, risk, qmap, acc, curves)
        selection[risk].update(photos=len(items), boxes=len(rows), nodule_gt=nodule_gt)
        g = policy['groups'][risk]
        if g['tau_A'] is not None and 'nodule' not in g['no_type_A']:
            rep = evaluate(items, sdp.preds_with(items, cache, policy, qmap), (0.3,), 0)['by_iou']['0.3']['overall']['metrics']
            n = rep['per_type']['nodule']['shown_A']
            selection[risk]['nodule_shown_A'] = n
            if n < sdp.MIN_SUPPORT:
                g['no_type_A'].append('nodule')
                selection[risk]['nodule_fallback'] = 'nodule_unmeasurable'
        print(tag, risk, {k: selection[risk].get(f'{k}_status') for k in 'CAB'}, {k: g[f'tau_{k}'] for k in 'CAB'}, flush=True)
    policy['selection'] = dict(rule=__doc__.split('Policy rule')[1].split('Nothing is tuned')[0].strip(), per_risk=selection,
                               val_cal_photos=len(cal_items), acceptance_sha256=digest(ACCEPT))
    return policy, curves


def group_counts(items, preds):
    """IoU 0.3 counts per lineage group (+ its source) for the paired bootstrap."""
    from evaluate_pipeline import photo_counts
    out = {}
    for it in items:
        e = out.setdefault(it['lineage_group_id'], dict(source=it['source'], counts=Counter()))
        e['counts'].update(photo_counts(it, preds[it['path']]['boxes'], 0.3))
    return {g: dict(source=e['source'], counts=dict(e['counts'])) for g, e in out.items()}


def scored(items, cache, policy, resamples, target=None):
    from display_policy import apply_policy
    from evaluate_pipeline import evaluate
    preds, risks = {}, Counter()
    for it in items:
        d = apply_policy(cache[it['path']], policy)
        preds[it['path']] = dict(path=it['path'], status='ok', warnings=d['risk_reasons'], boxes=d['boxes'])
        risks[(it['source'], d['risk'])] += 1
    rep = evaluate(items, preds, (0.3, 0.5), resamples, target=target)
    rep['risk_by_source'] = {f'{s}:{r}': n for (s, r), n in sorted(risks.items())}
    return rep, preds


def main():
    from common2 import digest
    from display_policy import apply_policy
    from evaluate_pipeline import case_auc, eval_items
    from t3_degrade import VARIANTS, degrade_boxes
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--tag', required=True)
    a = p.parse_args()
    out = PIPE / a.tag
    if (out / 'results.json').exists():
        print('already scored:', out)
        return
    acc = yaml.safe_load(ACCEPT.read_text(encoding='utf-8'))
    R = acc['bootstrap']['resamples']
    meta = read_json(out / 'meta.json')
    cal_items, sel_items = val_items()
    val_cache = load(a.tag, 'val')
    policy, curves = fit_policy(a.tag, meta, cal_items, val_cache, acc)
    write_json(out / 'display_policy.json', policy)
    write_json(out / 'val_cal_curves.json', curves)
    res = dict(tag=a.tag, policy_sha256=digest(out / 'display_policy.json'), meta=meta)
    counts = {}
    res['val_cal_in_sample'], _ = scored(cal_items, val_cache, policy, 0)
    res['val_select'], preds = scored(sel_items, val_cache, policy, R)
    counts['val_select'] = group_counts(sel_items, preds)
    t1 = eval_items('T1')
    for name, items in (('T1', t1), ('T2', eval_items('T2'))):
        cache = load(a.tag, name)
        res[name], preds = scored(items, cache, policy, R, target=acc['targets'][name])
        counts[name] = group_counts(items, preds)
    t1m = res['T1']['by_iou']['0.3']['overall']['metrics']
    t3_cache = load(a.tag, 'T3')
    res['T3'] = {}
    for v in VARIANTS:
        its = [dict(it, path=f"{it['path']}#{v}", boxes=degrade_boxes(it['boxes'], v, it['width'], it['height'])) for it in t1]
        rep, _ = scored(its, t3_cache, policy, 200)
        m = rep['by_iou']['0.3']['overall']['metrics']
        drop = {t: None if t1m[f'tier_{t}_precision'] is None or m[f'tier_{t}_precision'] is None
                else t1m[f'tier_{t}_precision'] - m[f'tier_{t}_precision'] for t in 'AB'}
        st = 'not_shown' if all(x is None for x in drop.values()) else (
            'pass' if all(x is None or x <= acc['targets']['T3']['max_tier_precision_drop'] for x in drop.values()) else 'fail')
        res['T3'][v] = dict(metrics={k: m[k] for k in ('tier_A_precision', 'tier_A_shown', 'tier_B_precision', 'tier_B_shown',
                                                       'location_precision', 'location_recall', 'coverage_A_or_B_on_found')},
                            drop=drop, status=st)
    soft, label = defaultdict(float), {}
    for r in load(a.tag, 'T4').values():
        d = apply_policy(r, policy)
        label[r['case_id']] = r['acne']
        soft[r['case_id']] = max(soft[r['case_id']], sum(b['q_lesion'] for b in d['boxes']))
    cases = sorted(label)
    t4 = case_auc([soft[c] for c in cases], [label[c] for c in cases], resamples=R, min_per_side=acc['targets']['T4']['min_cases_per_side'])
    t4['acceptance'] = t4['status'] if t4['status'] == 'inconclusive' else 'pass' if t4['auc'] >= acc['targets']['T4']['auc_min'] else 'fail'
    res['T4'] = t4
    secs = [r['seconds_det'] + r['seconds_cls'] for s in ('T1', 'T2', 'T4') for r in load(a.tag, s).values()]
    res['seconds_det_plus_cls'] = dict(n=len(secs), p50=float(np.percentile(secs, 50)), p95=float(np.percentile(secs, 95)),
                                       note='detector + this classifier only; the input check is shared by every pipeline')
    write_json(out / 'counts.json', counts)
    write_json(out / 'results.json', res)
    m = res['val_select']['by_iou']['0.3']['overall']['metrics']
    print(a.tag, 'val_select: P loc', m['location_precision'], 'R loc', m['location_recall'], 'A', m['tier_A_precision'], m['tier_A_shown'],
          'B', m['tier_B_precision'], m['tier_B_shown'], flush=True)


if __name__ == '__main__':
    main()
