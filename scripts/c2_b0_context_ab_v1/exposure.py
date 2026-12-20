"""Realised exposure per run from the consumed sample order (sample_order.jsonl = stems actually batched), CPU only.
Per class: GT, intact/partial context coverage, total context exposure, per-GT median/p10/p90, share of GT never seen in context,
top-10 parent share, shift views drawn; compared with the analytic 30-epoch expectation of pool_design_stats_by_class.csv.
  python -m scripts.c2_b0_context_ab_v1.exposure"""
import csv
from collections import Counter, defaultdict
import numpy as np
from .common import *


def main():
    with session('cpu', 'exposure'):
        st = read_json(UF/'runner_state.json')
        train = read_json(TRAIN)
        gt_cls = {a['id']: a['category_id']-1 for a in train['annotations']}
        gt_img = {a['id']: a['image_id'] for a in train['annotations']}
        exp_rows = {(r['arm'], r['label']): r for r in csv.DictReader(open(ROOT/'reports/c2_post_lineage_development_v1/pool_design_stats_by_class.csv', encoding='utf-8'))
                    if r['budget'].startswith('30')}
        rows, per_run = [], {}
        for cell in ORDER:
            rd = UF/'train'/st['cells'][cell]['run']
            man = {r['id']: r for r in read_jsonl(UF/'data'/cell[0]/'manifest.jsonl')}
            orders = read_jsonl(rd/'sample_order.jsonl')
            orders = {o['epoch']: o for o in orders}   # last write per epoch (a resumed epoch would overwrite)
            assert sorted(orders) == list(range(1, 31))
            ctx, ctx_partial, full = Counter(), Counter(), Counter()
            draws = Counter()
            shift_seen = set()
            parent_exp = defaultdict(Counter)
            for e, o in orders.items():
                for s in o['stems']:
                    r = man[s]
                    draws[r['kind'] if not s.startswith('shift_') else 'shift'] += 1
                    if s.startswith('shift_'):
                        shift_seen.add(s)
                    for a in r['annotations']:
                        if r['kind'] == 'full':
                            full[a['annotation_id']] += 1
                        else:
                            ctx[a['annotation_id']] += 1
                            if a['retained_fraction'] < 1:
                                ctx_partial[a['annotation_id']] += 1
                            parent_exp[gt_cls[a['annotation_id']]][r['parent_image_id']] += 1
            # intact coverage in the pool (any tile containing the GT fully)
            intact_pool, partial_pool = defaultdict(set), defaultdict(set)
            for r in man.values():
                if r['kind'] == 'tile':
                    for a in r['annotations']:
                        (intact_pool if a['retained_fraction'] >= 1 else partial_pool)[gt_cls[a['annotation_id']]].add(a['annotation_id'])
            run_sum = dict(cell=cell, draws=dict(draws), shift_views_drawn_distinct=len(shift_seen), shift_views_in_pool=sum(s.startswith('shift_') for s in man))
            per_run[cell] = run_sum
            for k in range(8):
                ids = [a for a, c in gt_cls.items() if c == k]
                v = np.array([ctx[a] for a in ids], dtype=float)
                pe = parent_exp[k]
                tot = sum(pe.values())
                top10 = sum(x for _, x in pe.most_common(10))/tot if tot else None
                ex = exp_rows.get((cell[0], LABELS[k]), {})
                rows.append(dict(cell=cell, arm=cell[0], seed=int(cell[1:]), label=LABELS[k], GT=len(ids),
                                 intact_tile_coverage_pool=len(intact_pool[k]), partial_only_pool=len(partial_pool[k]-intact_pool[k]),
                                 GT_with_context_exposure=int((v > 0).sum()), GT_never_in_context=int((v == 0).sum()), share_GT_never_in_context=float((v == 0).mean()),
                                 context_exposure_total=int(v.sum()), context_exposure_partial=int(sum(ctx_partial[a] for a in ids)),
                                 full_exposure_total=int(sum(full[a] for a in ids)),
                                 exposure_per_GT_median=float(np.median(v)), exposure_per_GT_p10=float(np.percentile(v, 10)), exposure_per_GT_p90=float(np.percentile(v, 90)),
                                 top10_parent_share=top10, expected_context_exposure_total=float(ex['context_exposure_total']) if ex else None,
                                 expected_share_zero=float(ex['share_GT_zero_context']) if ex else None,
                                 expected_top10_parent_share=float(ex['top10_parent_share_of_context_exposure']) if ex else None))
        write_csv(RF/'actual_exposure_summary.csv', rows)
        write_json(RF/'actual_exposure_runs.json', dict(at=now(), runs=per_run,
                                                         note='realised = stems actually consumed by the trainer (preprocess_batch log); expected = analytic sampler expectation (c2_post_lineage_development_v1, 30 epochs)'))
        print(json.dumps(per_run, indent=1)[:1500])


if __name__ == '__main__':
    main()
