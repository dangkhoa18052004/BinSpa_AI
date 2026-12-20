"""D-04 simulated schedule (NB1 schedule.generate unchanged, same budget); D-05 old vs new coverage/exposure, transitions by annotation ID, criteria."""
from collections import Counter, defaultdict
import numpy as np
from .common import *
from .coverage import train_index, per_annotation, summarize
from scripts.nb1_parent_context_v1.schedule import generate


def main():
    protected_check()
    assert sha(CD/'pool_manifest.jsonl') == read_json(RD/'design_lock.json')['pool_sha256']
    task('D-04', 'IN_PROGRESS', 'schedule')
    with session('D-04_05_schedule_compare'):
        pool = read_jsonl(CD/'pool_manifest.jsonl')
        order, repairs, count = generate(pool)
        again, _, _ = generate(pool)
        assert order == again, 'schedule not deterministic'
        assert len(order) == 45600 and all(v == 760 for v in Counter(o['epoch'] for o in order).values())
        assert all(Counter(o['parent_id'] for o in order if o['epoch'] == e) == Counter({p: 4 for p in {o['parent_id'] for o in order}}) for e in range(1, 61))
        assert sum(o['slot'] == 0 for o in order) == 11400 and len(order)//8 == 5700
        same_parent_mb = sum(order[i]['parent_id'] == order[i+1]['parent_id'] for i in range(0, len(order), 2))
        jsonl(CD/'sample_order.jsonl', order)
        write_json(RD/'schedule_summary.json', dict(at=now(), order_sha256=sha(CD/'sample_order.jsonl'), pool_sha256=sha(CD/'pool_manifest.jsonl'), inputs=len(order), updates=len(order)//8,
                                                     microbatch=2, accumulation=4, epochs=60, parents=190, same_parent_microbatches=same_parent_mb, collision_repairs=repairs, deterministic=True,
                                                     generator='scripts.nb1_parent_context_v1.schedule.generate (unchanged)', every_tile_used=all(count[r['id']] > 0 for r in pool if r['kind'] == 'tile')))
        task('D-04', 'DONE', f"configs/{VERSION}/sample_order.jsonl (45,600 inputs, 5,700 updates, deterministic, same-parent microbatches {same_parent_mb})")
        task('D-05', 'IN_PROGRESS', 'compare')
        tr, ims, anns, groups = train_index()
        old_pool, old_order = read_jsonl(OLD_POOL), read_jsonl(OLD_ORDER)
        po = per_annotation(old_pool, old_order, ims, anns, groups)
        pn = per_annotation(pool, order, ims, anns, groups)
        ro, so = summarize(po, old_pool, old_order)
        rn, sn = summarize(pn, pool, order)
        comp = []
        for a, b in zip(ro, rn):
            row = dict(label=a['label'])
            for k in a:
                if k != 'label':
                    row[f'old_{k}'] = a[k]
                    row[f'new_{k}'] = b[k]
            comp.append(row)
        write_csv(RD/'COVERAGE_COMPARISON.csv', comp, list(comp[0]))
        oldr = {int(r['annotation_id']): r for r in __import__('csv').DictReader(open(RD/'old_GT_coverage.csv', encoding='utf8'))}
        pgc = read_json(RD/'candidates_per_GT.json')['valid_intact_candidates_per_GT']
        new_src = defaultdict(set)
        rows_new = {r['id']: r for r in pool}
        for o in order:
            r = rows_new[o['view_id']]
            if o['slot'] > 0 and r['kind'] == 'tile':
                for x in r['annotations']:
                    new_src[x['annotation_id']].add(r.get('origin', 'P0_grid'))
        tr_rows = []
        for i in sorted(anns):
            o, n = po[i], pn[i]
            t = {(True, True): 'kept_context', (False, True): 'added_context', (True, False): 'lost_context', (False, False): 'full_only_both'}[(o['seen_in_context'], n['seen_in_context'])]
            tr_rows.append(dict(annotation_id=i, label=o['label'], parent_id=o['parent_id'], group_id=o['group_id'], size_bin_full1280=o['size_bin_full1280'],
                                long_side_src_px=round(o['long_side_src_px'], 2), long_side_tile_view_px=round(o['long_side_tile_view_px'], 2), long_side_full_view_px=round(o['long_side_full_view_px'], 2),
                                transition=t, old_reason=oldr[i]['reason'], old_context_exposures=o['context_exposures'], new_context_exposures=n['context_exposures'],
                                old_intact_exposures=o['context_intact_exposures'], new_intact_exposures=n['context_intact_exposures'], old_distinct_tiles=o['distinct_tiles_used'], new_distinct_tiles=n['distinct_tiles_used'],
                                new_context_sources=';'.join(sorted(new_src[i])), valid_intact_candidate_windows=pgc[str(i)], old_full_exposures=o['full_exposures'], new_full_exposures=n['full_exposures'],
                                old_fallback_exposures=o['fallback_context_exposures'], new_fallback_exposures=n['fallback_context_exposures']))
        write_csv(RD/'GT_COVERAGE_TRANSITIONS.csv', tr_rows, list(tr_rows[0]))
        trans = {lab: dict(Counter(r['transition'] for r in tr_rows if (r['size_bin_full1280'] == 'lt8px' if lab == 'tiny_all' else r['label'] == lab))) for lab in LABELS+['tiny_all']}
        still = Counter(f"{r['label']}|{'zero_valid_window' if r['valid_intact_candidate_windows'] == 0 else 'cap_or_priority'}" for r in tr_rows if r['transition'] == 'full_only_both')
        # criteria (pre-declared in design_rules.json)
        g = lambda rows, lab, k: next(r for r in rows if r['label'] == lab)[k]
        clip_old = so['clipped_GT_instances_in_tiles']/sum(len(r['annotations']) for r in old_pool if r['kind'] == 'tile')
        clip_new = sn['clipped_GT_instances_in_tiles']/sum(len(r['annotations']) for r in pool if r['kind'] == 'tile')
        lost = [r for r in tr_rows if r['transition'] == 'lost_context']
        crit = dict(
            protected_increase=dict(nodule=(g(ro, 'nodule', 'context_unique'), g(rn, 'nodule', 'context_unique')), hypertrophic=(g(ro, 'hypertrophic_scar', 'context_unique'), g(rn, 'hypertrophic_scar', 'context_unique')),
                                    pass_=g(rn, 'nodule', 'context_unique') > g(ro, 'nodule', 'context_unique') and g(rn, 'hypertrophic_scar', 'context_unique') > g(ro, 'hypertrophic_scar', 'context_unique')),
            no_loss=dict(lost_context_GT=len(lost), by_class=dict(Counter(r['label'] for r in lost)), tiny_lost=sum(r['size_bin_full1280'] == 'lt8px' for r in lost), pass_=not lost),
            labels=dict(clipped_fraction_old=clip_old, clipped_fraction_new=clip_new, pass_=clip_new <= 1.25*clip_old),
            concentration={lab: dict(old=g(ro, lab, 'top10_parent_share'), new=g(rn, lab, 'top10_parent_share'), pass_=g(rn, lab, 'top10_parent_share') <= g(ro, lab, 'top10_parent_share')+.10) for lab in ['nodule', 'hypertrophic_scar']},
            repetition=dict(min_tile_use_old=so['tile_use']['min'], min_tile_use_new=sn['tile_use']['min'], max_tile_use_old=so['tile_use']['max'], max_tile_use_new=sn['tile_use']['max'],
                            fallback_parents_old=len(so['parents_full_fallback']), fallback_parents_new=len(sn['parents_full_fallback']),
                            pass_=sn['tile_use']['min'] >= 9 and len(sn['parents_full_fallback']) <= len(so['parents_full_fallback'])))
        tradeoffs = []
        for lab in LABELS+['tiny_all']:
            a, b = next(r for r in ro if r['label'] == lab), next(r for r in rn if r['label'] == lab)
            if b['exposures_per_seen_GT_median'] is not None and a['exposures_per_seen_GT_median'] and b['exposures_per_seen_GT_median'] < a['exposures_per_seen_GT_median']:
                tradeoffs.append(f"{lab}: median context exposures per seen GT {a['exposures_per_seen_GT_median']:.0f} -> {b['exposures_per_seen_GT_median']:.0f} (fixed 34,200 context slots shared by more GT/tiles)")
            if b['context_exposures'] < a['context_exposures']:
                tradeoffs.append(f"{lab}: total context exposures {a['context_exposures']} -> {b['context_exposures']}")
        allpass = all(c['pass_'] for c in [crit['protected_increase'], crit['no_loss'], crit['labels'], crit['repetition']]) and all(v['pass_'] for v in crit['concentration'].values())
        status = 'NO_FEASIBLE_IMPROVEMENT' if not crit['protected_increase']['pass_'] else 'DATA_DESIGN_PROMISING' if allpass and not tradeoffs else 'DATA_DESIGN_TRADEOFF'
        write_json(RD/'comparison.json', dict(at=now(), status=status, criteria=crit, tradeoffs=tradeoffs, transitions_by_class=trans, still_full_only=dict(still),
                                              structure=dict(old=so, new=sn), per_class=dict(old=ro, new=rn),
                                              note='Exposure trade-offs reported even when every pre-declared criterion passes; status rule: PROMISING only without listed trade-offs'))
    task('D-05', 'DONE', f"COVERAGE_COMPARISON.csv, GT_COVERAGE_TRANSITIONS.csv, comparison.json ({status})")
    print(status, crit, flush=True)
    for a, b in zip(ro, rn):
        print(a['label'].ljust(18), a['context_unique'], '->', b['context_unique'], '/', a['GT'], '| med exp', a['exposures_per_seen_GT_median'], '->', b['exposures_per_seen_GT_median'], '| top10', round(a['top10_parent_share'], 3), '->', round(b['top10_parent_share'], 3), flush=True)
    print(sn, flush=True)
    for t in tradeoffs:
        print('TRADEOFF', t)


if __name__ == '__main__':
    main()
