"""P15: choose the main detector from the finalists' three seeds (locked rule in benchmark_lock.json).

python -m scripts.skin_multicondition_v1.select_detector
Winner = highest three-seed mean val AP_primary. If the gap is <= tie_absolute_AP (0.01) the pair is treated as
near-equal: higher worst-group AP (mean over seeds per group, then min over groups) wins, then lower latency p95.
Deploy checkpoint = best validation seed of the selected architecture. Val only; test is never read.
"""
import argparse
import csv
import statistics as st

from .common import DATA, REPORT, GROUPS, now, sha, read_json, write_json
from .compare_detectors import analyse


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    lock=read_json(REPORT/'gates/benchmark_lock.json')
    rule=lock['selection']
    comp=read_json(REPORT/'detector_val_comparison.json')
    coco=read_json(DATA/'coco/val.json')
    rows={}
    for name in ('detector_runs.csv','detector_finalist_runs.csv'):
        with (REPORT/name).open(encoding='utf-8') as fh:
            rows.update({r['run_id']:r for r in csv.DictReader(fh)})
    archs=[]
    for f in comp['finalists']:
        seeds=[r for r in rows.values() if r['model']==f['model'] and r['recipe']==f['recipe']
               and int(r['seed']) in [lock['budget']['search_seed'],*lock['budget']['finalist_seeds']]]
        if len(seeds)!=3 or any(r['status']!='COMPLETE' for r in seeds):
            raise RuntimeError(f"{f['model']}: need three COMPLETE seeds, got {[(r['seed'],r['status']) for r in seeds]}")
        runs=sorted((analyse(coco,r) for r in seeds),key=lambda r:r['seed'])
        aps=[r['AP_primary'] for r in runs]
        group_mean={g:st.mean(r['groups'][g]['AP50_95'] for r in runs) for g in GROUPS}
        per_class_mean={k:st.mean(r['per_class'][k]['AP50_95'] for r in runs) for k in runs[0]['per_class']}
        best=max(runs,key=lambda r:r['AP_primary'])
        lat=[r['latency_p95_ms']['end_to_end'] for r in runs if r['latency_p95_ms']['end_to_end']]
        archs.append(dict(model=f['model'],recipe=f['recipe'],seeds=[dict(seed=r['seed'],run_id=r['run_id'],AP_primary=r['AP_primary'],
                          AP50=r['AP50'],best_epoch=r['best_epoch'],actual_epochs=r['actual_epochs'],stopped=r['stopped'],
                          groups={g:r['groups'][g]['AP50_95'] for g in GROUPS},coverage_flags=r['coverage_flags']) for r in runs],
                          AP_mean=st.mean(aps),AP_std=st.stdev(aps),AP_min=min(aps),AP_max=max(aps),
                          AP50_mean=st.mean(r['AP50'] for r in runs),group_AP_mean=group_mean,
                          worst_group=min(group_mean,key=group_mean.get),worst_group_AP=min(group_mean.values()),
                          per_class_AP_mean=per_class_mean,latency_p95_end_to_end_ms=st.mean(lat) if lat else None,
                          deploy_candidate=dict(seed=best['seed'],run_id=best['run_id'],AP_primary=best['AP_primary'],
                                                predictions=best['predictions'],predictions_sha256=best['predictions_sha256'])))
    archs.sort(key=lambda a:-a['AP_mean'])
    a,b=archs
    gap=a['AP_mean']-b['AP_mean']
    trail=[f"mean AP gap {gap:.4f} ({a['model']} {a['AP_mean']:.4f} vs {b['model']} {b['AP_mean']:.4f})"]
    if gap>rule['tie_absolute_AP']:
        winner,decided_by=a,'three_seed_mean_AP'
    else:
        trail.append(f"gap <= {rule['tie_absolute_AP']}: near-equal under the practical rule (not a statistical claim)")
        wa,wb=a['worst_group_AP'],b['worst_group_AP']
        trail.append(f"worst-group AP {a['model']} {wa:.4f} ({a['worst_group']}) vs {b['model']} {wb:.4f} ({b['worst_group']})")
        if wa!=wb:
            winner,decided_by=(a if wa>wb else b),'highest_worst_group_AP'
        else:
            la,lb=a['latency_p95_end_to_end_ms'],b['latency_p95_end_to_end_ms']
            if la is None or lb is None:
                raise RuntimeError('latency tie-breaker needed but latency missing; measure before deciding')
            winner,decided_by=(a if la<=lb else b),'lowest_latency_p95'
    # Paired seed view (same seed index), descriptive only.
    paired=[sa['AP_primary']-sb['AP_primary'] for sa,sb in zip(a['seeds'],b['seeds'])]
    out=dict(task='P15',at=now(),split='val',test_read=False,lock_sha256=sha(REPORT/'gates/benchmark_lock.json'),
             rule={k:rule[k] for k in ('winner','tie_absolute_AP','tie_breakers','deploy_checkpoint')},
             architectures=archs,winner=dict(model=winner['model'],recipe=winner['recipe'],decided_by=decided_by,
                                             deploy_run_id=winner['deploy_candidate']['run_id'],deploy_seed=winner['deploy_candidate']['seed'],
                                             deploy_val_AP_primary=winner['deploy_candidate']['AP_primary']),
             decision_trail=trail,
             uncertainty=dict(seeds_per_architecture=3,val_images=len(coco['images']),
                              paired_seed_AP_differences=paired,
                              note='3 seeds and 40 val images; the ranking is a practical choice, not a statistically established difference. '
                                   'Deploy checkpoint is the best val seed, so its val AP is optimistically biased.'))
    write_json(REPORT/'detector_selection.json',out)
    for x in archs:
        print(f"{x['model']:9s} mean {x['AP_mean']:.4f} ± {x['AP_std']:.4f} groups "
              +' '.join(f"{g}={v:.4f}" for g,v in x['group_AP_mean'].items())+f" best seed {x['deploy_candidate']['seed']}")
    print('\n'.join(trail)); print('winner',out['winner'])


if __name__=='__main__':
    main()
