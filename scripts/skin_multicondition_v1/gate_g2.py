"""G2 (pilot) gate for a harness detector. Self-check, not an independent review.

python -m scripts.skin_multicondition_v1.gate_g2 --model frcnn_v2 --run-id <completed pilot run>
Writes reports/skin_multicondition_v1/gates/G2_<model>.json with PASS or NEEDS_FIX and evidence.
"""
import argparse

from .common import DATA, CONFIG, REPORT, RUNS, LABELS, now, sha, read_json, read_jsonl, code_snapshot

VRAM_LIMIT_GB=7.5  # RTX 5050 Laptop 8 GB; leave headroom for display/driver


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True)
    p.add_argument('--run-id',required=True)
    a=p.parse_args()
    run=RUNS/a.run_id
    m=read_json(run/'run_manifest.json')
    recipe=CONFIG/'detectors'/f'{a.model}.yaml'
    records=read_jsonl(run/'val_predictions.jsonl')
    val=read_json(DATA/'coco/val.json')
    batches=read_jsonl(run/'train_batches.jsonl')
    ev=m.get('resume_evidence',{})
    peak=max(t['peak_reserved_gb'] for t in m['timings'])
    classes={p['class_id'] for r in records for p in r['predictions']}
    checks={
        'status_complete':m['status']=='COMPLETE',
        'model_matches':m['model']==a.model and m['mode']=='pilot',
        'recipe_unchanged_since_run':m['recipe_sha256']==sha(recipe),
        'dataset_unchanged':m['manifest_sha256']==sha(DATA/'manifest.jsonl')==read_json(REPORT/'gates/G1.json')['manifest_sha256'],
        'two_epochs_two_processes':m.get('actual_epochs')==2 and len(m['resume_history'])==1,
        'all_logged_losses_finite':bool(batches) and all(b.get('status')!='non_finite' for b in batches),
        'resume_restored_state':ev.get('start_epoch_zero_based')==1 and ev.get('optimizer_state_entries',0)>0
                                and ev.get('scheduler_last_epoch')==ev.get('optimizer_steps') and ev.get('live_model_restored') is True,
        'reload_check':m['reload_check']['passed'],
        'val_records_complete':sorted(r['image_id'] for r in records)==sorted(i['id'] for i in val['images']),
        'canonical_classes_only':classes<=set(range(8)) and all(p['label']==LABELS[p['class_id']] for r in records for p in r['predictions']),
        'cap_500_respected':m['max_predictions_per_image']<=500,
        'vram_within_limit':peak<=VRAM_LIMIT_GB,
        'latency_measured':'model_only_ms' in m.get('latency',{}),
        'fp32_eval_no_tf32':m.get('numerics',{}).get('cudnn_allow_tf32') is False and m['numerics'].get('matmul_allow_tf32') is False,
        'pretrained_load_recorded':m.get('provenance') is not None and ('load_report' not in m['provenance'] or m['provenance']['load_report'] is not None),
    }
    status='PASS' if all(checks.values()) else 'NEEDS_FIX'
    out=dict(at=now(),status=status,review_type='self_check_not_independent',model=a.model,run_id=a.run_id,
             recipe_file=str(recipe.name),recipe_sha256=sha(recipe),checks=checks,
             evidence=dict(peak_reserved_gb=peak,resume_evidence=ev,reload_check=m['reload_check'],
                           val_AP_primary_pilot_only=m['val_metrics']['AP_primary'],classes_predicted=sorted(classes),
                           rejected_predictions=m['rejected_predictions'],max_predictions_per_image=m['max_predictions_per_image'],
                           val_input_shapes=m['val_input_shapes'],eta=m.get('eta'),latency=m.get('latency'),
                           failed_attempts=[r for r in m.get('exceptions',[])]),
             code_snapshot_sha256=code_snapshot()['sha256'],
             note='Pilot AP is a pipeline check only; it does not rank architectures.')
    from .common import write_json
    write_json(REPORT/'gates'/f'G2_{a.model}.json',out)
    print(status,{k:v for k,v in checks.items() if not v})


if __name__=='__main__':
    main()
