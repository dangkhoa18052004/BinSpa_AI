"""Post-analysis assembly (written after the lock; reads outputs only, changes no metric): decision.json, evidence_inventory.json, protected check.
  python -m scripts.c2_operating_point_audit_v1.finalize"""
import csv
import subprocess
from .common import *


def main():
    with session('finalize'):
        lock = read_json(LOCK)
        rep = read_json(RF/'reference_reproduction.json')
        hyp = read_json(RF/'hyp_status.json')
        chk = read_json(RF/'ft2_box_transition_checks.json')
        # protected: every locked input + user-modified files unchanged
        changed_inputs = [f for f, h in lock['inputs'].items() if sha(ROOT/f) != h]
        changed_user = [f for f, h in lock['user_modified_files'].items() if sha(ROOT/f) != h]
        raw_now = {}
        for name, d in [('B0', B0_RAW), ('FT2', FT2_RAW)]+[(c, AB/'raw'/c) for c in CELLS]:
            raw_now[name] = digest({p.name: sha(p) for p in sorted(d.glob('*.npz'))})
        changed_raw = [k for k in raw_now if raw_now[k] != lock['raw_cache_digests'][k]]
        code_changed_after_lock = [f for f, h in lock['code'].items() if sha(ROOT/f) != h]
        code_added_after_lock = [rel(p) for p in CODE.glob('*.py') if rel(p) not in lock['code']]
        git = subprocess.run(['git', 'status', '--porcelain'], cwd=ROOT, capture_output=True, text=True).stdout.splitlines()
        tracked_mod = sorted(l[3:] for l in git if l[:2].strip() and not l.startswith('??'))
        protected = dict(at=now(), locked_inputs_changed=changed_inputs, user_modified_changed=changed_user, raw_caches_changed=changed_raw,
                         git_tracked_modified=tracked_mod, git_tracked_modified_equals_user_set=sorted(tracked_mod) == sorted(USER_MODIFIED),
                         status='UNCHANGED' if not (changed_inputs or changed_user or changed_raw) and sorted(tracked_mod) == sorted(USER_MODIFIED) else 'CHANGED')
        write_json(RF/'protected_check_final.json', protected)
        # FT2 decomposition summary (seed means, S0)
        dec = list(csv.DictReader(open(RF/'threshold_prediction_decomposition.csv', encoding='utf-8')))
        ft2 = {}
        for arm in ARMS:
            for k in FT2_CLASSES+[4, 7]:
                r = next(x for x in dec if x['system'] == f'C2-{arm}_mean' and x['subset'] == 'S0' and x['metric'] == f'TP_{LABELS[k]}')
                ft2[f'{arm}|{LABELS[k]}'] = {kk: float(r[kk]) for kk in ('total', 'prediction_at_T0', 'threshold_at_P0', 'interaction', 'prediction_at_T1', 'threshold_at_P1')} | dict(driver=r['driver'])
        cpu = sum(r['seconds'] or 0 for r in read_json(RF/'cpu_sessions.json'))
        verdict = 'INSUFFICIENT_EVIDENCE' if hyp.get('status') != 'COMPLETE' or rep['status'] != 'PASS' else hyp['verdict']
        decision = dict(at=now(), round=VERSION, verdict=verdict, criterion='criterion_HYP_SIGNAL_v1 (configs/c2_operating_point_audit_v1/protocol.json)',
                        ab_verdict_kept='TRADEOFF (c2_b0_context_ab_v1) unchanged',
                        reproduction=rep['status'], hyp_B=hyp.get('criterion_B'), hyp_A=hyp.get('criterion_A'), attribution=hyp.get('attribution'),
                        B0_refit_S0=hyp.get('B0_refit'), B0_historical_S0=hyp.get('B0_hist'),
                        decomposition_seed_mean_TP_S0=ft2, nms_class_aware=chk['nms_class_aware_ok'], ft2_operating_boxes_changed_by_cap=0 if chk['box_totals_match_2x2'] else None,
                        action='Close exploitation of the B checkpoints for hypertrophic in this direction. No further threshold sweep, epochs or seeds proposed. B0 serving and C2_2026 reference unchanged.' if verdict == 'NO_USEFUL_OPERATING_POINT_GAIN' else None,
                        scope='val40 development set reused across many rounds; seeds = training variation, not cohorts; S3 not an independent test',
                        budget=dict(GPU_hours=0, CPU_hours=cpu/3600, new_artifact_GiB=storage()['new_GiB']), protected=protected['status'])
        write_json(RF/'decision.json', decision)
        inv = dict(at=now(), lock=rel(LOCK), protocol_sha256=lock['protocol_sha256'],
                   reused_not_recomputed=['c2_b0_context_ab_v1 records, raw caches, locked fold thresholds (all 14 models)', 'C2_2026 records (c2_ft2_b0_routing_v1)', 'B0 P0 records and thresholds (post_pilot_inference_audit_v1)',
                                          'training logs of the six A/B runs (no checkpoint loaded)'],
                   reproduced_first=rep['checks'] and {k: v['ok'] for k, v in rep['checks'].items()},
                   new_in_this_round=['2x2 prediction/threshold decomposition (threshold_prediction_decomposition.csv, threshold_prediction_cells.csv)',
                                      'FT2 box tracing by raw index (ft2_box_transitions.csv, ft2_box_transitions_detail.csv, ft2_box_transition_checks.json, top500_class_occupancy.csv)',
                                      'hypertrophic AP breakdown incl. AP75 / per-IoU (hypertrophic_ap_breakdown.csv, hyp_curves_val40.json)',
                                      'fold-wise matched-FP refit (matched_fp_held_metrics.csv, matched_fp_by_fold.csv, thresholds_by_fold.json, hyp_status.json)',
                                      'step accounting (step_accounting.csv, step_accounting_by_epoch.csv, step_accounting_notes.json)'],
                   inputs_hashed=len(lock['inputs']), raw_cache_digests=lock['raw_cache_digests'],
                   post_lock_code_changes=dict(changed=code_changed_after_lock, added=code_added_after_lock,
                                               note='plots.py: label placement only (B0 refit and B0 historical coincide); finalize.py: assembly of decision/inventory/protected check. Neither changes any metric or the decision.'),
                   not_done=['no training, no inference, no checkpoint loaded, no seed added, no checkpoint/seed selection, no ensemble', 'no 45-image test set', 'no edit of historical reports/protocols/labels/splits/serving/API/demo', 'no deploy/commit/push/delete'])
        write_json(RF/'evidence_inventory.json', inv)
        print('FINAL', verdict, protected['status'], round(cpu/3600, 3), 'h CPU', round(storage()['new_GiB'], 4), 'GiB')


if __name__ == '__main__':
    main()
