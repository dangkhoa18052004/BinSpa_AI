"""PIA-08: apply the plan section-8 decision table mechanically. No training job, no candidate/serving change."""
from .common import *


def main():
    g = read_json(RP/'gates.json')['cells']
    audit = read_json(RP/'targeted_audit.json')
    onto = audit['ontology']
    technical_error = not onto['mapping_ok'] or onto['train']['invalid_geometry'] or onto['val']['invalid_geometry']
    perf = read_json(RP/'performance.json')['cells']
    b0p1, cp1 = g['B0_P1']['passes'], g['C_P1']['passes']
    if technical_error:
        row, action, quality = 'technical/ontology mapping error', 'VERSIONED_FIX_AND_REPRODUCE_AFFECTED_PARTS', 'NOT_QUALIFIED'
    elif cp1:
        row, action, quality = 'C/P1 passes all gates incl. vs B0/P1 refit', 'PLAN_C_P1_CONFIRMATION_WITH_LOCKED_PROTOCOL', 'QUALIFIED_FOR_CONFIRMATION'
    elif b0p1:
        row, action, quality = 'B0/P1 passes, C/P1 shows no extra benefit', 'PLAN_B0_P1_ROBUSTNESS_LATENCY_PACKAGING_CONFIRMATION', 'QUALIFIED_FOR_CONFIRMATION'
    else:
        row, action, quality = 'both P1 fail (FP/cap/protected groups)', 'STOP_GRID_SEARCH_DESIGN_NEW_TRAINING_BASELINE', 'NOT_QUALIFIED'
    failed = {c: {k: v['failed'] for k, v in x.items() if isinstance(v, dict) and 'failed' in v} for c, x in g.items()}
    d = dict(at=now(), execution='COMPLETE', quality=quality, decision_row=row, next_action=action, single_next_step=True,
             gates_pass={c: x['passes'] for c, x in g.items()}, gate_failures=failed,
             selected_for_confirmation='C_P1' if cp1 else 'B0_P1' if b0p1 else None,
             latency_ratio_P1_over_P0={w: perf[f'{w}_P1_over_P0'] for w in WEIGHTS},
             training_started=False, candidate_or_serving_changed=False, test_used=False, relabel=False,
             design_doc='NEW_BASELINE_DESIGN.md' if quality == 'NOT_QUALIFIED' and not technical_error else 'CONFIRMATION_DESIGN.md',
             limits='Development validation (40 images, 8 inferred groups) reused across many rounds; one seed; annotation trust not independently verified.')
    write_json(RP/'decision.json', d)
    task('PIA-08', 'IN_PROGRESS', f'decision.json: {action}; design doc pending')
    print(d, flush=True)


if __name__ == '__main__':
    main()
