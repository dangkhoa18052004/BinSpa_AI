"""Step 5: evidence_inventory.json, visual_review.json (non-expert technical observations recorded after viewing every sheet),
final protected-file check. python -m scripts.c2_residual_error_audit_v1.finalize"""
from .common import *

# Observation written by the reviewer (Claude) after viewing the sheet; non-expert, technical; '' = viewed, nothing beyond the automatic result.
NOTES = {
    'P1-01': 'whitish small bump visible in GT; well-placed same-class box 0.442 was suppressed by NMS (a nearby kept box is offset); several adjacent spots carry boxes',
    'P1-02': 'small faint bump visible; well-placed box but score 0.188 < 0.409',
    'P1-03': 'faint whitish spot; only a 0.008 box',
    'P1-04': 'visible bump; system boxes are papule 0.67 / pustule 0.43 on it -> class boundary closed_comedo vs papule/pustule',
    'P1-05': 'visible lesion next to a skin crease; confident closed_comedo box (0.72) is taller/offset (IoU 0.46)',
    'P1-06': 'no distinct lesion visible to the reviewer inside the GT box',
    'P1-07': 'no distinct lesion visible to the reviewer inside the GT box at this zoom',
    'P1-08': 'small lesion visible; open_comedo box 0.611 removed by NMS in favour of an overlapping box from another view',
    'P1-09': 'small elongated whitish bump visible; only a 0.008 box (full view)',
    'P1-10': 'clear whitish bump visible; well-placed box only 0.032',
    'P1-11': 'red papule-like lesion with dark centre; GT closed_comedo, system papule 0.488 -> label/class needs expert',
    'P1-12': 'faint; GT is a small part of an area covered by larger hypertrophic boxes (granularity)',
    'P1-13': 'small whitish spot visible; nearest same-class box IoU 0.43 at 0.19',
    'P1-14': 'very faint whitish dot; nothing observed',
    'P1-15': 'dark comedo dot clearly visible; 0.886 box removed by NMS, kept box overlaps but IoU < 0.5 with GT',
    'P1-16': 'no distinct lesion visible to the reviewer (forehead texture)',
    'P1-17': 'faint darker spot; 0.005 box',
    'P1-18': 'whitish lesion visible; GT pustule, system closed_comedo 0.86 -> class boundary',
    'P1-19': 'GT is a small part of a broader scarred area; atrophic box 0.514 covers a larger area (granularity)',
    'P1-20': 'faint; only near box 0.003',
    'P1-21': 'no distinct lesion visible in the GT box; dark spots nearby',
    'P1-22': 'small bump visible; 0.448 box removed by NMS',
    'P1-23': 'whitish bump visible; well-placed box 0.093',
    'P1-24': 'faint; 0.004 box',
    'P1-25': 'brownish macule with central bump labelled melasma (tiny); system open_comedo 0.637 -> class needs expert',
    'P1-26': 'pink bump; pustule/papule boxes ~3x larger than the GT box (IoU 0.29): box-extent convention mismatch',
    'P1-27': 'faint; large atrophic box nearby',
    'P1-28': 'small brown dot clearly visible; no suitable proposal observed for C2_2026 (TP only in C2_44)',
    'P2-01': '213x91 horizontally elongated reddish area at the chin next to the chin rest; nodule box 0.003',
    'P2-02': '133x468 vertical strip on the cheek (image 155); no distinct nodule visible to the reviewer; annotation geometry atypical',
    'P2-03': '117x157 box at the eyebrow under hair; system atrophic 0.73 there; nodule box 0.012',
    'P2-04': 'inflamed red area; nodule box 0.017; papule 0.54 adjacent',
    'P2-05': 'red area near the lip corner; nodule box 0.055',
    'P2-06': '290x246 box over the nose bridge with dry flakes; papule 0.58 inside; nodule box 0.093',
    'P2-07': '134x369 vertical strip (image 155); no distinct nodule visible to the reviewer',
    'P2-08': '61x348 vertical strip (image 155); no distinct nodule visible to the reviewer',
    'P2-09': 'faint red area; nodule box 0.009',
    'P2-10': 'ann 860214: inflamed lesion visible; nodule box 0.223 vs held threshold 0.228 (known threshold case; not rescued)',
    'P2-11': '156x148 region with two papule boxes inside (0.73/0.81); nodule box 0.18',
    'P2-12': '133x386 vertical strip (image 155); no distinct nodule visible to the reviewer',
    'P2-13': '147x188 at the eyebrow/hair; nodule box 0.001',
    'P2-14': '191x256 under the nose; red bumps visible; nodule box 0.011',
    'P2-15': '68x96 red lesion visible; papule 0.94 on it, nodule box 0.047 -> nodule/papule boundary',
    'P3-01': 'faint area; papule 0.91 on it; hypertrophic box 0.028',
    'P3-02': 'faint; hypertrophic box 0.013',
    'P3-03': 'beard area; no distinct raised scar visible to the reviewer; only FT2 has a hypertrophic box (routing flag)',
    'P3-04': 'tiny GT inside an area with larger hypertrophic boxes',
    'P3-05': '162x109 at the nasal ala; small boxes nearby',
    'P3-06': 'no visible lesion to the reviewer; nothing observed',
    'P3-07': 'hypertrophic boxes 0.63/0.07 partly overlapping; well-placed box 0.03',
    'P3-08': '160x93 under the lip; several small hypertrophic boxes inside (region box vs fragmented predictions)',
    'P3-09': 'faint; only FT2 has a box (routing flag)',
    'P3-10': '458x374 box covering the nose tip (region-level annotation); small hypertrophic boxes inside',
    'P3-11': 'faint; nothing observed',
    'P3-12': 'no visible lesion to the reviewer; hypertrophic 0.05 box adjacent',
    'P3-13': '44x36 on a shiny chin; larger hypertrophic boxes 0.09; well-placed box 0.017',
    'P3-14': '83x79; atrophic boxes nearby; hypertrophic box 0.019',
    'P3-15': 'above the lip in stubble; no distinct lesion visible to the reviewer; only FT2 has a box (routing flag)',
    'P3-16': 'faint; hypertrophic boxes elsewhere in the crop',
    'P4-01': 'faint; FT2 box 0.002 removed at cap2000',
    'P4-02': 'brown macule visible; FT2 box 0.317 < 0.424',
    'P4-03': 'papule visible; FT2 box 0.023',
    'P4-04': 'pustule visible; FT2 box 0.283 < 0.297',
    'P4-05': 'faint melasma patch; FT2 box 0.034',
    'P4-06': 'thin atrophic box at the temple; FT2 0.023',
    'P4-07': 'whitish bump visible; FT2 0.221 < 0.444',
    'P4-08': 'brown dot visible; FT2 0.229 < 0.422',
    'P4-09': 'papule visible; FT2 0.164 < 0.329',
    'P4-10': 'pustule visible; larger pustule box 0.56 (IoU < 0.5); well-placed box 0.018',
    'P4-11': 'brown macule visible; FT2 0.527 vs threshold 0.529',
    'P4-12': 'small atrophic GT; FT2 0.038',
    'P4-13': 'faint; FT2 0.050',
    'P4-14': 'small brown dot visible; FT2 0.038',
    'P4-15': 'papule at the temple under hair; FT2 0.001',
    'P4-16': 'pustule visible at the chin; FT2 0.002 (B0 found it)',
    'P5-01': 'no GT; recurs in both seeds and B0; skin texture, possibly a shallow depression; ambiguous -> expert',
    'P5-02': 'no GT; faint; ambiguous',
    'P5-03': 'papule box on a pustule GT (IoU 0.62): class boundary',
    'P5-04': 'papule box smaller than, and inside, a larger papule GT (IoU 0.35): box-extent mismatch',
    'P5-05': 'duplicate nodule box (B0)',
    'P5-06': 'papule boxes next to a pustule GT',
    'P5-07': 'no GT; recurs in both seeds and B0; faint brownish patch possibly visible; ambiguous -> expert',
    'P5-08': 'no GT; small whitish bumps, no evident scar for the atrophic box',
    'P5-09': 'pustule box on a papule GT',
    'P5-10': 'atrophic box offset from the atrophic GT',
    'P5-11': 'duplicate hypertrophic box (B0)',
    'P5-12': 'atrophic box over a papule GT region',
    'P5-13': 'no GT; recurs in both seeds and B0; a distinct small dark spot is visible -> suspected unlabelled lesion, expert needed',
    'P5-14': 'no GT; brownish streak near the hairline; pigment vs shadow unclear',
    'P5-15': 'pustule box on a papule GT',
    'P5-16': 'papule box smaller than, and inside, a papule GT',
    'P5-17': 'duplicate papule box',
    'P5-18': 'atrophic box partly over a hypertrophic GT region',
    'P5-19': 'no GT overlap >= 0.1 but at the edge of a large atrophic GT region; scar-like texture (granularity)',
    'P5-20': 'no GT; small brown macule visible -> suspected unlabelled pigmented lesion (class uncertain)',
}
EXPERT = ['P1-04', 'P1-11', 'P1-18', 'P1-25', 'P2-02', 'P2-07', 'P2-08', 'P2-12', 'P2-03', 'P2-15', 'P3-03', 'P3-06', 'P3-10', 'P3-12', 'P3-15',
          'P5-01', 'P5-07', 'P5-13', 'P5-14', 'P5-20']


def main():
    assert_protocol_locked()
    idx = read_json(RF/'panel/panel_index.json')
    cases, viewed = [], 0
    for name, p in idx['panels'].items():
        for c in p['cases']:
            assert c['case_id'] in NOTES, c['case_id']
            viewed += 1
            auto = {k: c.get(k) for k in ['annotation_id', 'pred_key', 'image_id', 'group_id', 'label', 'primary_error', 'fp_kind'] if c.get(k) is not None}
            cases.append(dict(case_id=c['case_id'], panel=name, automatic_result=auto, automatic_caption=c['caption'], visual_observation=NOTES[c['case_id']],
                              needs_expert_confirmation=c['case_id'] in EXPERT))
    write_json(RF/'visual_review.json', dict(
        at=now(), reviewer='Claude (non-expert, technical observation only)', status='REVIEWED',
        sheets_viewed=[s for p in idx['panels'].values() for s in p['sheets']], cases_viewed=viewed, cases_total_selected=len(cases),
        population={k: v['total_population'] for k, v in idx['panels'].items()}, selection_rule=idx['rule'],
        separation='automatic_result = matching/taxonomy from the trace; visual_observation = what was seen on the sheet; needs_expert_confirmation = items no conclusion can be drawn on without a dermatologist',
        summary_observations=[
            'Most sampled below-threshold FN show a visible structure at the GT and a well-placed same-class box whose score is far below the class threshold (score, not geometry).',
            'Class boundaries recur: closed_comedo vs papule/pustule, pustule vs papule, nodule vs papule (P1-04, P1-11, P1-18, P2-15, P5-03, P5-09, P5-15).',
            'Box-extent / granularity conventions differ between labels and predictions for papule/pustule (P1-26, P5-04, P5-16) and for scars (P1-19, P3-08, P3-10, P5-19).',
            'Nodule: 4 FN in image 155 are 2.6-5.7:1 vertical strips with no distinct nodule visible to the reviewer; 5 more FN in image 170; atypical geometry is a labelling question, not decided here.',
            'Hypertrophic: several GT regions show no distinct raised scar to the reviewer (P3-03, P3-06, P3-12, P3-15); region-level GT boxes vs fragmented predictions (P3-08, P3-10).',
            'FP without GT overlap (8 viewed): 2 show a distinct small spot (P5-13, P5-20), 1 appears to be plain bumps without a scar (P5-08), 5 ambiguous. No rate can be estimated from this sample.',
            'NMS removing a better-placed box in favour of an overlapping box from another view occurs (P1-01, P1-08, P1-15, P1-22) but is rare overall (39/2529 FN).'],
        limits='non-expert; crops are upsampled JPEG; no label was added, removed or changed; no region declared background or hard negative; observations are not diagnoses',
        cases=cases))
    inv = dict(
        at=now(), protocol_sha256=sha(PROTOCOL), addenda=read_json(RF/'protocol_lock.json').get('addenda', []),
        checkpoints={k: dict(path=str(p.relative_to(ROOT)), sha256=v, verified=True, loaded_in_this_round=False) for k, (p, v) in CKPT.items()},
        routing={LABELS[k]: ('B0' if k in B0_CLASSES else 'FT2_s') for k in range(8)},
        pipeline='raw passes (full + tile1920 overlap 25%, imgsz 1280 rect, FP16, one2one head, floor 0.001, head cap 2000/pass, remap/clip) -> routing -> union FT2 then B0 -> class-aware NMS 0.70 -> cap 2000 -> stable top500 -> per-class fold threshold -> greedy class-wise IoU 0.5 matching (score desc, highest-IoU unused GT)',
        folds=dict(path='reports/skin_multicondition_v3_1/fold_manifest.json', sha256=sha(FOLDS), held={f['name']: f['held_ids'] for f in read_json(FOLDS)['folds']},
                   unit='8 inferred groups (not verified patients)'),
        thresholds={str(s): thresholds(s)['full'] for s in ['B0', 2026, 43, 44]} | {f'{s}_held_by_fold': {f: thresholds(s)['held'][read_json(FOLDS)['folds'][i]['held_ids'][0]] for i, f in enumerate([x['name'] for x in read_json(FOLDS)['folds']])} for s in ['B0', 2026, 43, 44]},
        tiny='size_bin lt8px: sqrt(w*h)*1280/max(W,H) < 8 on the GT box',
        caches={
            'B0_raw': dict(path='runs/post_pilot_inference_audit_v1/P1/B0/*.npz (first n0_pred rows = P0)', position='per pass; after floor 0.001, head cap 2000, remap/clip, non-positive-area removal; before routing/NMS/cap/top500/threshold', files=40),
            'FT2_raw_2026/43/44': dict(path='runs/c2_ft2_b0_routing_v1/raw/FT2, runs/c2_seed_stability_v1/seed{43,44}/raw/FT2', position='same as B0_raw', files=120),
            'system_predictions': dict(position='top500 after NMS/cap, before thresholds', files={str(k): str(p.relative_to(ROOT)) for k, p in PRED.items()}),
            'thresholds': 'per fold result.json of each system (held) and _full'},
        reused='everything above; no inference run; no checkpoint loaded',
        replay=read_json(RF/'error_summary.json')['verification'],
        not_observable=['proposals with score < 0.001', 'proposals beyond the per-pass head cap 2000 (affects 1880/2529 FN covering passes; max hidden score 0.007 vs lowest class threshold 0.046, so irrelevant at the operating point)',
                        'box-level outputs before remap/clip and boxes rejected for non-positive area (counts only)', 'classifier logits of other classes for the same anchor (only top-k class/anchor pairs are stored)'],
        missing_for_decision=['expert verification of label completeness/consistency (unlabelled lesions among FPs, recognisability of FN GTs, box-extent convention for scars/nodule)',
                              'FT2 behaviour on training images (fit vs generalisation) - B0 only was measured in D1 (model_diagnostics_after_v4)'],
        supplementary_inference=dict(run=False, reason='every stage reconstructible from cached raw passes; hidden proposals are below 0.007'),
        resources=dict(GPU_hours=0, CPU_hours=sum(r['seconds'] for r in read_json(RF/'cpu_sessions.json'))/3600, storage=storage()))
    write_json(RF/'evidence_inventory.json', inv)
    st = protected_check()
    write_json(RF/'protected_check_final.json', dict(at=now(), **st, user_modified_worktree_files_unchanged={p: sha(ROOT/p) == v for p, v in read_json(RF/'protected_files.json')['user_modified_worktree_files'].items()}))
    print('FINAL', st, viewed)


if __name__ == '__main__':
    main()
