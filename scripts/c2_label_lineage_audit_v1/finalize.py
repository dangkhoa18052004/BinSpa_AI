"""Step 6: visual_review.json (hand-written notes after viewing every sheet), evidence_inventory.json, final protected check.
python -m scripts.c2_label_lineage_audit_v1.finalize
NOTES/CASE_NOTES are technical, non-expert observations written after opening each sheet; if panels are regenerated with different data,
the sheets must be viewed again and the notes rewritten."""
import csv
from collections import Counter

from .common import *

REVIEWER = 'Claude (non-expert, technical observation only; no lesion-type judgement)'

SHEET_NOTES = {
    'VN_01..04 (32/32 val nodule)': 'Every canonical box coincides with the yellow polygon min/max box; no offset, scale, flip or swap seen. Polygons are closed contours drawn around a bounded reddish or raised-looking area. Image 155: 7 contours are long vertical/oblique strips on both cheeks and the jaw; inside several of them 2-4 separate dark-red points are visible (1550005, 1550007, 1550020, 1550006). Image 170: 8 ovoid contours on low-contrast skin, 1700046 reaches the face silhouette (dark background inside the box), 1700125 under eyebrow hair. 860214 encloses a lesion with a whitish centre; 1850035 under eyebrow hairs.',
    'VH_01..17 (130/130 val hypertrophic)': 'Canonical box = polygon min/max in every case. Many polygons enclose small (10-40 px at 1280) low-contrast lighter or textured patches whose boundary is hard to see for a non-expert. Images 93 and 94: polygons are coarse (5-15 vertices), several on beard-dot skin where no distinct raised structure is visible to the reviewer (930190-930200, 940035-940040). Image 170: region-scale polygons over the nose tip / nasal side (1700110 458x374 px, 1700111, 1700112) with small target boxes of other classes inside. Elongated contours: 930211 (55x276 px at temple), 1070048 (thin crescent at the face edge, fill 0.32), 1860019 (oblique band in stubble), 940037 (band above the chin rest).',
    'VP_01..02 (11 prior-flagged cases)': 'Annotation chain intact for all 6 annotations (source label = prior-round label, deviations <= 3e-9 px). P1-04/P1-11/P1-18/P1-25 are tiny (4.9-7.5 px at 1280) with visible structures; class identity is the open question, not geometry. P1-19/P1-26 boxes are tight around the polygon; the prior box-extent observation concerned the predictions, not the conversion. FP cases: P5-20 sits on an author nevus polygon (IoU 0.78); P5-01, P5-07, P5-13, P5-14 have no author shape of any class at the FP location.',
    'VF_01..02 (16 FP on nevus/other)': "Every sampled FP overlaps an author polygon labelled nevus or other. 'other' is used both for small discrete structures (108, 183: whitish papule-like spots) and for large region contours (93 930214 over a cheek area; 156 band; 86 band along the eyebrow/eyelid; 130 whitish dome near the eyebrow). Nevus polygons sit on small brown macules (96, 169, 171, 185, 110). The FP class varies (melasma, open_comedo, papule, pustule, closed_comedo, atrophic, hypertrophic).",
    'TNr_01..02, TNx_01..03 (34 train nodule)': 'Same conversion behaviour (canonical = polygon min/max; train-view box mapped back = canonical unless tile-clipped, e.g. 2110067 and 2430001 show the declared partial tile box). Strip / oblique contours of the same kind as val 155 exist in many train images (72, 225, 99, 188, 98, 211, 276, 201, 243, 238, 244, 258, 275, 260); several are B0 train TP. Region-scale train nodules exist (2430018 335x434 px, 2010116 263x505 px, 2760002, 2760023).',
    'THr_01..02, THx_01..03 (34 train hypertrophic)': 'Same conversion behaviour. Train contains the same polygon styles as val: small low-contrast patches, long thin bands along the face edge or above the lip (1060030 94x422 px, 2650125, 1140014), large region contours (1400057 714x232 px below the lip, 1400058, 2020036, 2020027, 1660033 over the nasal side, 2010254 jaw band), coarse 10-11 vertex polygons (2380143, 2380109).',
    'ND_155_256, ND_86_68 (near-duplicate candidates from the v1 audit)': 'Both pairs show frontal faces with similar facial structure, hairline and eyebrows, taken with the same chin/forehead rest; to a non-expert each pair could be the same person at different visits, but this is not decidable from the images. 155 (val) carries 7 nodule strips; 256 (train) carries no nodule and 6 hypertrophic. 86 (val) and 68 (train) differ strongly in lesion load. group_verified is false for both; the split was made on inferred groups.',
}

CASE_NOTES = {
    'VN-1550008': ('133x468 px strip, 102-vertex polygon, author drawn; several dark points inside; C2 FN a2', True),
    'VN-1550010': ('61x348 px strip along the cheek edge, author drawn; C2 FN e1', True),
    'VN-1550020': ('134x369 px strip with 3-4 dark-red points inside; C2 FN e1', True),
    'VN-1550005': ('133x386 px strip with several dark points inside; C2 FN e1', True),
    'VN-1550006': ('159x524 px strip; C2 TP (strip shape itself is detectable)', True),
    'VN-60004': ('68x96 px red raised area; box geometry ordinary; nodule/papule boundary (prior P2-15)', True),
    'VN-1700125': ('117x157 px under eyebrow hair; ordinary geometry; low contrast (prior P2-03)', True),
    'VN-860214': ('lesion with whitish centre inside nodule contour; class boundary question', True),
    'VH-1700110': ('458x374 px region over the nose tip, 164 vertices; target boxes of other classes inside; C2 FN d', True),
    'VH-1700111': ('235x267 px region on the nose side; C2 FN e2', True),
    'VH-1700112': ('231x254 px triangular region on the nasal side, fill 0.43; C2 FN e2', True),
    'VH-930190': ('7-vertex polygon, no distinct raised structure visible to the reviewer; C2 FN e2', True),
    'VH-930194': ('8-vertex polygon on beard-dot skin, nothing distinct visible to the reviewer; C2 FN e2', True),
    'VH-930201': ('7-vertex polygon, beard area (prior P3-03); nothing distinct visible to the reviewer', True),
    'VH-930211': ('55x276 px thin band at the temple, aspect 5.0 (above train max 4.49)', True),
    'VH-940035': ('5-vertex polygon around a hair; nothing distinct visible to the reviewer; C2 FN a1', True),
    'VH-1070048': ('thin crescent along the face edge, 417 vertices, fill 0.32; C2 FN e1', True),
    'VH-1860019': ('oblique band in stubble, fill 0.41 (prior P3-15)', True),
    'VH-90111': ('ordinary polygon, nothing distinct visible to the reviewer (prior P3-06)', True),
    'VH-830059': ('ordinary small polygon, nothing distinct visible to the reviewer (prior P3-12)', True),
}


def main():
    assert_protocol_locked()
    with cpu_session('finalize'):
        idx = read_json(PANEL/'panel_index.json')
        sheets = idx['sheets']
        groups = idx['groups']
        cases = []
        for c in idx['cases']:
            note = CASE_NOTES.get(c['case_id'])
            cases.append(dict(case_id=c['case_id'], sheet=c['sheet'], group=c['group'], annotation_id=c.get('annotation_id'), image_id=c['image_id'],
                              automatic_caption=c.get('caption'), visual_observation=note[0] if note and note[0] else None,
                              needs_expert_confirmation=bool(note and note[1])))
        exp = [c for c in cases if c['needs_expert_confirmation']]
        tc = list(csv.DictReader((RF/'targeted_cases.csv').open(encoding='utf-8')))
        write_json(RF/'visual_review.json', dict(
            at=now(), reviewer=REVIEWER, status='REVIEWED_TECHNICAL_ONLY', expert_review='NOT_DONE',
            sheets_viewed=sheets, n_sheets_viewed=len(sheets), cases_viewed=sum(groups.values())+2, cases_total_selected=sum(groups.values())+2,
            population=dict(val_nodule=32, val_hypertrophic=130, prior_flagged_cases=len(tc), FP_on_nonTarget_C2_2026=81, train_nodule=143, train_hypertrophic=520, near_dup_pairs=2),
            viewed_by_group=groups, selection_rule=idx['selection'],
            sheet_observations=SHEET_NOTES, cases=cases, n_cases_needing_expert=len(exp),
            summary_observations=[
                'Conversion: on every one of the viewed cases (257 + 2 pairs) the canonical box lies exactly on the author polygon min/max box; no shift, scale, flip, swap or class change is visible. This matches the numeric lineage (max deviation 5.7e-14 px canonical; 1.4e-4 px through Ultralytics float32).',
                'Strip and region boxes are drawn that way in the author polygons (val nodule image 155; val hypertrophic 170, 930211, 1070048); they are not produced by clipping, tiling or resizing.',
                'The same polygon styles (strips, bands, region contours, coarse polygons) occur in train in many images; they are not unique to val.',
                'Many hypertrophic polygons (val and train) enclose low-contrast patches; in images 93/94 the reviewer sees no distinct structure in several of them. Whether they are lesions is an expert question; it is not decided here.',
                "FP on author nevus/other shapes: the detector fires on structures the author marked but outside the 8-class ontology. 'other' covers both small discrete structures and large regions.",
                'Near-duplicate pairs 155/256 and 86/68 look like they could be the same person at different visits (non-expert, unverified).'],
            limits='Non-expert viewing; JPEG crops; nothing labelled as a lesion type; no label added, removed or changed; no region declared background; absence of a visible structure to the reviewer is not evidence of absence of a lesion.'))
        inv = dict(
            at=now(), round=VERSION, protocol=read_json(RF/'protocol_lock.json'),
            reused_prior_evidence=[
                dict(check='author LabelMe vs Roboflow mirror (class counts per image, box corners)', artifact='reports/skin_multicondition_v1/data_audit.json, mirror_comparison.json', status='reused: 275 images, per-class counts equal, p99 corner delta 0.498 px, 7 boxes > 1 px (Roboflow rounding)'),
                dict(check='embedded imageData sha, dimensions, EXIF, clip_to_image, duplicates', artifact='scripts/skin_multicondition_v1/data/build.py + annotation_issues.csv', status='re-verified independently here for train+val (230 images)'),
                dict(check='split leakage sha256/group, near-duplicates pHash<=4', artifact='reports/skin_multicondition_v1/data_audit.json', status='reused; 2 train/val candidate pairs never visually resolved -> panel ND_* here'),
                dict(check='historical test 45 overlap', artifact='reports/c1_verification_v1/overlap_audit.json', status='reused; test not touched in this round'),
                dict(check='augmentation target loss (RandomPerspective)', artifact='reports/model_diagnostics_after_v4/augmentation_removed_targets.jsonl', status='reused: 99 targets lost in 380 sampled epoch-1 samples (out-of-frame translate/scale); not re-run'),
                dict(check='B0 train predictions', artifact='reports/model_diagnostics_after_v4/train_eval/B0/predictions.jsonl', status='reused for T1 (addendum 1); per-class TP reproduced exactly'),
                dict(check='C2 FN/FP taxonomy, visual review', artifact='reports/c2_residual_error_audit_v1/*', status='reused as inputs; labels/IDs/sizes of all 2529 FN rows re-checked against the source'),
            ],
            new_checks=dict(lineage='lineage_checks.json, annotation_lineage.csv', geometry='geometry_summary_by_split_class.csv, geometry_comparison.json', train_fit='train_fit_by_flag.csv',
                            fp_vs_nonTarget='fp_vs_dropped.csv, fp_vs_dropped_summary.json', targeted_cases='targeted_cases.csv', panels='panel/ (37 sheets)', visual='visual_review.json',
                            posthoc='posthoc_polygon_granularity.json (POST-HOC, descriptive)', author_docs='source_convention_review.md'),
            not_checked=['clinical correctness of any label', 'label completeness (unlabelled lesions)', 'patient identity of near-duplicate pairs', 'stochastic augmentation per epoch (only the deterministic resize/letterbox geometry was replayed)',
                         'historical test 45 and excluded image 40 (out of scope)', 'Knowledge-Based Systems journal version of the paper (HTTP 403); arXiv version read'],
            cpu=read_json(RF/'cpu_sessions.json'), storage=storage())
        write_json(RF/'evidence_inventory.json', inv)
        st = protected_check()
        write_json(RF/'protected_check_final.json', dict(at=now(), **st))
        print('visual_review cases', len(cases), 'expert', len(exp), 'protected', st)


if __name__ == '__main__':
    main()
