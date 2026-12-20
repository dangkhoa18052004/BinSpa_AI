"""C1-02 data history audit + cohort inventory; C1-03 overlap/lineage/ontology audit, branch decision, cohort lock.
Reads manifests/reports only (no image scan of the whole disk, no download). Labels are read only for schema/count/overlap;
no prediction is opened and no TP/FP is computed here."""
import hashlib
import json
import math
from collections import Counter, defaultdict
from .common import *
from scripts.skin_multicondition_v1.error_analysis import size_bin

MAN = DATA/'manifest.jsonl'
SELFIE_REG = ROOT/'datasets/selfie_v1/source_registry.json'
SELFIE_SPLIT = ROOT/'datasets/selfie_v1/split_manifest.json'
SELFIE_LINEAGE = ROOT/'datasets/selfie_v1/lineage.jsonl'
SELFIE_OVERLAP = ROOT/'reports/selfie_v1/overlap_audit.json'
V1_AUDIT = ROOT/'reports/skin_multicondition_v1/data_audit.json'
V1_TEST = ROOT/'reports/skin_multicondition_v1/final_evaluation/test_metrics.json'
EVIDENCE = {
    'V1_test_run': str(V1_TEST),
    'V1_report': str(ROOT/'reports/skin_multicondition_v1/FINAL_REPORT.md'),
    'V2_final_evaluation': str(ROOT/'reports/skin_multicondition_v2/final_evaluation.md'),
    'V3_next_steps': str(ROOT/'reports/skin_multicondition_v3/NEXT_STEPS.md'),
    'phase2_summary': str(ROOT/'reports/phase2_summary.md'),
    'phase3_summary': str(ROOT/'reports/phase3_summary.md'),
    'selfie_v1_final_evaluation': str(ROOT/'reports/selfie_v1/final_evaluation/summary.md'),
}


def ham(a, b):
    return bin(int(a, 16) ^ int(b, 16)).count('1')


def inventory():
    reg = read_json(SELFIE_REG)['sources']
    split = read_json(SELFIE_SPLIT)
    T2 = split['photos_by_role']['T2']
    rows = [
        dict(source='acnedet_author historical test (datasets/skin_multicondition_v1/coco/test.json)', images=45, label_type='box (author polygon min/max)', ontology='8 target classes (same as detector); nevus/other omitted from export',
             origin='AcneDet author LabelMe release; inferred source groups (8), unverified', used_for_B0_NB1_weights='NO (B0 lineage COCO->train190; NB1 COCO->train190 parents)',
             used_for_threshold_checkpoint_routing='NO for C1 decisions; B0 deployed thresholds frozen before it', viewed_metrics='YES: V1 P20 B0 historical test; phase2/phase3 test once each; selfie_v1 T1 evaluations',
             completeness='source-stated all lesions of listed classes; not independently verified', group='inferred (acnedet_inferred_*), group_verified=false',
             eligible_A='NO (historical test already viewed)', eligible_B='CANDIDATE (pending overlap audit)'),
        dict(source='acnedet_author val40', images=40, label_type='box', ontology='8 classes', origin='same source', used_for_B0_NB1_weights='NO (val) but checkpoint selection', used_for_threshold_checkpoint_routing='YES (thresholds, routing, checkpoint selection)',
             viewed_metrics='YES (many rounds)', completeness='source-stated, unverified', group='8 inferred', eligible_A='NO', eligible_B='NO (development set)'),
        dict(source='acnedet_author train190', images=190, label_type='box', ontology='8 classes', origin='same source', used_for_B0_NB1_weights='YES', used_for_threshold_checkpoint_routing='-', viewed_metrics='-',
             completeness='source-stated', group='34 inferred', eligible_A='NO', eligible_B='NO'),
        dict(source='acnedet_author image 40 (excluded)', images=1, label_type='box', ontology='8 classes', origin='same source; not in master split', used_for_B0_NB1_weights='NO', used_for_threshold_checkpoint_routing='NO',
             viewed_metrics='NO', completeness='source-stated', group='UNKNOWN; between train images 39 and 41 of acnedet_inferred_6', eligible_A='NO (unresolved group; likely shares source with train; 1 image)', eligible_B='NO'),
        dict(source='acnedet_mirror (Roboflow)', images=reg['acnedet_mirror']['images'], label_type='box', ontology='8 classes + nevus/other', origin='same images as acnedet_author (pHash 0)', used_for_B0_NB1_weights='same images as train',
             used_for_threshold_checkpoint_routing='-', viewed_metrics='-', completeness='source-stated', group='-', eligible_A='NO (duplicate of author set)', eligible_B='NO (duplicate)'),
        dict(source='DetectDataSkin-2 (incl. selfie_v1 T2 proxy-test)', images=reg['detectdataskin2']['images'], label_type='box', ontology=', '.join(reg['detectdataskin2']['categories']),
             origin='Roboflow export; T2 lineage groups', used_for_B0_NB1_weights='NO', used_for_threshold_checkpoint_routing='NO', viewed_metrics=f"YES (evaluated once before, exploratory; T2={T2})",
             completeness=reg['detectdataskin2']['completeness'], group='lineage groups, person unknown', eligible_A='NO: no melasma/atrophic/hypertrophic subtype labels (Bekas Jerawat untyped, Cysts != nodule), labels unverified, completeness unknown, T2 already evaluated',
             eligible_B='NO (not the historical test of this detector; ontology mismatch)'),
        dict(source='kbm0q (Roboflow labels on ACNE04 images)', images=reg['kbm0q']['images'], label_type='box', ontology=', '.join(reg['kbm0q']['categories']), origin='ACNE04 photos', used_for_B0_NB1_weights='NO',
             used_for_threshold_checkpoint_routing='NO', viewed_metrics='selfie_v1 rounds', completeness=reg['kbm0q']['completeness'], group='ACNE04 lineage', eligible_A='NO: no scar/melasma classes (dark spot != melasma), unverified, completeness unknown', eligible_B='NO'),
        dict(source='xnbio (Roboflow)', images=reg['xnbio']['images'], label_type='box', ontology=', '.join(reg['xnbio']['categories']), origin='merged into DetectDataSkin-2 lineage', used_for_B0_NB1_weights='NO',
             used_for_threshold_checkpoint_routing='NO', viewed_metrics='selfie_v1 T2', completeness=reg['xnbio']['completeness'], group='lineage groups', eligible_A='NO: no scar/melasma classes, unverified', eligible_B='NO'),
        dict(source='ACNE04 / acne04v2', images=reg['acne04v2']['images'], label_type='circle, untyped', ontology='acne (untyped)', origin='ACNE04', used_for_B0_NB1_weights='NO (used by V3 C0/A1 only)', used_for_threshold_checkpoint_routing='NO',
             viewed_metrics='phase1 test', completeness=reg['acne04v2']['completeness'], group='-', eligible_A='NO: untyped, no 8-class boxes', eligible_B='NO'),
        dict(source='MEMI-DS', images=131, label_type='mask', ontology='Flaky / Punctate', origin='MEMI zip', used_for_B0_NB1_weights='NO', used_for_threshold_checkpoint_routing='NO', viewed_metrics='NO',
             completeness='unknown', group='37 groups', eligible_A='NO: mask ontology mismatch (V3 DEFERRED_ONTOLOGY_MISMATCH)', eligible_B='NO'),
        dict(source='Kaggle tiswan14 Acne Dataset Image', images=4617, label_type='image-level', ontology='Blackheads, Cyst, Papules, Pustules, Whiteheads', origin='Kaggle', used_for_B0_NB1_weights='NO',
             used_for_threshold_checkpoint_routing='NO', viewed_metrics='NO', completeness='no lesion boxes', group='-', eligible_A='NO: image-level labels', eligible_B='NO'),
        dict(source='SCIN', images=reg['scin']['images'], label_type='case-level', ontology='case labels', origin='SCIN', used_for_B0_NB1_weights='NO', used_for_threshold_checkpoint_routing='NO',
             viewed_metrics='selfie_v1 T4', completeness='none at lesion level', group='case_id', eligible_A='NO: no lesion boxes', eligible_B='NO'),
        dict(source='test_img/', images=21, label_type='none', ontology='-', origin='local selfies/demo', used_for_B0_NB1_weights='NO', used_for_threshold_checkpoint_routing='NO', viewed_metrics='qualitative only',
             completeness='unlabelled', group='-', eligible_A='NO: no labels', eligible_B='NO'),
        dict(source='legacy phase datasets (phase1_*, phase2_*, phase3_scar_detection, detectdataskin2_screened)', images='derived', label_type='derived builds', ontology='subsets/remaps of the sources above',
             origin='same AcneDet master split / ACNE04 / DetectDataSkin-2', used_for_B0_NB1_weights='NO', used_for_threshold_checkpoint_routing='NO', viewed_metrics='phase test evaluations',
             completeness='as sources', group='as sources', eligible_A='NO: derived from the sources above, not a new cohort', eligible_B='NO'),
    ]
    return rows


def main():
    protected_check()
    assert not (RR/'cohort_lock.json').exists()
    task('C1-02', 'IN_PROGRESS', 'history audit')
    with session('cpu', 'C1-02_03_audit'):
        man = read_jsonl(MAN)
        build = read_json(DATA/'build.json')
        v1 = read_json(V1_AUDIT)
        v1t = read_json(V1_TEST)
        selfie_ov = read_json(SELFIE_OVERLAP)
        inv = inventory()
        write_csv(RR/'cohort_inventory.csv', inv, list(inv[0]))
        # ---- C1-02 history (test exposure separated from weight learning)
        b0run = read_json(ROOT/'runs/skin_multicondition_v1/skin_multicondition_v1_rr_ft_B_s42_full_20261112_01/run_manifest.json')
        anc = read_json(ROOT/'runs/skin_multicondition_v1/skin_multicondition_v1_yolo26s_A_s44_full_20261111_01/run_manifest.json')
        pool = read_json(ROOT/'reports/skin_multicondition_v1/recall_recovery_v1/finetune_pool_qa.json')
        split_of = {m['image_id']: m['split'] for m in man}
        nb1_parents = sorted({r['parent_image_id'] for r in read_jsonl(ROOT/'configs/nb1_parent_context_v1/pool_manifest.jsonl')})
        rr_parents = sorted({r['parent_image_id'] if 'parent_image_id' in r else r.get('image_id') for r in read_jsonl(DATA/'recall_recovery_v1/manifest.jsonl')} - {None})
        history = dict(
            weights=dict(
                B0=dict(lineage=['official Ultralytics YOLO26s COCO (sha 646f8bc3…)', f"{anc['run_id']} (train {anc['training_images']} / val {anc['validation_images']})", f"{b0run['run_id']} (recovery fine-tune pool)"],
                        ancestor_training_images=anc['training_images'], pool_parents=pool['parents'], pool_test_used=pool['test_used'], pool_val_used=pool['val_used_for_training'],
                        recall_recovery_manifest_parent_splits=dict(Counter(split_of.get(p, 'unknown') for p in rr_parents))),
                NB1=dict(lineage=['official Ultralytics YOLO26s COCO', 'nb1_parent_context_v1 parent/context pool'], pool_parent_splits=dict(Counter(split_of[p] for p in nb1_parents)), test_opened=False)),
            test_viewed=[dict(when='phase2 (acnedet master split test, classifier crops)', evidence=EVIDENCE['phase2_summary']),
                         dict(when='phase3 (scar detector, test once)', evidence=EVIDENCE['phase3_summary']),
                         dict(when='selfie_v1 T1 evaluations (baseline + final)', evidence=EVIDENCE['selfie_v1_final_evaluation']),
                         dict(when='V1 P20: B0 (frozen) on 45 historical test, metrics reported', evidence=EVIDENCE['V1_test_run'], test_images=v1t['test_images'], test_GT=v1t['test_GT'],
                              selection_after_test=v1t['selection_after_test'], threshold_refitting=v1t['threshold_refitting']),
                         dict(when='V2: not re-run; recorded as already viewed', evidence=EVIDENCE['V2_final_evaluation']),
                         dict(when='V3: test historical viewed; independent evaluation missing', evidence=EVIDENCE['V3_next_steps']),
                         dict(when='V4 / post-pilot / NB1 / routing: test not used (test_used false); hash only in V4', evidence='respective protocol/handoff files')],
            C1_development_used_test='NO evidence that routing/threshold/checkpoint decisions used test; test_used=false in NB1/routing; whether earlier B0 development decisions after V1 were influenced by V1 test metrics: UNKNOWN',
        )
        # ---- C1-03 overlap / lineage / ontology
        task('C1-02', 'DONE', 'data_history_audit.md, cohort_inventory.csv; 45 historical test viewed since phase2/3, selfie_v1 T1, V1 P20')
        task('C1-03', 'IN_PROGRESS', 'overlap audit')
        coco = read_json(DATA/'coco/test.json')
        val = read_json(DATA/'coco/val.json')
        train = read_json(DATA/'coco/train.json')
        test_ids = sorted(i['id'] for i in coco['images'])
        mt = {m['image_id']: m for m in man}
        assert all(mt[i]['split'] == 'test' for i in test_ids) and len(test_ids) == 45 == sum(m['split'] == 'test' for m in man)
        dev = [m for m in man if m['split'] in ('train', 'val', 'excluded')]
        img_hash = {}
        for im in coco['images']:
            p = DATA/im['file_name']
            h = sha(p)
            img_hash[im['id']] = h
            assert build['files'][im['file_name']] == h, f'build hash mismatch {im}'
            assert mt[im['id']]['sha256'] == h, f'manifest source hash mismatch {im}'
        dev_hashes = {m['sha256'] for m in dev}
        exact = sorted(i for i, h in img_hash.items() if h in dev_hashes)
        ann_exact = sorted(m['image_id'] for m in man if m['split'] == 'test' and m['annotation_sha256'] in {d['annotation_sha256'] for d in dev})
        ph = sorted((ham(mt[i]['phash64'], d['phash64']), i, d['image_id'], d['split']) for i in test_ids for d in dev)
        loose = [dict(test=i, other=o, split=s, distance=d) for d, i, o, s in ph if d <= 10]
        v1_near = [c for c in v1['near_duplicate_candidates'] if 'test' in (c['split_a'], c['split_b'])]
        groups = defaultdict(list)
        for i in test_ids:
            groups[mt[i]['group_id']].append(i)
        dev_groups = {m['group_id'] for m in dev if m['group_id']}
        group_overlap = sorted(set(groups) & dev_groups)
        lineage = [json.loads(l) for l in SELFIE_LINEAGE.read_text(encoding='utf8').splitlines() if l.strip()]
        lg_by_sha = defaultdict(set)
        role_by_lg = defaultdict(set)
        for r in lineage:
            lg_by_sha[r['sha256']].add(r['lineage_group_id'])
            role_by_lg[r['lineage_group_id']].add(r['role'])
        test_lg = {i: sorted(lg_by_sha.get(img_hash[i], [])) for i in test_ids}
        lg_roles = {g: sorted(role_by_lg[g]) for gs in test_lg.values() for g in gs}
        lineage_conflict = sorted(g for g, rs in lg_roles.items() if set(rs) - {'T1'})
        # derived data: crops/tiles/pools built only from train parents
        derived = dict(recall_recovery_parent_splits=history['weights']['B0']['recall_recovery_manifest_parent_splits'], NB1_pool_parent_splits=history['weights']['NB1']['pool_parent_splits'])
        # annotation validity / ontology (schema + counts only)
        ims = {i['id']: i for i in coco['images']}
        bad = []
        for a in coco['annotations']:
            x, y, w, h = a['bbox']
            im = ims.get(a['image_id'])
            if im is None or a['category_id'] not in range(1, 9) or not all(math.isfinite(v) for v in a['bbox']) or w <= 0 or h <= 0 or x < -1 or y < -1 or x+w > im['width']+1 or y+h > im['height']+1:
                bad.append(a['id'])
        cats_ok = [c['name'] for c in sorted(coco['categories'], key=lambda c: c['id'])] == LABELS
        ann_ns = dict(test_val_annotation_id_overlap=len({a['id'] for a in coco['annotations']} & {a['id'] for a in val['annotations']}),
                      test_train_annotation_id_overlap=len({a['id'] for a in coco['annotations']} & {a['id'] for a in train['annotations']}),
                      test_val_image_id_overlap=len(set(test_ids) & {i['id'] for i in val['images']}))
        per_class = Counter(LABELS[a['category_id']-1] for a in coco['annotations'])
        imgs_per_class = {LABELS[k]: len({a['image_id'] for a in coco['annotations'] if a['category_id'] == k+1}) for k in range(8)}
        groups_per_class = {LABELS[k]: len({mt[a['image_id']]['group_id'] for a in coco['annotations'] if a['category_id'] == k+1}) for k in range(8)}
        sizes = Counter(size_bin([a['bbox'][0], a['bbox'][1], a['bbox'][0]+a['bbox'][2], a['bbox'][1]+a['bbox'][3]], ims[a['image_id']]) for a in coco['annotations'])
        empty = [i for i in test_ids if not any(a['image_id'] == i for a in coco['annotations'])]
        overlap = dict(at=now(), cohort='historical test 45', exact_image_sha256_overlap_with_train_val_excluded=exact, exact_annotation_file_overlap=ann_exact,
                       phash=dict(min_distance_to_dev=ph[0][0], pairs_le4=[x for x in loose if x['distance'] <= 4], pairs_le10_count=len(loose), pairs_le10=loose,
                                  V1_audit_near_duplicates_involving_test=v1_near,
                                  interpretation='No pair at the V1/selfie_v1 "sure" threshold (<=4). Loose pairs (5..10) were already passed through selfie_v1 lineage union (pHash loose + NCC); see lineage below. Not re-reviewed by face; no identity inference.'),
                       inferred_groups=dict(test_groups={g: v for g, v in sorted(groups.items())}, overlap_with_dev_groups=group_overlap, group_verified=False),
                       selfie_v1_lineage=dict(file=str(SELFIE_LINEAGE), sha256=sha(SELFIE_LINEAGE), test_images_found=sum(bool(v) for v in test_lg.values()), lineage_groups=sorted({g for v in test_lg.values() for g in v}),
                                              roles_of_those_groups=lg_roles, groups_with_non_T1_roles=lineage_conflict, global_groups_spanning_roles=selfie_ov['groups_spanning_roles']),
                       derived_data_parents=derived, annotation_checks=dict(invalid_annotation_ids=bad, categories_match_8_classes=cats_ok, empty_images=empty, **ann_ns),
                       ontology='COCO category 1..8 == internal 0..7 (closed_comedo..hypertrophic_scar); nevus/other omitted from export (not negatives)')
        write_json(RR/'overlap_audit.json', overlap)
        clean = not exact and not ann_exact and not overlap['phash']['pairs_le4'] and not group_overlap and not lineage_conflict and not bad and cats_ok \
            and all(v.get('test', 0) == 0 for v in derived.values()) and not any(ann_ns.values())
        branch = 'B' if clean else 'NO_ELIGIBLE_COHORT'
        decision = dict(at=now(), branch=branch, evidence_type='B_retrospective_historical_test' if clean else None,
                        branch_A=dict(eligible_sources=[], reason='No project dataset meets all A conditions: the only 8-class box set outside train/val is the historical test (viewed since phase2/3, selfie_v1 T1 and V1 P20); other sources lack the 8-class box ontology (no melasma/atrophic/hypertrophic subtypes), have unverified labels/unknown completeness, or were evaluated before; image 40 has an unresolved group.'),
                        branch_B=dict(eligible=clean, conditions=dict(labels_compatible=cats_ok and not bad, no_exact_overlap=not exact and not ann_exact, no_sure_phash=not overlap['phash']['pairs_le4'],
                                                                      no_inferred_group_overlap=not group_overlap, selfie_lineage_no_cross_role=not lineage_conflict, derived_data_train_only=all(v.get('test', 0) == 0 for v in derived.values()))),
                        chosen_before_metrics=True, C1_cohort_metrics_seen=False, both_sets_scored=False,
                        naming='retrospective comparison on the historical test; NOT a new independent confirmation; test was viewed in earlier rounds')
        write_json(RR/'branch_decision.json', decision)
        manifest_lines = {m['image_id']: m for m in man}
        cohort_hash = hashlib.sha256(json.dumps(dict(ids=test_ids, images=img_hash, ann=sha(DATA/'coco/test.json')), sort_keys=True).encode()).hexdigest()
        lock = dict(at=now(), branch=branch, source='datasets/skin_multicondition_v1/coco/test.json (canonical historical test, all 45 images, no filtering)',
                    image_ids=test_ids, images={str(i): dict(file=ims[i]['file_name'], sha256=img_hash[i], width=ims[i]['width'], height=ims[i]['height'], group_id=manifest_lines[i]['group_id']) for i in test_ids},
                    annotation_file=dict(path=str(DATA/'coco/test.json'), sha256=sha(DATA/'coco/test.json'), equals_build=build['files']['coco/test.json'] == sha(DATA/'coco/test.json'),
                                         equals_B0_bundle_test_hash=read_json(ROOT/'models/candidates/skin_multicondition_v1_rr1/bundle.json')['test_annotations_sha256'] == sha(DATA/'coco/test.json')),
                    split_lineage=dict(manifest_sha256=sha(MAN), master_split_sha256=build['master_split_sha256'], build_sha256=sha(DATA/'build.json'), selfie_lineage_sha256=sha(SELFIE_LINEAGE)),
                    cohort_sha256=cohort_hash, counts=dict(images=len(test_ids), GT=len(coco['annotations']), per_class=dict(per_class), images_per_class=imgs_per_class, groups_per_class=groups_per_class,
                                                            size_bins=dict(sizes), tiny_lt8px=sizes.get('lt8px', 0), empty_images=len(empty)),
                    groups=dict(n=len(groups), unit='inferred source groups (acnedet_inferred_*), not verified patients', members={g: v for g, v in sorted(groups.items())}),
                    limitations=['historical test viewed in phase2/phase3, selfie_v1 T1 and V1 P20 (B0 metrics reported); this is retrospective evidence, not new independent confirmation',
                                 'same source/domain as train/val (AcneDet author clinical photos); not selfie / out-of-domain',
                                 'inferred groups only (8); independence asserted at audited image/source-group level, not patient level',
                                 'annotation completeness source-stated, not independently verified; FP vs source labels may include unlabelled lesions',
                                 'nevus/other omitted from export, not verified negatives'],
                    label_reads='schema/count/overlap only before lock; no TP/FP computed; no image selected by prediction')
        write_json(RR/'cohort_lock.json', lock)
        md = render_md(history, inv, overlap, decision, lock)
        (RR/'data_history_audit.md').write_text(md, encoding='utf-8')
    task('C1-03', 'DONE' if clean else 'DONE', f'branch={branch}; overlap_audit.json, cohort_lock.json, branch_decision.json')
    print('BRANCH', branch, 'min pHash', ph[0][0], 'loose', len(loose), 'groups', len(groups), flush=True)


def render_md(h, inv, ov, dec, lock):
    L = ['# Audit lịch sử dữ liệu — C1 verification', '', f"Tạo lúc {now()}. Chỉ đọc manifest/báo cáo; không quét ảnh toàn ổ, không tải dữ liệu, chưa mở prediction hay metric C1 trên cohort.", '',
         '## 1. Test lịch sử đã được xem', '', 'Ảnh test 45 (AcneDet master split) đã được dùng để chấm/xem kết quả ở:', '']
    L += [f"- {t['when']} — `{t['evidence']}`" for t in h['test_viewed']]
    L += ['', 'Vì vậy **45 ảnh test không phải tập độc lập mới**. `test_used: false` của NB1/routing chỉ nói các run đó không dùng test.', '',
          '## 2. Tách hai câu hỏi', '', '| Câu hỏi | Trả lời | Bằng chứng |', '|---|---|---|',
          f"| Ảnh test có từng dùng để học weights B0/NB1? | Không | B0: {' → '.join(h['weights']['B0']['lineage'])}; pool fine-tune {h['weights']['B0']['pool_parents']} parent, test_used={h['weights']['B0']['pool_test_used']}; NB1 parent split {h['weights']['NB1']['pool_parent_splits']} |",
          '| Kết quả test có từng được xem trong phát triển? | Có (phase2/3, selfie_v1 T1, V1 P20 với chính B0) | mục 1 |',
          f"| Quyết định routing/ngưỡng/checkpoint của C1 có dùng test? | Không có bằng chứng dùng; ảnh hưởng gián tiếp của số test V1 lên các quyết định sau V1: **UNKNOWN** | {h['C1_development_used_test']} |", '',
          '## 3. Inventory nguồn', '', 'Chi tiết: `cohort_inventory.csv`.', '', '| Nguồn | Ảnh | Nhãn | Nhánh A | Nhánh B |', '|---|---:|---|---|---|']
    L += [f"| {r['source']} | {r['images']} | {r['label_type']} | {r['eligible_A']} | {r['eligible_B']} |" for r in inv]
    p = ov['phash']
    L += ['', '## 4. Overlap / lineage (45 test vs train/val/excluded)', '',
          f"- SHA256 ảnh trùng: {len(ov['exact_image_sha256_overlap_with_train_val_excluded'])}; annotation file trùng: {len(ov['exact_annotation_file_overlap'])}.",
          f"- pHash: khoảng cách nhỏ nhất {p['min_distance_to_dev']}; cặp ≤4: {len(p['pairs_le4'])}; cặp 5–10 (loose): {p['pairs_le10_count']} — đã đi qua lineage union của selfie_v1 (pHash loose + NCC), không nhóm nào vượt vai trò ({ov['selfie_v1_lineage']['global_groups_spanning_roles']}); các lineage group chứa ảnh test chỉ có vai trò {sorted({r for v in ov['selfie_v1_lineage']['roles_of_those_groups'].values() for r in v})}.",
          f"- V1 audit near-duplicate (≤4) dính test: {len(p['V1_audit_near_duplicates_involving_test'])}.",
          f"- Inferred group test: {len(ov['inferred_groups']['test_groups'])}; trùng group train/val: {len(ov['inferred_groups']['overlap_with_dev_groups'])}; group_verified=false.",
          f"- Dữ liệu dẫn xuất (tile/crop/pool) chỉ từ parent train: recall-recovery {ov['derived_data_parents']['recall_recovery_parent_splits']}, NB1 {ov['derived_data_parents']['NB1_pool_parent_splits']}.",
          f"- Annotation: invalid {len(ov['annotation_checks']['invalid_annotation_ids'])}, 8 lớp khớp={ov['annotation_checks']['categories_match_8_classes']}, ảnh rỗng {len(ov['annotation_checks']['empty_images'])}; trùng ID annotation/ảnh với val/train: {ov['annotation_checks']['test_val_annotation_id_overlap']}/{ov['annotation_checks']['test_train_annotation_id_overlap']}/{ov['annotation_checks']['test_val_image_id_overlap']}.",
          '', '## 5. Quyết định nhánh', '', f"**Nhánh {dec['branch']}** — {dec['naming']}.", '', f"Lý do không có A: {dec['branch_A']['reason']}", '',
          f"Cohort khóa: {lock['counts']['images']} ảnh, {lock['counts']['GT']} GT, {lock['groups']['n']} inferred group, tiny<8px {lock['counts']['tiny_lt8px']}. Theo lớp: {lock['counts']['per_class']}.", '',
          'Hạn chế: ' + '; '.join(lock['limitations']) + '.', '']
    return '\n'.join(L)


if __name__ == '__main__':
    main()
