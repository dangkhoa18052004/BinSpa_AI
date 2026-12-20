"""F2-01: lock inputs (B0/NB1/C1/FT1, data, FT2 pool/schedule byte copies, evaluator), FT2 protocol with data evidence, recipe diff vs FT1,
and DATA_DESIGN_CLARIFICATIONS.md (two clarifications about the design round; design reports left untouched)."""
import difflib
import shutil
from .common import *

EVAL_FILES = ['scripts/skin_multicondition_v1/evaluation/evaluator.py', 'scripts/skin_multicondition_v1/error_analysis.py', 'scripts/skin_multicondition_v1/recall_recovery.py',
              'scripts/skin_multicondition_v1/adapters/records.py', 'scripts/skin_multicondition_v2/inference.py', 'scripts/skin_multicondition_v4/cache.py',
              'scripts/skin_multicondition_v4/objective.py', 'scripts/skin_multicondition_v4/gates.py', 'scripts/full_train_lr_pilot_v1/search.py', 'scripts/full_train_lr_pilot_v1/infer.py',
              'scripts/optimization_stability_diagnostic/precision_v1/inference.py', 'scripts/post_pilot_inference_audit_v1/engine.py', 'scripts/post_pilot_inference_audit_v1/grid.py']
REUSED = ['scripts/nb1_parent_context_v1/data.py', 'scripts/nb1_parent_context_v1/engine.py', 'scripts/nb1_parent_context_v1/common.py', 'scripts/nb1_parent_context_v1/checks.py',
          'scripts/nb1_parent_context_v1/schedule.py', 'scripts/b0_ft_nb1_v1/engine.py', 'scripts/b0_ft_nb1_v1/common.py']

DECISION = dict(
    protected_loss_vs_B0='merged_held40: recall nodule < B0, or recall hypertrophic < B0, or recall atrophic < B0 - 0.01 (same definition as FT1 decide())',
    no_improvement='merged_held40: FT2 not better than B0 AND not better than FT1 on any of recall, tiny recall, precision, FP/image (lower better)',
    rows=[dict(row=1, condition='legacy gate PASS and C1 relation OBSERVED_DOMINANCE_OVER_C1 or MATCHED_C1_OBSERVED', action='KEEP_FT2_AS_SINGLE_DETECTOR_CANDIDATE_PROPOSE_CONFIRMATION'),
          dict(row=2, condition='legacy gate PASS, other C1 relation', action='KEEP_FT2_AND_C1_AS_CANDIDATES'),
          dict(row=4, condition='legacy gate not PASS and (protected loss vs B0 or no improvement)', action='CLOSE_FT2_MANIFEST_HYPOTHESIS_ONE_SEED'),
          dict(row=3, condition='legacy gate not PASS, no protected loss, C1 relation TRADEOFF_WITH_C1 or OBSERVED_DOMINANCE_OVER_C1', action='REPORT_RESEARCH_IMPROVEMENT_KEEP_B0_SERVING_AND_C1_CANDIDATE'),
          dict(row=4, condition='otherwise', action='CLOSE_FT2_MANIFEST_HYPOTHESIS_ONE_SEED'),
          dict(row=5, condition='QA/parity/resource failure before a valid run', action='INCOMPLETE_TECHNICAL / INCOMPLETE_RESOURCE (no model quality verdict)')],
    order='rows evaluated top to bottom exactly as listed (same order as FT1 decide())',
    manifest_effect_vs_FT1=dict(
        per_metric='FT2 - FT1 deltas for recall, tiny, precision, FP/image, AP50-95, macro acne recall, macro-F1, per-class recall/precision; both scopes; GT gain/loss by annotation ID; paired bootstrap',
        protected_recovery='per class nodule/hypertrophic/atrophic/melasma: RECOVERED_VS_FT1 if FT2 recall > FT1 in both full40_refit and merged_held40; NOT_RECOVERED if <= in both; MIXED otherwise',
        level_vs_B0='per protected class: AT_OR_ABOVE_B0 if merged_held40 recall >= B0 (atrophic: >= B0 - 0.01), else BELOW_B0; C1 equals B0 on these classes by routing, reported too',
        caution='an improvement over FT1 that stays below B0/C1 on a protected class is reported as such and never as success (e.g. nodule 9 -> 12/32 is still below 17/32)'))


def clarifications():
    rules = read_json(DC/'design_rules.json')
    comp = read_json(DR/'comparison.json')
    cand = read_json(DR/'candidates_per_GT.json')
    crit = comp['criteria']
    passed = all(crit[k]['pass_'] for k in ['protected_increase', 'no_loss', 'labels', 'repetition']) and all(v['pass_'] for v in crit['concentration'].values())
    L = ['# Làm rõ hai điểm của vòng thiết kế FT2 (ft2_coverage_design_v1)', '',
         'Tài liệu mới của vòng FT2. Báo cáo và artifact của vòng thiết kế **giữ nguyên**, không sửa nhãn trạng thái và không đổi tiêu chí.', '',
         '## 1. Quy tắc trạng thái trong `design_rules.json` so với câu chữ ở báo cáo cuối', '',
         f"- `design_rules.json` (khóa trước khi tạo pool, sha `{sha(DC/'design_rules.json')[:12]}…`) ghi: " + '; '.join(f'`{s}`' for s in rules['promising_criteria']['status']) + '.',
         f"- Năm tiêu chí khai báo trước **đều đạt** (`comparison.json`): tăng nodule/hypertrophic {crit['protected_increase']['nodule']} / {crit['protected_increase']['hypertrophic']}; mất context {crit['no_loss']['lost_context_GT']}; "
         f"tỷ lệ GT bị cắt {crit['labels']['clipped_fraction_old']:.4f} → {crit['labels']['clipped_fraction_new']:.4f}; top-10 parent nodule {crit['concentration']['nodule']['old']:.3f} → {crit['concentration']['nodule']['new']:.3f}, "
         f"hypertrophic {crit['concentration']['hypertrophic_scar']['old']:.3f} → {crit['concentration']['hypertrophic_scar']['new']:.3f}; tile dùng ít nhất {crit['repetition']['min_tile_use_new']}, fallback {crit['repetition']['fallback_parents_old']} → {crit['repetition']['fallback_parents_new']}. Tất cả đạt: {passed}.",
         '- Nếu đọc đúng chữ của `design_rules.json`, trạng thái sẽ là `DATA_DESIGN_PROMISING`.',
         '- Code so sánh (`scripts/ft2_coverage_design_v1/compare.py`) lại áp một quy tắc **chặt hơn**: chỉ PROMISING khi đạt mọi tiêu chí **và không có đánh đổi nào được liệt kê**; trung vị exposure context/GT giảm ở mọi lớp nên ra `DATA_DESIGN_TRADEOFF`. '
         'Điều kiện "không có đánh đổi" này không nằm trong `design_rules.json` đã khóa; nó chỉ được ghi ở `comparison.json` (trường `note`) và ở báo cáo cuối ("PROMISING chỉ khi đạt mọi tiêu chí và không có đánh đổi được liệt kê").',
         '- Vì vậy hai văn bản không khớp nhau. Vòng FT2 **không đổi nhãn cũ** (không biến kết quả cũ thành PROMISING). Bản chất được ghi rõ: tiêu chí dữ liệu khai báo trước đều đạt; đánh đổi về exposure/GT và tập trung parent của hypertrophic vẫn tồn tại.',
         '- `DATA_DESIGN_TRADEOFF` (hay PROMISING) là nhãn của **thiết kế dữ liệu**, không phải kết quả chất lượng model. Chất lượng FT2 chỉ được kết luận từ run và đánh giá của vòng này.', '',
         '## 2. Phạm vi của "không tìm được cửa sổ hợp lệ"', '',
         f"- Trong `GT_COVERAGE_TRANSITIONS.csv`, nhãn `zero_valid_window` (ví dụ {comp['still_full_only'].get('nodule|zero_valid_window', 0)} nodule, {comp['still_full_only'].get('hypertrophic_scar|zero_valid_window', 0)} hypertrophic, "
         f"{comp['still_full_only'].get('atrophic_scar|zero_valid_window', 0)} atrophic, {comp['still_full_only'].get('melasma|zero_valid_window', 0)} melasma) nghĩa là: **trong không gian đã khảo sát** không có ứng viên nào vừa hợp lệ vừa chứa trọn GT. Tổng số GT có 0 ứng viên: {cand['GT_with_zero_candidates']}.",
         f"- Không gian đã khảo sát: cửa sổ vuông {rules['window']['size']} px nằm trọn trong ảnh, góc trên trái trên lưới bước 64 px cộng vị trí sát mép phải/dưới (`{rules['candidates']['grid']}`).",
         f"- Điều kiện: chính sách nhãn biên giữ nguyên (`{rules['boundary']['rule']}`); một ứng viên chỉ được tính cho một GT khi GT **nằm trọn** trong cửa sổ (retained = 1).",
         '- Điều này **không chứng minh** mọi vị trí cửa sổ 1920 đều bất khả thi. Chưa xét: vị trí lệch lưới 1–63 px; trường hợp GT thấy ≥ 50% nhưng không trọn; cửa sổ chạm vượt mép ảnh có padding; kích thước/tỷ lệ khác.',
         '- Vòng FT2 không mở thêm vòng tối ưu pool để đạt coverage 100% và không nới chính sách nhãn biên; pool/lịch dùng đúng bản đã khóa.', '']
    (RF/'DATA_DESIGN_CLARIFICATIONS.md').write_text('\n'.join(L), encoding='utf-8')
    return dict(design_rules_status_text=rules['promising_criteria']['status'], all_predeclared_criteria_pass=passed, literal_rules_status='DATA_DESIGN_PROMISING' if passed else 'DATA_DESIGN_TRADEOFF',
                recorded_status=comp['status'], implemented_rule='compare.py: PROMISING only if all criteria pass AND no listed trade-offs (not in locked design_rules.json)',
                tradeoffs=comp['tradeoffs'], hypertrophic_top10_parent_share=crit['concentration']['hypertrophic_scar'], criteria=crit,
                zero_valid_window_scope='64-px grid + edge-aligned positions; square 1920 inside image; GT counted only if fully inside; boundary policy unchanged; not a proof for every 1920 position',
                label_meaning='DATA_DESIGN_TRADEOFF is a data-design label, not a model-quality result', old_reports_modified=False)


def main():
    assert (RF/'preflight.json').exists() and not (CF/'protocol.json').exists()
    task('F2-01', 'IN_PROGRESS', 'lock')
    with session('cpu', 'F2-01_lock'):
        bad = {p: sha(ROOT/p) for p, h in EXPECTED.items() if sha(ROOT/p) != h}
        assert not bad, bad
        for f in ['pool_manifest.jsonl', 'sample_order.jsonl']:
            shutil.copyfile(DC/f, CF/f)
            assert sha(CF/f) == sha(DC/f)
        assert sha(CF/'pool_manifest.jsonl') == POOL_SHA and sha(CF/'sample_order.jsonl') == ORDER_SHA
        evidence = clarifications()
        ft1p = read_json(FT1C/'protocol.json')
        rules = read_json(DC/'design_rules.json')
        ss = read_json(DR/'schedule_summary.json')
        c1p = read_json(C1C)
        protocol = dict(
            at=now(), version=VERSION, request='user prompt: full FT2 experiment with shifted_context_v1 (prepare -> QA -> lock -> train -> evaluate -> report)',
            candidate='FT2: one 8-class detector, B0 init + FT1 recipe + shifted_context_v1 pool/schedule', hypothesis='wider context coverage (nodule/hypertrophic) vs FT1 manifest, everything else equal',
            controls=dict(direct='FT1 (same init, recipe, budget; NB1 pool/order)', quality_marks=['B0 (served)', 'C1 (B0+NB1 routed research benchmark)'], reference='NB1'),
            seed=SEED, runs=1, init=dict(ft1p['init'], note='fresh from B0; never from FT1, NB1 or dry-run weights'),
            source_FT1_protocol=dict(path=str(FT1C/'protocol.json'), sha256=sha(FT1C/'protocol.json')),
            data=dict({k: v for k, v in ft1p['data'].items() if k not in ('pool', 'order')},
                      pool=dict(path=str(CF/'pool_manifest.jsonl'), sha256=sha(CF/'pool_manifest.jsonl'), source=str(DC/'pool_manifest.jsonl'), byte_copy=True,
                                design_lock_sha256=read_json(DR/'design_lock.json')['pool_sha256'], views=1585, shifted_windows=464, P0_tiles=931, full=190),
                      order=dict(path=str(CF/'sample_order.jsonl'), sha256=sha(CF/'sample_order.jsonl'), source=str(DC/'sample_order.jsonl'), byte_copy=True,
                                 schedule_summary_sha256=ss['order_sha256'], regenerated=False, generator=ss['generator'])),
            pool=dict(ft1p['pool'], context='931 P0 tile1920 windows (unchanged) + 464 shifted 1920 windows (design shifted_context_v1, train labels only)', design_rules=dict(path=str(DC/'design_rules.json'), sha256=sha(DC/'design_rules.json')),
                      fallback='1 parent (276) without any safe window: context slots = full repeated, FULL_FALLBACK_NO_SAFE_TILE'),
            schedule=dict(ft1p['schedule'], same_parent_microbatches=ss['same_parent_microbatches'], collision_repairs=ss['collision_repairs'], note='same generator/seed rule as NB1/FT1; only the pool differs'),
            recipe=ft1p['recipe'], augmentation=ft1p['augmentation'], inference=ft1p['inference'],
            only_change_vs_FT1='pool_manifest.jsonl + sample_order.jsonl (shifted_context_v1); init, recipe, LR schedule, loss, optimizer, augmentation, resize, budget, inference, evaluation unchanged',
            not_added=['boundary policy relaxation', 'small crops', 'ignore regions', 'class weighting', 'classifier', 'KD', 'pseudo-labels', 'extra epochs/seeds/checkpoints'],
            data_evidence=dict(all_predeclared_data_criteria_pass=evidence['all_predeclared_criteria_pass'], tradeoffs_persist=evidence['tradeoffs'],
                               hypertrophic_parent_concentration=evidence['hypertrophic_top10_parent_share'], design_status_recorded=evidence['recorded_status'],
                               design_status_note='DATA_DESIGN_TRADEOFF is a data-design label, not a model-quality result; see reports/ft2_shifted_context_v1/DATA_DESIGN_CLARIFICATIONS.md (status-rule wording mismatch; zero-valid-window scope)',
                               residual_full_only='12 nodule / 12 hypertrophic / 229 atrophic / 108 melasma GT without a valid intact window in the searched grid (not a proof of infeasibility)'),
            evaluation=dict(ft1p['evaluation'], models=['B0', 'NB1_EMA60', 'C1', 'FT1', 'FT2'], C1_pipeline=c1p['pipeline'],
                            threshold_search='FT2 only (full40 + 8 folds, same algorithm/objective/tie-break/budget as FT1); B0/NB1/C1/FT1 results reused with provenance',
                            axes=['A legacy gate vs B0 (4 comparisons, gates.py unchanged)', 'B relation to C1 (FT1 plan 8.3 rules, eps 1e-12)', 'C FT2 vs FT1 (manifest effect)'],
                            scopes=['full40_fixed', 'full40_refit', 'merged_held40 (primary development analysis)']),
            decision=DECISION, primary='EMA after epoch 60; live technical only; no epoch 20/40 scoring', test='historical 45 not used (no inference, no thresholds, no mining)',
            budget=dict(GPU_hours=4, CPU_hours=4, artifact_GiB=6, reserve_GiB=15, dryrun_updates_max=50, main_runs=1))
        write_json(CF/'protocol.json', protocol)
        lines = lambda p: (ROOT/p).read_text(encoding='utf8').splitlines()
        train_diff = list(difflib.unified_diff(lines('scripts/b0_ft_nb1_v1/train.py'), lines('scripts/ft2_shifted_context_v1/train.py'), 'FT1/train.py', 'FT2/train.py', lineterm='', n=0))
        pool_old = {r['id']: r for r in read_jsonl(FT1C/'pool_manifest.jsonl')}
        pool_new = read_jsonl(CF/'pool_manifest.jsonl')
        old_same = all({k: v for k, v in r.items() if k != 'origin'} == pool_old[r['id']] for r in pool_new if r['id'] in pool_old)
        write_json(RF/'recipe_diff.json', dict(
            at=now(),
            algorithmic_changes=[dict(item='pool + schedule', FT1=f"NB1 pool {sha(FT1C/'pool_manifest.jsonl')[:12]} (1,121 views: 190 full + 931 P0 tiles) / order {sha(FT1C/'sample_order.jsonl')[:12]}",
                                      FT2=f"shifted_context_v1 pool {POOL_SHA[:12]} (1,585 views: 190 full + 931 P0 tiles unchanged + 464 shifted windows) / order {ORDER_SHA[:12]} (same generator, 45,600 inputs)")],
            pool_old_views_identical=old_same, old_view_ids_all_present=set(pool_old) <= {r['id'] for r in pool_new},
            unchanged=dict(init='FT1Engine/build_model imported from scripts/b0_ft_nb1_v1/engine.py (same code object): B0 ema 708/708 strict', data_pipeline='scripts/nb1_parent_context_v1/data.py (same code object)',
                           optimizer_scheduler_scaler_criterion_EMA='FT1Engine.__init__ (same code object)', window_and_end_epoch='NB1 Engine (inherited)', train_args='NB1 train_args()',
                           export='NB1 export()', schedule_generator='scripts/nb1_parent_context_v1/schedule.generate (run in the design round; order byte-copied, not regenerated)',
                           budget='190 parents, 1 full + 3 context per parent per epoch, 60 epochs, 45,600 inputs, 5,700 updates', inference_evaluation='P0, val40, same search/folds/evaluator/gates'),
            non_algorithmic=['paths: configs/runs/reports ft2_shifted_context_v1', 'checkpoint metadata adds pool_sha256 and run=FT2; restore refuses non-FT2 checkpoints',
                             f'RAM cache limit {CACHE_GiB} GiB (FT1 7 GiB) so the larger pool stays resident; content and order unchanged', 'task IDs F2-05/F2-07',
                             'dry-run summary reports old/shift view counts and median s/update'],
            train_py_unified_diff=train_diff, engine='scripts/ft2_shifted_context_v1/engine.py: subclass of FT1Engine; save/restore re-implemented for FT2 hashes/paths only'))
        il_ft1 = read_json(FT1R/'input_lock.json')
        write_json(RF/'input_lock.json', dict(
            at=now(), hashes={p: sha(ROOT/p) for p in EXPECTED}, expected=EXPECTED, all_equal=True,
            B0=dict(path=str(B0), sha256=B0_SHA, role='served model; init source; quality mark'), NB1=dict(path=str(NB1), sha256=NB1_SHA, role='reference; not retrained'),
            FT1=dict(path=str(FT1), sha256=FT1_SHA, predictions=str(FT1_REC), predictions_sha256=sha(FT1_REC), thresholds={p.parent.name: sha(p) for p in sorted((FT1R/'threshold_search').glob('FT1_*/result.json'))},
                     protocol_sha256=FT1_PROTOCOL_SHA, role='direct control (same init/recipe/budget, NB1 pool); not retrained'),
            C1=il_ft1['C1'], references=il_ft1['references'], evaluator_code={f: sha(ROOT/f) for f in EVAL_FILES}, reused_code={f: sha(ROOT/f) for f in REUSED},
            FT1_training_lock_code={f: h for f, h in read_json(FT1R/'training_lock.json')['hashes'].items() if f.startswith('scripts/')},
            FT1_code_unchanged_since_run={f: sha(ROOT/f) == h for f, h in read_json(FT1R/'training_lock.json')['hashes'].items() if f.startswith('scripts/')},
            evaluator_unchanged_since_FT1={f: sha(ROOT/f) == h for f, h in read_json(FT1R/'evaluation_lock.json')['evaluator_code'].items()},
            data_evidence=evidence, test_used=False))
        il = read_json(RF/'input_lock.json')
        assert all(il['FT1_code_unchanged_since_run'].values()) and all(il['evaluator_unchanged_since_FT1'].values()), 'FT1 training/evaluator code changed since FT1'
        assert old_same
    task('F2-01', 'DONE', f"protocol.json ({sha(CF/'protocol.json')[:12]}), input_lock.json, recipe_diff.json (only pool/schedule differ), pool/order byte copies, DATA_DESIGN_CLARIFICATIONS.md")
    print('LOCK', sha(CF/'protocol.json'), len(train_diff), evidence['literal_rules_status'], evidence['recorded_status'], flush=True)


if __name__ == '__main__':
    main()
