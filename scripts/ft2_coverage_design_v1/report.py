"""D-07: DATA_DESIGN.md, FINAL_REPORT.md, NEXT_ACTION.md, FT2_TRAIN_DESIGN.md, handoff; records the direct panel review."""
from .common import *

F = lambda x, n=3: '—' if x is None else (f'{x:.{n}f}' if isinstance(x, float) else str(x))
REVIEW = ('Viewed directly: boxes sit on visible lesions in every shifted view; added nodule (red) and hypertrophic (magenta) GT appear inside shifted windows (shift_2_0, shift_3_0, shift_201_0, shift_202_0); '
          'edge GT kept with clipped boxes at >= 50% visibility (shift_2_1 bottom/right); largest GT (tall atrophic box at the right edge of shift_201_0) fully inside; former fallback parent 202 now has context '
          'with dense hypertrophic/atrophic GT; parent 276 remains full fallback (rendered with affine + grey letterbox). No label edited; no prediction used.')


def main():
    protected_check()
    qa = read_json(RD/'GEOMETRY_QA.json')
    qa.update(visual_review=dict(status='REVIEWED', at=now(), notes=REVIEW))
    write_json(RD/'GEOMETRY_QA.json', qa)
    task('D-06', 'DONE', f"GEOMETRY_QA.json {qa['status']} (roundtrip {qa['roundtrip_max_source_px_new_windows']:.1e}px, lineage OK, old views unchanged); panel reviewed")
    with session('D-07_report'):
        c = read_json(RD/'comparison.json')
        rules = read_json(CD/'design_rules.json')
        sch = read_json(RD/'schedule_summary.json')
        rep = read_json(RD/'old_coverage_reproduction.json')
        lock = read_json(RD/'design_lock.json')
        ro, rn = c['per_class']['old'], c['per_class']['new']
        so, sn = c['structure']['old'], c['structure']['new']
        tb = c['transitions_by_class']
        st = c['status']
        table = ['| Lớp | GT | Context cũ → mới (unique) | Tỷ lệ | Chỉ full cũ → mới | Parent/group đóng góp cũ → mới | Exposure context tổng | Trung vị exposure/GT thấy (p10–p90) cũ → mới | Top-10 parent share |',
                 '|---|---:|---|---|---|---|---|---|---|']
        for a, b in zip(ro, rn):
            table.append(f"| {a['label']} | {a['GT']} | {a['context_unique']} → **{b['context_unique']}** | {F(a['context_fraction'])} → {F(b['context_fraction'])} | {a['full_only']} → {b['full_only']} | "
                         f"{a['parents_contributing_context']}/{a['groups_contributing_context']} → {b['parents_contributing_context']}/{b['groups_contributing_context']} | {a['context_exposures']} → {b['context_exposures']} | "
                         f"{F(a['exposures_per_seen_GT_median'], 0)} ({F(a['exposures_per_seen_GT_p10'], 0)}–{F(a['exposures_per_seen_GT_p90'], 0)}) → {F(b['exposures_per_seen_GT_median'], 0)} ({F(b['exposures_per_seen_GT_p10'], 0)}–{F(b['exposures_per_seen_GT_p90'], 0)}) | {F(a['top10_parent_share'])} → {F(b['top10_parent_share'])} |")
        size = ['| Lớp | Cạnh dài trung vị GT thấy trong context (px, view tile 1280) cũ → mới | GT chỉ full: cạnh dài trung vị (px, view full) cũ → mới |', '|---|---|---|']
        for a, b in zip(ro, rn):
            size.append(f"| {a['label']} | {F(a['seen_GT_tile_view_long_side_median_px'], 1)} → {F(b['seen_GT_tile_view_long_side_median_px'], 1)} | {F(a['full_only_full_view_long_side_median_px'], 1)} → {F(b['full_only_full_view_long_side_median_px'], 1)} |")
        crit = c['criteria']
        still = c['still_full_only']
        D = ['# DATA_DESIGN — FT2 context pool (shifted_context_v1)', '',
             f"Quy tắc khóa trước khi tạo pool: `configs/{VERSION}/design_rules.json` (sha `{lock['rules_sha256'][:12]}…`, ghi lúc {read_json(RD/'design_lock.json')['at'][:19]}); pool tạo sau đó (sha `{lock['pool_sha256'][:12]}…`).", '',
             '## 1. Vấn đề đo được (tái lập pool NB1/FT1)', '',
             f"- Tái lập đúng: nodule {rep['checks']['nodule_context'][0]}/{rep['checks']['nodule_context'][1]}, hypertrophic {rep['checks']['hypertrophic_context'][0]}/{rep['checks']['hypertrophic_context'][1]} GT có trong tile context; {rep['checks']['excluded_tiles'][0]}/{rep['checks']['excluded_tiles'][1]} tile P0 bị loại nguyên vì nhãn biên; mỗi tile dùng {rep['checks']['tile_use_range'][0]}–{rep['checks']['tile_use_range'][1]} lần.",
             '- Lưới P0 cố định (bước 1440 px) cắt ngang tổn thương dày đặc (~110 GT/ảnh): GT chưa có context chủ yếu vì **mọi tile P0 chứa nó đều bị loại do GT khác bị cắt <50%**; phần còn lại thuộc 5 parent full fallback. Chi tiết theo annotation ID: `old_GT_coverage.csv` (lý do, lớp chặn, kích thước sau resize, exposure, ảnh nguồn).',
             '- Context chỉ tính tile ở slot context; full fallback trong slot context được đếm riêng, không cộng vào coverage tile.', '',
             '## 2. Quy tắc thiết kế (đã khóa)', '',
             f"- Cửa sổ: {TILE}×{TILE}, nằm trong ảnh, không pad; resize/letterbox giữ nguyên `data.py` NB1 (context không affine). Inference P0 không đổi, không cần GT.",
             f"- Giữ nguyên 190 full + 931 tile P0 cũ (id/window/nhãn không đổi). Thêm cửa sổ `shift_<parent>_<k>`.",
             f"- Ứng viên: lưới {rules['candidates']['grid']}. Một ứng viên chỉ được tính cho GT nằm trọn trong cửa sổ.",
             f"- Nhãn biên (không nới): {rules['boundary']['rule']}.",
             f"- Trùng: {rules['duplicates']}. Biên ảnh: {rules['border']}. GT lớn: {rules['large_GT']} (thực tế 0; GT lớn nhất trong cửa sổ mới {qa['largest_GT_side_in_new_windows_px']:.0f} px).",
             f"- Chọn: {rules['selection']['greedy']}; tie-break {rules['selection']['tie_break']}; dừng khi {rules['selection']['stop']}.",
             f"- Giới hạn: ≤{rules['caps']['new_windows_per_parent']} cửa sổ mới/parent, ≤{rules['caps']['tiles_per_parent_total']} tile/parent.",
             f"- Lịch: {rules['schedule']}.", '',
             '## 3. Kết quả pool và lịch', '',
             f"- Pool: {sn['tiles']} tile ({sn['tiles']-so['tiles']} cửa sổ dịch mới) + 190 full; tile/parent {so['tiles_per_parent']['median']:.0f} → {sn['tiles_per_parent']['median']:.0f} (trung vị), max {sn['tiles_per_parent']['max']}; parent full fallback {len(so['parents_full_fallback'])} → {len(sn['parents_full_fallback'])} ({sn['parents_full_fallback']}); parent <3 tile {so['parents_lt3_tiles']} → {sn['parents_lt3_tiles']}.",
             f"- Lịch `sample_order.jsonl` (sha `{sch['order_sha256'][:12]}…`): {sch['inputs']} input, {sch['updates']} update, deterministic; context tile {so['tile_context_inputs']} → {sn['tile_context_inputs']}, full fallback trong slot context {so['fallback_context_inputs']} → {sn['fallback_context_inputs']}.",
             f"- Số lần dùng mỗi tile: {so['tile_use']['min']}–{so['tile_use']['max']} (trung vị {so['tile_use']['median']:.0f}) → {sn['tile_use']['min']}–{sn['tile_use']['max']} (trung vị {sn['tile_use']['median']:.0f}).",
             f"- Nhãn bị cắt (visible 0,5–1) trong tile: {so['clipped_GT_instances_in_tiles']} → {sn['clipped_GT_instances_in_tiles']} lượt ({crit['labels']['clipped_fraction_old']:.4f} → {crit['labels']['clipped_fraction_new']:.4f} tỷ lệ); tile rỗng `empty_unverified_negative` {so['empty_unverified_negative_tiles']} → {sn['empty_unverified_negative_tiles']} (không thêm tile rỗng).", '',
             '## 4. Giới hạn còn lại của chính sách nhãn biên', '',
             '- GT vẫn chỉ thấy ở full sau thiết kế: ' + ', '.join(f"{k.split('|')[0]} {v} ({'không có cửa sổ hợp lệ nào' if 'zero' in k else 'giới hạn/ưu tiên'})" for k, v in sorted(still.items())) + '.',
             '- Gần như toàn bộ là do **không tồn tại cửa sổ 1920 nào** chứa trọn GT mà không cắt GT khác <50% (vùng tổn thương dày đặc). Không thể cải thiện thêm trong chính sách hiện tại.',
             '- Phương án xử lý nhãn biên (CHƯA áp dụng, cần kế hoạch riêng): (a) nới ngưỡng giữ nhãn, (b) vùng ignore cho GT bị cắt, (c) cửa sổ nhỏ hơn quanh GT còn thiếu. Mỗi phương án đổi ngữ nghĩa nhãn/loss hoặc phân bố tỷ lệ — không thực hiện trong vòng này.', '']
        (RD/'DATA_DESIGN.md').write_text('\n'.join(D), encoding='utf-8')
        R = [f'# FT2 coverage design — kết quả: **{st}**', '', f"Ngày {now()[:10]}. Không train, không dry-run, không inference, không dùng nhãn val/test. B0 serving, C1, FT1 giữ nguyên; artifact vòng cũ không sửa (đã kiểm hash).", '',
             '## Kết luận', '',
             f"- Dữ liệu thay đổi **đúng mục tiêu**: nodule có context {crit['protected_increase']['nodule'][0]} → **{crit['protected_increase']['nodule'][1]}**/143 GT, hypertrophic {crit['protected_increase']['hypertrophic'][0]} → **{crit['protected_increase']['hypertrophic'][1]}**/520; mọi lớp và tiny đều tăng; **0 GT mất context**.",
             f"- Không thêm vấn đề nhãn: tỷ lệ GT bị cắt giảm, không thêm tile rỗng; full fallback {crit['repetition']['fallback_parents_old']} → {crit['repetition']['fallback_parents_new']} parent; tile dùng nhiều nhất {crit['repetition']['max_tile_use_old']} → {crit['repetition']['max_tile_use_new']} lần.",
             '- **Đánh đổi (lý do trạng thái TRADEOFF, không phải PROMISING):**', '  - Trung vị số lần mỗi GT được thấy trong context giảm vì 34.200 slot context cố định chia cho nhiều tile/GT hơn: ' + '; '.join(f"{a['label']} {a['exposures_per_seen_GT_median']:.0f} → {b['exposures_per_seen_GT_median']:.0f}" for a, b in zip(ro, rn)) + '.'] + [
             f"  - Tập trung theo parent của hypertrophic tăng nhẹ: top-10 parent share {crit['concentration']['hypertrophic_scar']['old']:.3f} → {crit['concentration']['hypertrophic_scar']['new']:.3f} (trong giới hạn +0,10 đã khai báo); nodule giảm {crit['concentration']['nodule']['old']:.3f} → {crit['concentration']['nodule']['new']:.3f}.",
             '  - Tổng exposure context của mọi lớp tăng (thay full fallback bằng tile và tile mới dày GT hơn), nhưng mỗi GT được lặp ít hơn; ảnh hưởng tới học chưa biết.',
             '- Đây là thay đổi dữ liệu, **chưa chứng minh model sẽ tốt hơn**. Giới hạn chính sách nhãn biên còn 12 nodule/12 hypertrophic không có cửa sổ hợp lệ.', '',
             '## Bảng so sánh theo lớp (pool + lịch cũ NB1/FT1 → pool + lịch mới)', ''] + table + ['', '### Kích thước sau resize', ''] + size + [
             '', '## Chuyển đổi theo annotation ID (`GT_COVERAGE_TRANSITIONS.csv`)', '', '| Lớp | added_context | kept_context | lost_context | full_only_both |', '|---|---:|---:|---:|---:|'] + [
             f"| {lab} | {tb[lab].get('added_context', 0)} | {tb[lab].get('kept_context', 0)} | {tb[lab].get('lost_context', 0)} | {tb[lab].get('full_only_both', 0)} |" for lab in LABELS+['tiny_all']] + [
             '', '## Tiêu chí khai báo trước', '', f"- Tăng nodule & hypertrophic: {crit['protected_increase']['pass_']}", f"- Không mất context (mọi lớp/tiny): {crit['no_loss']['pass_']} (mất {crit['no_loss']['lost_context_GT']})",
             f"- Nhãn bị cắt ≤ 1,25× cũ: {crit['labels']['pass_']}", f"- Tập trung top-10 ≤ cũ + 0,10: nodule {crit['concentration']['nodule']['pass_']}, hypertrophic {crit['concentration']['hypertrophic_scar']['pass_']}",
             f"- Lặp: tile dùng ít nhất ≥ 9, fallback không tăng: {crit['repetition']['pass_']}", '- Quy tắc trạng thái: PROMISING chỉ khi đạt mọi tiêu chí và không có đánh đổi được liệt kê; ở đây có đánh đổi exposure/GT → **DATA_DESIGN_TRADEOFF**.', '',
             '## QA hình học/nhãn', '', f"`GEOMETRY_QA.json`: {qa['status']} — {qa['new_windows']} cửa sổ mới đúng kích thước/trong ảnh/không cắt GT <50%; class/ID khớp train.json; view cũ không đổi; roundtrip {qa['roundtrip_max_source_px_new_windows']:.1e} px; lineage qua `data.py` đúng. Panel `panel/ft2_pool_representative.jpg`: {REVIEW}", '',
             '## Bàn giao', '', f"`configs/{VERSION}/`: `design_rules.json`, `pool_manifest.jsonl`, `sample_order.jsonl`. `reports/{VERSION}/`: `DATA_DESIGN.md`, `COVERAGE_COMPARISON.csv`, `GT_COVERAGE_TRANSITIONS.csv`, `old_GT_coverage.csv`, `GEOMETRY_QA.json`, `panel/`, `comparison.json`, `FINAL_REPORT.md`, `NEXT_ACTION.md`, `FT2_TRAIN_DESIGN.md`, `task_board.csv`.",
             f"Chi phí: CPU {used()/3600:.3f}/2 h, artifact {storage()['new_GiB']:.3f}/2 GiB.", '']
        (RD/'FINAL_REPORT.md').write_text('\n'.join(R), encoding='utf-8')
        (RD/'NEXT_ACTION.md').write_text('\n'.join(['# Bước tiếp theo', '', f"Trạng thái: **{st}**.", '',
            'Một bước đề xuất: nếu người dùng chấp nhận đánh đổi exposure/GT đã nêu, mở **một kế hoạch train FT2 riêng** theo `FT2_TRAIN_DESIGN.md` (khởi tạo lại từ B0, recipe/ngân sách FT1, chỉ thay pool/schedule này), với gate và scope khóa trước.',
            'Không train trong vòng này; không tiếp tục từ FT1; không nới chính sách nhãn biên khi chưa có kế hoạch riêng.', '']), encoding='utf-8')
        (RD/'FT2_TRAIN_DESIGN.md').write_text('\n'.join([
            '# FT2 — thiết kế train (chỉ tài liệu, chưa chạy)', '', '## Biến thay đổi duy nhất so với FT1', '',
            f"- Pool/schedule: `configs/{VERSION}/pool_manifest.jsonl` (sha `{lock['pool_sha256'][:12]}…`) và `sample_order.jsonl` (sha `{sch['order_sha256'][:12]}…`) thay cho pool/order NB1. Không gì khác.", '',
            '## Giữ nguyên từ FT1', '',
            '- Khởi tạo **lại từ B0** (`detector.pt` sha `fcf6a551…`, payload ema, 708/708 strict). **Không tiếp tục từ FT1**, không dùng NB1/dry-run làm nguồn.',
            '- Recipe FT1/NB1: seed 2026, 60 epoch / 5.700 update, microbatch 2 × accumulation 4, AdamW lr 2e-4→2e-6, WD 5e-4 (126/114/126 nhóm), E2ELoss, AMP 1024, clip 10, EMA mỗi update; augmentation/resize `data.py` NB1 không đổi.',
            '- Ngân sách: 190 parent, 1 full + 3 context/parent/epoch, 45.600 input. Không tăng epoch/input.',
            '- QA như FT1: step0 tái lập B0, data parity trên 32 input (gồm `shift_*`), accumulation, resume, export/reload, dry-run ≤50 update; reset main từ B0.',
            '- Đánh giá như FT1: P0, val40 cùng search/fold/evaluator, bảng B0/NB1/C1/FT1/FT2, legacy gate 4 so sánh, quan hệ C1 theo mục 8.3, FT2 vs FT1 (cô lập tác dụng manifest). Không chạy lại test lịch sử.', '',
            '## Giả thuyết và rủi ro', '',
            '- Giả thuyết: nhiều nodule/hypertrophic GT hơn được thấy ở độ phân giải tile có thể giảm mất lớp bảo vệ của FT1. Không hứa tăng recall.',
            '- Rủi ro: mỗi GT được lặp ít hơn (trung vị exposure context 60 → 36–52); hypertrophic tập trung hơn ở vài parent; 12 nodule/12 hypertrophic vẫn chỉ ở full; một seed; val40 dùng lại nhiều vòng.',
            '- Nếu FT2 vẫn mất lớp bảo vệ: không cứu bằng epoch/LR/checkpoint; ghi nhận và cân nhắc kế hoạch nhãn biên riêng.', '']), encoding='utf-8')
        write_json(RD/'handoff.json', dict(at=now(), status=st, training=False, inference=False, val_test_labels_used=False, protected_verified=protected_check(),
                                           user_files_unchanged={p: sha(p) == h for p, h in read_json(RD/'protected_files.json')['user_in_progress_not_asserted'].items()},
                                           hashes=dict(rules=lock['rules_sha256'], pool=lock['pool_sha256'], order=sch['order_sha256']), cost=dict(CPU_hours=used()/3600, storage=storage()),
                                           code={p.name: sha(p) for p in CODE.glob('*.py')}))
    task('D-07', 'DONE', f'DATA_DESIGN.md, FINAL_REPORT.md, NEXT_ACTION.md, FT2_TRAIN_DESIGN.md, handoff.json ({st})')
    print(st, flush=True)


if __name__ == '__main__':
    main()
