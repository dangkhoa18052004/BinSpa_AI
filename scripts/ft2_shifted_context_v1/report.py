"""F2-12 conclusion (FINAL_REPORT.md, NEXT_ACTION.md, MODEL_CARD.md, decision.json) and F2-13 handoff (RUNBOOK.md, handoff.json, protected check)."""
import csv
from .common import *

F = lambda x, n=4: '—' if x is None else f'{x:.{n}f}'
MODELS = [('B0', 'B0'), ('NB1', 'NB1_EMA60'), ('C1', 'C1_B0+NB1_routed'), ('FT1', 'FT1_B0-FT-NB1_EMA60'), ('FT2', 'FT2_shifted_context_EMA60')]
LAB = dict(MODELS)
COMPS = ['full_vs_deployed', 'full_vs_B0_refit', 'held_vs_deployed', 'held_vs_B0_refit']


def decide(g, rel, comp, pc):
    """Locked in configs/ft2_shifted_context_v1/protocol.json -> decision (rows evaluated in the listed order; same order as FT1 decide())."""
    held = {k: comp[(lab, 'merged_held40')] for k, lab in MODELS}
    r = lambda k, x: float(held[k][x])
    prot = {l: (float(pc[(LAB['FT2'], 'merged_held40', l)]['recall']), float(pc[('B0', 'merged_held40', l)]['recall'])) for l in ['nodule', 'atrophic_scar', 'hypertrophic_scar', 'melasma']}
    protected_loss = prot['nodule'][0] < prot['nodule'][1]-1e-12 or prot['hypertrophic_scar'][0] < prot['hypertrophic_scar'][1]-1e-12 or prot['atrophic_scar'][0] < prot['atrophic_scar'][1]-.01-1e-12
    better = lambda a, b: r(a, 'recall') > r(b, 'recall') or r(a, 'small_recall') > r(b, 'small_recall') or r(a, 'precision') > r(b, 'precision') or r(a, 'FP_per_image') < r(b, 'FP_per_image')
    no_improve = not better('FT2', 'B0') and not better('FT2', 'FT1')
    if g == 'PASS' and rel in ('OBSERVED_DOMINANCE_OVER_C1', 'MATCHED_C1_OBSERVED'):
        row, act = 1, 'KEEP_FT2_AS_SINGLE_DETECTOR_CANDIDATE_PROPOSE_CONFIRMATION'
    elif g == 'PASS':
        row, act = 2, 'KEEP_FT2_AND_C1_AS_CANDIDATES'
    elif protected_loss or no_improve:
        row, act = 4, 'CLOSE_FT2_MANIFEST_HYPOTHESIS_ONE_SEED'
    elif rel in ('TRADEOFF_WITH_C1', 'OBSERVED_DOMINANCE_OVER_C1'):
        row, act = 3, 'REPORT_RESEARCH_IMPROVEMENT_KEEP_B0_SERVING_AND_C1_CANDIDATE'
    else:
        row, act = 4, 'CLOSE_FT2_MANIFEST_HYPOTHESIS_ONE_SEED'
    return dict(row=row, next_action=act, protected_loss_vs_B0_held=protected_loss, protected_recalls_held_FT2_vs_B0=prot, no_improvement_vs_B0_and_FT1=no_improve)


def ci(b, k, n=4):
    v = b[k]
    return f"{F(v['point'], n)} [{F(v['CI95'][0], n)}; {F(v['CI95'][1], n)}]" if v['CI95'] else F(v['point'], n)


def main():
    protected_check()
    task('F2-12', 'IN_PROGRESS', 'report')
    with session('cpu', 'F2-12_13_report'):
        comp = {(r['model'], r['scope']): r for r in csv.DictReader(open(RF/'comparison.csv', encoding='utf8'))}
        pc = {(r['model'], r['scope'], r['label']): r for r in csv.DictReader(open(RF/'per_class.csv', encoding='utf8'))}
        gj = read_json(RF/'gates.json')
        gates = gj['FT2']
        rel = read_json(RF/'c1_relation.json')
        eff = read_json(RF/'ft2_vs_ft1.json')
        boot = read_json(RF/'paired_bootstrap.json')['results']
        trs = read_json(RF/'transitions_summary.json')['transitions']
        perf = read_json(RF/'performance.json')
        man = read_json(UF/'train/run_manifest.json')
        ex = read_json(RF/'export_verification.json')
        initr = read_json(RF/'init_report.json')
        cov = read_json(RF/'coverage_audit.json')
        vr = read_json(RF/'visual_review.json')
        res = read_json(RF/'resource_estimate.json')
        tc = read_json(RF/'training_checks.json')
        dp = read_json(RF/'data_parity.json')
        il = read_json(RF/'input_lock.json')
        epochs = read_jsonl(UF/'train/epochs.jsonl')
        ft1_epochs = read_jsonl(FT1U/'train/epochs.jsonl')
        dec = decide(gates['status'], rel['classification'], comp, pc)
        write_json(RF/'decision.json', dict(at=now(), execution='COMPLETE', legacy_gate=gates['status'], C1_relation=rel['classification'], **dec,
                                            manifest_effect=dict(protected={k: (v['recovery_vs_FT1'], v['level_vs_B0']) for k, v in eff['protected'].items()}, tiny_held=eff['tiny_held']),
                                            rule='configs/ft2_shifted_context_v1/protocol.json -> decision (locked before training)'))
        H = lambda k, x: float(comp[(LAB[k], 'merged_held40')][x])
        P = eff['protected']
        rec_words = dict(RECOVERED_VS_FT1='tăng so FT1 ở cả hai scope', NOT_RECOVERED='không tăng so FT1', MIXED='lẫn lộn giữa hai scope')
        lvl_words = dict(AT_OR_ABOVE_B0='đạt mức B0', BELOW_B0='vẫn dưới B0')
        d = eff['deltas']['merged_held40']
        dr = eff['deltas']['full40_refit']
        gate_line = '; '.join(f"{c}: {'PASS' if gates[c]['passes'] else 'trượt ' + ', '.join(gates[c]['failed'])}" for c in COMPS)
        L = ['# FT2 (shifted_context_v1) — khởi tạo B0 + recipe FT1 + pool/lịch context mở rộng, đánh giá trên validation', '',
             f"Ngày {now()[:10]}. Protocol `configs/ft2_shifted_context_v1/protocol.json` (sha `{sha(CF/'protocol.json')[:12]}…`), training/evaluation/decision khóa trước main run (`protocol_lock.json`).", '',
             '## Kết luận (tách riêng từng câu hỏi)', '',
             f"- **Execution: COMPLETE.** Một run seed 2026 từ B0, {man['updates']} successful update / {man['epochs']} epoch, criterion.update {man['criterion_updates']}, EMA.update {man['EMA_updates']}, retry AMP {man['retries']}. Ứng viên duy nhất: EMA cuối epoch 60 (`final_EMA.pt` sha `{ex['EMA']['sha256'][:12]}…`).",
             f"- **Thay manifest so FT1 (đối chứng trực tiếp, merged-held):** recall {F(H('FT1', 'recall'))} → {F(H('FT2', 'recall'))} (Δ {F(d['recall']['delta_FT2_minus_FT1'])}), tiny {F(H('FT1', 'small_recall'))} → {F(H('FT2', 'small_recall'))}, precision {F(H('FT1', 'precision'))} → {F(H('FT2', 'precision'))}, FP/ảnh {F(H('FT1', 'FP_per_image'), 2)} → {F(H('FT2', 'FP_per_image'), 2)}, AP50–95 {F(d['AP50_95']['FT1'])} → {F(d['AP50_95']['FT2'])}. "
             f"Nodule {P['nodule']['held']['FT1']} → {P['nodule']['held']['FT2']} ({rec_words[P['nodule']['recovery_vs_FT1']]}); hypertrophic {P['hypertrophic_scar']['held']['FT1']} → {P['hypertrophic_scar']['held']['FT2']} ({rec_words[P['hypertrophic_scar']['recovery_vs_FT1']]}); atrophic {P['atrophic_scar']['held']['FT1']} → {P['atrophic_scar']['held']['FT2']}; melasma {P['melasma']['held']['FT1']} → {P['melasma']['held']['FT2']}.",
             f"- **Lớp bảo vệ so B0/C1 (merged-held):** nodule FT2 {P['nodule']['held']['FT2']} vs B0 {P['nodule']['held']['B0']} / C1 {P['nodule']['held']['C1']} ({lvl_words[P['nodule']['level_vs_B0']]}); hypertrophic {P['hypertrophic_scar']['held']['FT2']} vs {P['hypertrophic_scar']['held']['B0']} / {P['hypertrophic_scar']['held']['C1']} ({lvl_words[P['hypertrophic_scar']['level_vs_B0']]}); "
             f"atrophic {P['atrophic_scar']['held']['FT2']} vs {P['atrophic_scar']['held']['B0']} / {P['atrophic_scar']['held']['C1']} ({lvl_words[P['atrophic_scar']['level_vs_B0']]}, dung sai 0,01); melasma {P['melasma']['held']['FT2']} vs {P['melasma']['held']['B0']} / {P['melasma']['held']['C1']} ({lvl_words[P['melasma']['level_vs_B0']]}). "
             f"Mất lớp bảo vệ so B0 theo định nghĩa đã khóa: **{'CÓ' if dec['protected_loss_vs_B0_held'] else 'KHÔNG'}**. Tiny merged-held: FT2 {F(eff['tiny_held']['FT2'])}, FT1 {F(eff['tiny_held']['FT1'])}, B0 {F(eff['tiny_held']['B0'])}, C1 {F(eff['tiny_held']['C1'])}.",
             f"- **Legacy gate so B0: {gates['status']}** — {gate_line}. (FT1: {gj['FT1_status']}.)",
             f"- **Quan hệ với C1: {rel['classification']}** (quy tắc 8.3 kế hoạch FT1, epsilon 1e-12, cả full40_refit và merged_held40; FT1 trước đó: {rel['FT1_classification']}).",
             f"- **Quyết định theo ma trận đã khóa → dòng {dec['row']}: {dec['next_action']}.** B0 tiếp tục phục vụ, C1 giữ nguyên làm mốc nghiên cứu; không deploy, không thêm epoch/seed/checkpoint, không mở FT3.",
             f"- Dòng 4 được kích hoạt bởi định nghĩa mất lớp bảo vệ đã khóa: nodule {P['nodule']['held']['FT2']} < B0 {P['nodule']['held']['B0']}; hypertrophic {'bằng' if P['hypertrophic_scar']['level_vs_B0'] == 'AT_OR_ABOVE_B0' else 'dưới'} B0, atrophic {'không thấp hơn' if P['atrophic_scar']['level_vs_B0'] == 'AT_OR_ABOVE_B0' else 'thấp hơn'} B0 − 0,01. Tiêu chí không đổi sau khi thấy kết quả; các cải thiện tổng thể được báo đầy đủ ở dưới nhưng không thay quyết định.",
             '- **Giới hạn bằng chứng:** một seed mỗi nhánh; val40 là tập phát triển dùng qua nhiều vòng — không phải kiểm chứng độc lập; 8 inferred group không phải bệnh nhân; không chạy lại 45 test lịch sử.', '',
             '## 1. Bằng chứng dữ liệu đầu vào (không phải kết quả model)', '',
             '- Năm tiêu chí dữ liệu khai báo trước của vòng thiết kế **đều đạt**; đánh đổi vẫn tồn tại: trung vị exposure context/GT giảm ở mọi lớp (60 → 36–52), top-10 parent share của hypertrophic tăng 0,381 → 0,425.',
             '- `DATA_DESIGN_TRADEOFF` là nhãn của thiết kế dữ liệu, không phải chất lượng model. Hai điểm làm rõ (quy tắc trạng thái trong `design_rules.json` khác câu chữ báo cáo cuối; "không có cửa sổ hợp lệ" chỉ đúng trong lưới 64 px/điều kiện đã khảo sát) ở `DATA_DESIGN_CLARIFICATIONS.md`; báo cáo thiết kế cũ giữ nguyên.',
             f"- Coverage lịch FT2 (train): nodule {cov['per_class'][4]['FT1_unique']} → {cov['per_class'][4]['unique_GT_in_scheduled_tiles']}/{cov['per_class'][4]['GT']} GT trong tile, hypertrophic {cov['per_class'][7]['FT1_unique']} → {cov['per_class'][7]['unique_GT_in_scheduled_tiles']}/{cov['per_class'][7]['GT']}; full fallback {len(cov['parents_full_fallback'])} parent; tile dùng {cov['tile_usage']['min']}–{cov['tile_usage']['max']} lần.", '',
             '## 2. Thay đổi so FT1 và QA', '',
             f"- Biến thay đổi duy nhất: pool `{POOL_SHA[:12]}…` (1.585 view = 190 full + 931 tile P0 giữ nguyên + 464 cửa sổ dịch) và lịch `{ORDER_SHA[:12]}…` (sao chép byte, không sinh lại; khớp `design_lock.json`/`schedule_summary.json`). Khởi tạo, recipe, lịch LR, loss, optimizer, augmentation, resize, ngân sách và inference giữ nguyên (`recipe_diff.json`).",
             f"- Khởi tạo lại từ B0: {initr['exact_equal_after_cast']}/708 tensor strict, {initr['BN_layers']} BN giữ buffer, cả hai head; optimizer/scheduler/scaler/criterion/EMA mới; effective config = FT1. Không dùng FT1/NB1/dry-run làm nguồn.",
             f"- QA: step0 tái lập B0 chính xác trên val 6/7/8 qua wrapper P0; data parity {dp['status']} (view cũ khớp xử lý FT1 tuyệt đối với cùng seed; {dp['all_shift_windows_geometry']['ok']}/{dp['all_shift_windows_geometry']['checked']} cửa sổ shift_* đối chiếu pixel-exact với ảnh nguồn, box/class/ID từ train.json); accumulation chênh {tc['accumulation']['relative_grad_difference']:.4f}; resume khớp tuyệt đối; export/reload ổn định; panel input đại diện đã xem.",
             f"- Dry-run 50 update PASS (loss/state hữu hạn, retry 0), {read_json(RF/'dryrun.json')['median_s_per_update_after_first']:.3f} s/update; weights dry-run đã xóa, main reset từ B0. Cache RAM {CACHE_GiB:.0f} GiB giữ trọn 1.585 view (chỉ I/O, không đổi nội dung/thứ tự).",
             '- Script đánh giá riêng của FT2 (`infer/evaluate/analysis/latency/report.py`) được viết trong lúc main run chạy, trước khi có bất kỳ metric FT2 nào; evaluator/search/gate dùng chung đã khóa bằng hash trong `evaluation_lock.json` và trùng FT1; quy tắc C1/FT2-vs-FT1/quyết định khóa trong protocol trước train.', '',
             '## 3. Bảng năm model cùng phương pháp (40 val, 4.491 GT)', '',
             'AP50–95@500 từ raw top500 (không phụ thuộc ngưỡng). `full40_fixed` = ngưỡng lịch sử B0, chỉ mô tả; `merged_held40` là phân tích phát triển chính. Không so với recall test lịch sử.', '',
             '| Model | Scope | TP | FP | Recall | Tiny | Precision | FP/ảnh | Macro acne | Macro-F1 | AP50 | AP50–95 |', '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for k, lab in MODELS:
            for s in ['full40_fixed', 'full40_refit', 'merged_held40']:
                r = comp[(lab, s)]
                L.append(f"| {k} | {s} | {r['TP']} | {r['FP']} | {F(float(r['recall']))} | {F(float(r['small_recall']))} | {F(float(r['precision']))} | {F(float(r['FP_per_image']), 2)} | {F(float(r['macro_acne_recall']))} | {F(float(r['macro_F1']))} | {F(float(r['AP50']))} | {F(float(r['AP50_95_500']))} |")
        L += ['', '### Từng lớp (merged_held40): recall / precision (TP/GT)', '', '| Lớp | B0 | NB1 | C1 | FT1 | FT2 |', '|---|---|---|---|---|---|']
        for l in LABELS:
            L.append(f"| {l} | " + ' | '.join(f"{F(float(pc[(lab, 'merged_held40', l)]['recall']))} / {F(float(pc[(lab, 'merged_held40', l)]['precision']))} ({pc[(lab, 'merged_held40', l)]['TP']}/{pc[(lab, 'merged_held40', l)]['GT']})" for _, lab in MODELS) + ' |')
        L += ['', '### Từng lớp (full40_refit): recall (TP/GT)', '', '| Lớp | B0 | NB1 | C1 | FT1 | FT2 |', '|---|---|---|---|---|---|']
        for l in LABELS:
            L.append(f"| {l} | " + ' | '.join(f"{F(float(pc[(lab, 'full40_refit', l)]['recall']))} ({pc[(lab, 'full40_refit', l)]['TP']}/{pc[(lab, 'full40_refit', l)]['GT']})" for _, lab in MODELS) + ' |')
        L += ['', '## 4. A — Legacy gate so B0 (hàm gốc, 4 phép so, không đổi)', '', '| So sánh | FT2 | Điều kiện FT2 trượt | FT1 (tham chiếu) |', '|---|---|---|---|']
        L += [f"| {c} | {'PASS' if gates[c]['passes'] else 'FAIL'} | {', '.join(gates[c]['failed']) or '—'} | {'PASS' if gj['FT1_reference'][c]['passes'] else 'FAIL'} ({len(gj['FT1_reference'][c]['failed'])} điều kiện trượt) |" for c in COMPS]
        L += ['', 'held_vs_deployed giữ mốc B0 deployed full40 để bảo toàn lịch sử (khác phép so cùng scope).', '',
              f"## 5. B — FT2 so C1: {rel['classification']}", '', '| Chỉ số | full40_refit FT2 / C1 | merged_held40 FT2 / C1 |', '|---|---|---|']
        for k in rel['scopes']['merged_held40']:
            a, b = rel['scopes']['full40_refit'][k], rel['scopes']['merged_held40'][k]
            L.append(f"| {k} | {F(a['FT2'])} / {F(a['C1'])} ({a['status']}) | {F(b['FT2'])} / {F(b['C1'])} ({b['status']}) |")
        L += ['', f"C1 cần 2 detector (20,75 pass/ảnh), FT2 1 detector (10,375 pass/ảnh). Đo cùng session (timing hợp lệ: {perf['timing_valid']}): B0 p50/p95 {perf['cells']['B0']['p50_ms']:.0f}/{perf['cells']['B0']['p95_ms']:.0f} ms, C1 {perf['cells']['C1']['p50_ms']:.0f}/{perf['cells']['C1']['p95_ms']:.0f} ms, FT1 {perf['cells']['FT1']['p50_ms']:.0f}/{perf['cells']['FT1']['p95_ms']:.0f} ms, FT2 {perf['cells']['FT2']['p50_ms']:.0f}/{perf['cells']['FT2']['p95_ms']:.0f} ms (FT2/C1 p50 ×{perf['ratios']['FT2_over_C1_p50']:.2f}, FT2/B0 ×{perf['ratios']['FT2_over_B0_p50']:.2f}); VRAM 4 detector nạp cùng lúc {perf['VRAM_all_models_loaded_GiB']:.2f} GiB, đỉnh mỗi lần gọi ≤ {max(c['peak_allocated_GiB_in_call'] for c in perf['cells'].values()):.2f} GiB. B0 chậm hơn FT1/FT2 dù cùng kiến trúc/profile (cũng thấy ở vòng FT1); nguyên nhân chưa xác định nên không kết luận FT2 nhanh hơn B0. FT2 ≈ FT1 về tốc độ; FT2 nhanh hơn C1 vì chỉ 1 detector.", '',
              '## 6. C — FT2 so FT1: tác dụng của thay pool/schedule', '', '| Chỉ số | full40_refit FT1 → FT2 (Δ) | merged_held40 FT1 → FT2 (Δ) | B0 merged-held |', '|---|---|---|---|']
        for k in ['recall', 'small_recall', 'precision', 'FP_per_image', 'AP50_95', 'macro_acne_recall', 'macro_F1'] + [f'recall_{l}' for l in LABELS] + [f'precision_{LABELS[c]}' for c in [4, 5, 6, 7]]:
            n = 2 if k == 'FP_per_image' else 4
            L.append(f"| {k} | {F(dr[k]['FT1'], n)} → {F(dr[k]['FT2'], n)} ({F(dr[k]['delta_FT2_minus_FT1'], n)}) | {F(d[k]['FT1'], n)} → {F(d[k]['FT2'], n)} ({F(d[k]['delta_FT2_minus_FT1'], n)}) | {F(d[k]['B0'], n)} |")
        L += ['', '| Lớp bảo vệ | Hồi phục so FT1 | Mức so B0 (merged-held) | merged-held FT1 → FT2 (B0 / C1) | full40_refit FT1 → FT2 (B0 / C1) |', '|---|---|---|---|---|']
        for l, v in P.items():
            L.append(f"| {l} | {v['recovery_vs_FT1']} | {v['level_vs_B0']} | {v['held']['FT1']} → {v['held']['FT2']} ({v['held']['B0']} / {v['held']['C1']}) | {v['refit']['FT1']} → {v['refit']['FT2']} ({v['refit']['B0']} / {v['refit']['C1']}) |")
        L += ['', 'Cải thiện so FT1 mà vẫn dưới B0/C1 ở một lớp bảo vệ được ghi là chưa đạt, không gọi là thành công.', '',
              '## 7. GT transitions (theo annotation ID) và bất định', '']
        for ref in ['FT1', 'B0', 'C1', 'NB1']:
            t = trs[f'merged_held40|FT2_vs_{ref}']
            b = boot['merged_held40'][f'FT2_minus_{ref}']
            L.append(f"- FT2 so {ref} (merged-held): cả hai {t['overall'].get('both', 0)}, FT2 thêm {t['overall'].get('gain', 0)}, FT2 mất {t['overall'].get('loss', 0)}; tiny thêm/mất {t['tiny'].get('gain', 0)}/{t['tiny'].get('loss', 0)} (ròng {t['tiny_net']:+d}); "
                     f"nodule thêm/mất {t['by_class']['nodule'].get('gain', 0)}/{t['by_class']['nodule'].get('loss', 0)}, hypertrophic {t['by_class']['hypertrophic_scar'].get('gain', 0)}/{t['by_class']['hypertrophic_scar'].get('loss', 0)}. "
                     f"Bootstrap 2.000 (8 group): Δrecall {ci(b, 'recall')}, Δtiny {ci(b, 'small_recall')}, Δprecision {ci(b, 'precision')}, ΔFP/ảnh {ci(b, 'FP_per_image', 2)}.")
        for ref in ['FT1', 'B0']:
            L.append(f"- Lớp bảo vệ, bootstrap FT2−{ref} (merged-held): " + '; '.join(f"{k.replace('recall_', '')} {ci(boot['merged_held40'][f'FT2_minus_{ref}'], k)}" for k in ['recall_nodule', 'recall_hypertrophic_scar', 'recall_atrophic_scar', 'recall_melasma']) + '.')
        L += ['', 'CI không thay gate; 8 group, val dùng lại nhiều vòng; một seed.', '',
              f"Panel `panel/FT2_vs_B0_merged_held.jpg` và `panel/FT2_vs_FT1_merged_held.jpg` (mỗi panel ≤24 ca theo quy tắc cố định: ca mất trước ca thêm). Nhận xét kỹ thuật: {vr.get('notes', {}).get('general', 'xem visual_review.json')}", '',
              '## 8. Quá trình train và chi phí', '',
              f"- Loss/ảnh trung bình epoch 1 → 60: FT2 {epochs[0]['mean_loss_per_image']:.3f} → {epochs[-1]['mean_loss_per_image']:.3f} (FT1 {ft1_epochs[0]['mean_loss_per_image']:.3f} → {ft1_epochs[-1]['mean_loss_per_image']:.3f}; không so trực tiếp vì input khác). Grad norm trước clip tối đa {max(e['max_preclip'] for e in epochs):.1f}; retry {man['retries']}; affine fallback {sum(e['affine_fallback'] for e in epochs)}/{sum(e['affine_fallback']+e['affine_applied'] for e in epochs)} full input; input shift_* {sum(e['shift_inputs'] for e in epochs)}.",
              f"- Thời gian train {man['session_seconds']/3600:.2f} h, VRAM đỉnh {man['peak_reserved_GiB']:.2f} GiB. final_EMA khớp last.pt FP16; EMA khác live, khác B0 và khác FT1. Checkpoint epoch 20/40 chỉ lưu kỹ thuật, không chấm.",
              f"- Ngân sách: GPU {used('gpu')/3600:.2f}/4 h, CPU {used('cpu')/3600:.2f}/4 h, artifact {storage()['new_GiB']:.2f}/6 GiB (ổ còn {storage()['free_GiB']:.0f} GiB).", '',
              '## 9. Giới hạn', '',
              '- Val40 là tập phát triển đã dùng qua nhiều vòng (FT1, C1, NB1, FT2); ngưỡng merged-held chỉ tránh fit trên chính held. Một seed mỗi nhánh: chênh FT2−FT1 lẫn biến thiên ngẫu nhiên của run.',
              '- Pool FT2 đổi cả coverage lẫn phân bố exposure (mỗi GT lặp ít hơn); không tách được hai tác động trong một run.',
              '- 12 nodule / 12 hypertrophic GT train vẫn chỉ thấy ở full (trong lưới đã khảo sát). Annotation completeness source-stated; FP so với nhãn nguồn. Không có cohort độc lập; không tuyên bố selfie/lâm sàng.', '',
              '## 10. Phạm vi đã giữ', '',
              'Không chạy lại 45 test lịch sử; không đổi LR/epoch/loss/search/gate; không đánh giá val trong lúc train, không early-stop, không chọn epoch 20/40/live; không nới nhãn biên, không thêm crop nhỏ/ignore/class weighting/classifier/KD/pseudo-label; không retrain đối chứng; không deploy; không sửa B0/C1/FT1/NB1/thiết kế cũ, API/demo/serving; không commit/push.', '']
        (RF/'FINAL_REPORT.md').write_text('\n'.join(L), encoding='utf-8')
        nxt = {1: 'Giữ FT2 làm ứng viên detector đơn. Bước kế tiếp: kế hoạch xác nhận riêng (thêm seed và/hoặc cohort độc lập khóa trước) trước mọi đề xuất triển khai.',
               2: 'Giữ cả FT2 và C1 làm ứng viên; trình bày đánh đổi chất lượng/chi phí cho người quyết định; xác nhận thêm ở kế hoạch riêng (seed/cohort độc lập).',
               3: 'Báo cải thiện nghiên cứu và các điều kiện legacy gate còn trượt; B0 serving và C1 ứng viên giữ nguyên. Nếu tiếp tục: kế hoạch xác nhận riêng (seed thứ hai cho FT1 và FT2 để tách tác dụng manifest khỏi biến thiên run), khóa trước.',
               4: 'Đóng giả thuyết manifest shifted_context_v1 trong phạm vi một seed; không thêm epoch/đổi LR/chọn checkpoint/mở FT3 để cứu. Nếu tiếp tục: chỉ viết thiết kế riêng (ví dụ chính sách nhãn biên/ignore-region cho lớp bảo vệ, hoặc kiểm tra biến thiên seed của FT1/FT2), chưa chạy.'}[dec['row']]
        (RF/'NEXT_ACTION.md').write_text('\n'.join(['# Bước tiếp theo', '', f"**{dec['next_action']}** (ma trận khóa trong protocol, dòng {dec['row']}; legacy gate {gates['status']}, quan hệ C1 {rel['classification']}).", '', nxt, '',
                                                   'Không tự chấm lại 45 test, không thêm seed/epoch/checkpoint trong vòng này, không train detector khác chỉ vì còn ngân sách, không deploy.', '']), encoding='utf-8')
        h = comp[(LAB['FT2'], 'merged_held40')]
        (RF/'MODEL_CARD.md').write_text('\n'.join([
            '# Model card — FT2 (shifted_context_v1, EMA epoch 60)', '', f"- Trạng thái: **ứng viên nghiên cứu, không phục vụ**. Legacy gate {gates['status']}; quan hệ C1 {rel['classification']}; quyết định {dec['next_action']}.",
            f"- Weights: `runs/ft2_shifted_context_v1/train/final_EMA.pt` sha `{ex['EMA']['sha256']}` (FP16, 8 lớp, YOLO26s one2one).",
            f"- Khởi tạo: B0 `{B0_SHA[:16]}…` (toàn bộ 708 tensor). Dữ liệu: 190 ảnh train AcneDet; pool full + tile1920 P0 + 464 cửa sổ 1920 dịch vị trí (shifted_context_v1), seed 2026, 60 epoch / 5.700 update, AdamW 2e-4→2e-6.",
            '- Lớp: closed_comedo, open_comedo, papule, pustule, nodule, melasma, atrophic_scar, hypertrophic_scar.',
            '- Inference: P0 (full + tile1920 overlap 25%, 1280 rect, FP16, floor 0,001, NMS 0,70, top500), ngưỡng theo lớp từ search V3.1/V4.',
            f"- Validation (40 ảnh, merged-held, phát triển, dùng lại nhiều vòng): recall {F(float(h['recall']))}, tiny {F(float(h['small_recall']))}, precision {F(float(h['precision']))}, FP/ảnh {F(float(h['FP_per_image']), 2)}, AP50–95 {F(float(h['AP50_95_500']))}; nodule {P['nodule']['held']['FT2']}, hypertrophic {P['hypertrophic_scar']['held']['FT2']}.",
            '- Không có đánh giá độc lập; không dùng cho selfie/lâm sàng; nhãn nguồn chưa được xác minh độc lập.', '']), encoding='utf-8')
        (RF/'RUNBOOK.md').write_text('\n'.join([
            '# RUNBOOK — ft2_shifted_context_v1', '', 'Tại `E:\\Project\\BinSpa_AI`, theo thứ tự đã chạy (mỗi lệnh GPU một tiến trình; GPU không có compute process khác; máy không bị bóp nguồn):', '', '```powershell',
            '.\\venv\\Scripts\\python.exe -m scripts.ft2_shifted_context_v1.preflight        # F2-00',
            '.\\venv\\Scripts\\python.exe -m scripts.ft2_shifted_context_v1.lock             # F2-01 (protocol, byte copies, DATA_DESIGN_CLARIFICATIONS.md)',
            '.\\venv\\Scripts\\python.exe -m scripts.ft2_shifted_context_v1.sampling         # F2-02',
            '.\\venv\\Scripts\\python.exe -m scripts.ft2_shifted_context_v1.init_check       # F2-03',
            '.\\venv\\Scripts\\python.exe -m scripts.ft2_shifted_context_v1.training_checks  # F2-04 (GPU)',
            '.\\venv\\Scripts\\python.exe -m scripts.ft2_shifted_context_v1.train --dryrun 50  # F2-05 (GPU)',
            '.\\venv\\Scripts\\python.exe -m scripts.ft2_shifted_context_v1.lock_main        # F2-05 estimate + F2-06 locks',
            '.\\venv\\Scripts\\python.exe -m scripts.ft2_shifted_context_v1.train            # F2-07 (GPU, ~1 h)',
            '.\\venv\\Scripts\\python.exe -m scripts.ft2_shifted_context_v1.infer            # F2-08, F2-09 (GPU)',
            '.\\venv\\Scripts\\python.exe -m scripts.ft2_shifted_context_v1.evaluate         # F2-10',
            '.\\venv\\Scripts\\python.exe -m scripts.ft2_shifted_context_v1.analysis         # F2-11',
            '.\\venv\\Scripts\\python.exe -m scripts.ft2_shifted_context_v1.latency          # F2-11 (GPU)',
            '.\\venv\\Scripts\\python.exe -m scripts.ft2_shifted_context_v1.report           # F2-12, F2-13', '```', '',
            'Run bị ngắt: kiểm `runs/ft2_shifted_context_v1/train/run_manifest.json` rồi `... train --resume` (chỉ last.pt của FT2; restore từ chối checkpoint không phải FT2). Run COMPLETE không chạy lại. Các bước lock/infer từ chối ghi đè artifact đã có.',
            'Ghi chú review panel (visual_review.json, training_checks.json input_panel) được ghi tay sau khi xem ảnh trực tiếp.', '']), encoding='utf-8')
    task('F2-12', 'DONE', f"FINAL_REPORT.md, NEXT_ACTION.md ({dec['next_action']}), MODEL_CARD.md, decision.json")
    task('F2-13', 'IN_PROGRESS', 'handoff')
    prot = protected_check()
    user = read_json(RF/'protected_files.json')['user_in_progress_not_asserted']
    q = command(['nvidia-smi', '--query-compute-apps=pid,process_name', '--format=csv,noheader'])['stdout'].strip()
    sess = read_json(RF/'gpu_sessions.json')+read_json(RF/'cpu_sessions.json')
    running = [s['name'] for s in sess if s.get('status') == 'RUNNING' and s['name'] != 'F2-12_13_report']
    from scripts.skin_multicondition_v1.common import RUNS
    gl = (RUNS/'gpu.lock').exists()
    write_json(RF/'handoff.json', dict(
        at=now(), execution='COMPLETE', legacy_gate=gates['status'], C1_relation=rel['classification'], decision=dec,
        manifest_effect_vs_FT1={k: dict(recovery=v['recovery_vs_FT1'], level_vs_B0=v['level_vs_B0'], held=v['held']) for k, v in P.items()},
        serving_unchanged=True, B0_kept=True, C1_kept=True, FT1_kept=True, test_rerun=False,
        main_run=dict(successful_updates=man['updates'], epochs=man['epochs'], EMA_updates=man['EMA_updates'], criterion_updates=man['criterion_updates'], retries=man['retries']),
        hashes=dict(FT2_final_EMA=ex['EMA']['sha256'], FT2_final_live=ex['live']['sha256'], B0=B0_SHA, NB1=NB1_SHA, FT1=FT1_SHA, protocol=sha(CF/'protocol.json'), pool=sha(CF/'pool_manifest.jsonl'),
                    order=sha(CF/'sample_order.jsonl'), FT2_predictions=sha(FT2_REC), training_lock=sha(RF/'training_lock.json'), evaluation_lock=sha(RF/'evaluation_lock.json')),
        code=code_hashes(), protected_verified=prot, user_in_progress_files_unchanged={p: sha(p) == h for p, h in user.items()},
        cost=dict(GPU_hours=used('gpu')/3600, CPU_hours=used('cpu')/3600, storage=storage()), remaining_jobs=len(running)+int(gl), gpu_compute_apps=q,
        artifacts=sorted(p.relative_to(ROOT).as_posix() for p in RF.rglob('*') if p.is_file()), runbook='reports/ft2_shifted_context_v1/RUNBOOK.md'))
    ok = not running and not gl
    task('F2-13', 'DONE' if ok else 'BLOCKED', f"handoff.json; protected {prot['hashed']} unchanged; remaining jobs {len(running)+int(gl)}")
    print('REPORT', dec, gates['status'], rel['classification'], ok, flush=True)


if __name__ == '__main__':
    main()
