"""FT-12 conclusion (FINAL_REPORT.md, NEXT_ACTION.md, MODEL_CARD.md) and FT-13 handoff (RUNBOOK.md, handoff.json, protected check)."""
import csv
from .common import *

F = lambda x, n=4: '—' if x is None else f'{x:.{n}f}'
MODELS = [('B0', 'B0'), ('NB1', 'NB1_EMA60'), ('C1', 'C1_B0+NB1_routed'), ('FT1', 'FT1_B0-FT-NB1_EMA60')]


def decide(g, rel, comp, pc):
    held = {k: comp[(lab, 'merged_held40')] for k, lab in MODELS}
    r = lambda k, x: float(held[k][x])
    prot_b0 = {l: (float(pc[('FT1_B0-FT-NB1_EMA60', 'merged_held40', l)]['recall']), float(pc[('B0', 'merged_held40', l)]['recall'])) for l in ['nodule', 'atrophic_scar', 'hypertrophic_scar', 'melasma']}
    protected_loss = prot_b0['nodule'][0] < prot_b0['nodule'][1]-1e-12 or prot_b0['hypertrophic_scar'][0] < prot_b0['hypertrophic_scar'][1]-1e-12 or prot_b0['atrophic_scar'][0] < prot_b0['atrophic_scar'][1]-.01-1e-12
    better = lambda a, b: r(a, 'recall') > r(b, 'recall') or r(a, 'small_recall') > r(b, 'small_recall') or r(a, 'precision') > r(b, 'precision') or r(a, 'FP_per_image') < r(b, 'FP_per_image')
    no_improve = not better('FT1', 'B0') and not better('FT1', 'NB1')
    if g == 'PASS' and rel in ('OBSERVED_DOMINANCE_OVER_C1', 'MATCHED_C1_OBSERVED'):
        row, act = 1, 'KEEP_FT1_AS_SINGLE_DETECTOR_CANDIDATE_PROPOSE_CONFIRMATION'
    elif g == 'PASS':
        row, act = 2, 'KEEP_FT1_AND_C1_AS_CANDIDATES'
    elif protected_loss or no_improve:
        row, act = 4, 'CLOSE_INIT_HYPOTHESIS_ONE_SEED'
    elif rel in ('TRADEOFF_WITH_C1', 'OBSERVED_DOMINANCE_OVER_C1'):
        row, act = 3, 'REPORT_RESEARCH_IMPROVEMENT_KEEP_B0_SERVING_AND_C1_CANDIDATE'
    else:
        row, act = 4, 'CLOSE_INIT_HYPOTHESIS_ONE_SEED'
    return dict(row=row, next_action=act, protected_loss_vs_B0_held=protected_loss, protected_recalls_held=prot_b0, no_improvement_vs_B0_and_NB1=no_improve)


def main():
    protected_check()
    task('FT-12', 'IN_PROGRESS', 'report')
    with session('cpu', 'FT-12_13_report'):
        comp = {(r['model'], r['scope']): r for r in csv.DictReader(open(RF/'comparison.csv', encoding='utf8'))}
        pc = {(r['model'], r['scope'], r['label']): r for r in csv.DictReader(open(RF/'per_class.csv', encoding='utf8'))}
        gates = read_json(RF/'gates.json')['FT1']
        rel = read_json(RF/'c1_relation.json')
        init = read_json(RF/'init_question.json')['scopes']
        boot = read_json(RF/'paired_bootstrap.json')['results']
        trs = read_json(RF/'transitions_summary.json')['transitions']
        perf = read_json(RF/'performance.json')
        man = read_json(UF/'train/run_manifest.json')
        ex = read_json(RF/'export_verification.json')
        initr = read_json(RF/'init_report.json')
        cov = read_json(RF/'coverage_audit.json')
        vr = read_json(RF/'visual_review.json')
        res = read_json(RF/'resource_estimate.json')
        epochs = read_jsonl(UF/'train/epochs.jsonl')
        dec = decide(gates['status'], rel['classification'], comp, pc)
        write_json(RF/'decision.json', dict(at=now(), legacy_gate=gates['status'], C1_relation=rel['classification'], **dec, execution='COMPLETE'))
        L = ['# FT1 (B0-FT-NB1) — khởi tạo B0 + công thức NB1, đánh giá trên validation', '',
             f"Ngày {now()[:10]}. Kế hoạch `docs/AGENT_EXECUTION_PLAN_B0_FT_NB1.md`; protocol `configs/b0_ft_nb1_v1/protocol.json` (sha `{sha(CF/'protocol.json')[:12]}…`), khóa trước khi train.", '',
             '## Kết luận (bốn trục tách riêng)', '',
             f"- **Execution: COMPLETE.** Một run seed 2026, {man['updates']} successful update / {man['epochs']} epoch, criterion.update {man['criterion_updates']}, EMA.update {man['EMA_updates']}, retry AMP {man['retries']}. Ứng viên duy nhất: EMA cuối epoch 60.",
             f"- **Legacy gate so B0: {gates['status']}** — " + '; '.join(f"{c}: {'PASS' if gates[c]['passes'] else 'trượt ' + ', '.join(gates[c]['failed'])}" for c in ['full_vs_deployed', 'full_vs_B0_refit', 'held_vs_deployed', 'held_vs_B0_refit']) + '.',
             f"- **Quan hệ với C1: {rel['classification']}** (quy tắc mục 8.3, epsilon 1e-12, cả full40_refit và merged_held40).",
             f"- **Giới hạn bằng chứng:** val40 dùng nhiều vòng, không phải kiểm chứng độc lập; một seed; 8 inferred group không phải bệnh nhân; test lịch sử không chạy lại.",
             f"- Theo ma trận mục 9 → dòng {dec['row']}: **{dec['next_action']}**. B0 tiếp tục phục vụ, C1 giữ nguyên làm mốc nghiên cứu; không deploy, không mở run khác.", '',
             '## 1. Thiết kế và tính tương đương với NB1', '',
             f"- Thay đổi thuật toán duy nhất: khởi tạo từ toàn bộ B0 (payload `ema`, FP16→FP32, {initr['exact_equal_after_cast']}/708 tensor bằng nhau, strict, {initr['BN_layers']} BN giữ buffer nguồn, cả head one2many/one2one, không khởi tạo lại tensor nào). NB1: COCO, 696/708 tensor, 12 tensor head khởi tạo lại (`recipe_diff.json`).",
             '- Pool/order sao chép byte-for-byte (sha trùng NB1); `data.py`, `Engine.window/end_epoch`, train_args, nhóm tham số 126/114/126, LR/criterion/AMP/EMA dùng nguyên code NB1; cùng môi trường (python/torch/cuda/Ultralytics 8.4.173).',
             f"- QA: data parity 32 input khớp config NB1 và trace train thực tế của NB1; step0 FT1 tái lập B0 chính xác trên val 6/7/8 (raw và record); accumulation chênh {read_json(RF/'training_checks.json')['accumulation']['relative_grad_difference']:.4f}; resume khớp tuyệt đối; export/reload ổn định.",
             f"- Coverage (giữ nguyên, không sửa): nodule {cov['per_class'][4]['unique_GT_in_scheduled_tiles']}/{cov['per_class'][4]['GT']} GT xuất hiện trong tile, hypertrophic {cov['per_class'][7]['unique_GT_in_scheduled_tiles']}/{cov['per_class'][7]['GT']}; 5 parent full fallback; 28 parent có 1–2 tile lặp 15–180 lần; 3 tile rỗng `empty_unverified_negative`.",
             '- B0 đã có lịch sử học trên da; hai nhánh chỉ cùng ngân sách của giai đoạn train đang so, không cùng tổng chi phí học. Không diễn giải thành kiến trúc tốt hơn.', '',
             '## 2. Bảng 4 model cùng phương pháp (40 val, 4.491 GT)', '',
             'AP50–95@500 từ raw top500 (không phụ thuộc ngưỡng). `full40_fixed` = ngưỡng lịch sử B0, chỉ mô tả; `merged_held40` là phân tích phát triển chính.', '',
             '| Model | Scope | TP | FP | Recall | Tiny | Precision | FP/ảnh | Macro acne | Macro-F1 | AP50–95 |', '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for k, lab in MODELS:
            for s in ['full40_fixed', 'full40_refit', 'merged_held40']:
                r = comp[(lab, s)]
                L.append(f"| {k} | {s} | {r['TP']} | {r['FP']} | {F(float(r['recall']))} | {F(float(r['small_recall']))} | {F(float(r['precision']))} | {F(float(r['FP_per_image']), 2)} | {F(float(r['macro_acne_recall']))} | {F(float(r['macro_F1']))} | {F(float(r['AP50_95_500']))} |")
        L += ['', '### Từng lớp (merged_held40): recall / precision', '', '| Lớp | B0 | NB1 | C1 | FT1 |', '|---|---|---|---|---|']
        for l in LABELS:
            L.append(f"| {l} | " + ' | '.join(f"{F(float(pc[(lab, 'merged_held40', l)]['recall']))} / {F(float(pc[(lab, 'merged_held40', l)]['precision']))} ({pc[(lab, 'merged_held40', l)]['TP']}/{pc[(lab, 'merged_held40', l)]['GT']})" for _, lab in MODELS) + ' |')
        L += ['', '## 3. Trục A — legacy gate so B0 (hàm gốc, không đổi)', '', '| So sánh | Kết quả | Điều kiện trượt |', '|---|---|---|']
        L += [f"| {c} | {'PASS' if gates[c]['passes'] else 'FAIL'} | {', '.join(gates[c]['failed']) or '—'} |" for c in ['full_vs_deployed', 'full_vs_B0_refit', 'held_vs_deployed', 'held_vs_B0_refit']]
        L += ['', 'held_vs_deployed giữ mốc B0 deployed full40 để bảo toàn lịch sử (khác phép so cùng scope).', '',
              f"## 4. Trục B — FT1 so C1: {rel['classification']}", '', '| Chỉ số | full40_refit FT1 / C1 | merged_held40 FT1 / C1 |', '|---|---|---|']
        for k in rel['scopes']['merged_held40']:
            a, b = rel['scopes']['full40_refit'][k], rel['scopes']['merged_held40'][k]
            L.append(f"| {k} | {F(a['FT1'])} / {F(a['C1'])} ({a['status']}) | {F(b['FT1'])} / {F(b['C1'])} ({b['status']}) |")
        L += ['', f"C1 cần 2 detector (20,75 pass/ảnh), FT1 1 detector (10,375 pass/ảnh). Đo cùng session: B0 p50/p95 {perf['cells']['B0']['p50_ms']:.0f}/{perf['cells']['B0']['p95_ms']:.0f} ms, C1 {perf['cells']['C1']['p50_ms']:.0f}/{perf['cells']['C1']['p95_ms']:.0f} ms, FT1 {perf['cells']['FT1']['p50_ms']:.0f}/{perf['cells']['FT1']['p95_ms']:.0f} ms (FT1/C1 p50 ×{perf['ratios']['FT1_over_C1_p50']:.2f}); timing hợp lệ: {perf['timing_valid']}.", '',
              '## 5. Câu hỏi khởi tạo — FT1 (B0-init) so NB1 (COCO-init)', '', '| Chỉ số | full40_refit Δ | merged_held40 Δ |', '|---|---|---|']
        for k in ['recall', 'small_recall', 'precision', 'FP_per_image', 'AP50_95', 'macro_acne_recall', 'macro_F1', 'recall_nodule', 'recall_melasma', 'recall_atrophic_scar', 'recall_hypertrophic_scar', 'recall_open_comedo', 'recall_papule']:
            L.append(f"| {k} | {F(init['full40_refit'][k]['delta'])} | {F(init['merged_held40'][k]['delta'])} |")
        L += ['', 'Kết luận trong phạm vi một seed và khi parity đạt; không khẳng định tổng quát.', '',
              '## 6. GT transitions (theo annotation ID) và bất định', '']
        for ref in ['B0', 'NB1', 'C1']:
            t = trs[f'merged_held40|FT1_vs_{ref}']
            b = boot['merged_held40'][f'FT1_minus_{ref}']
            L.append(f"- FT1 so {ref} (merged-held): cả hai {t['overall'].get('both', 0)}, FT1 thêm {t['overall'].get('gain', 0)}, FT1 mất {t['overall'].get('loss', 0)}; tiny thêm/mất {t['tiny'].get('gain', 0)}/{t['tiny'].get('loss', 0)} (ròng {t['tiny_net']:+d}). "
                     f"Bootstrap 2.000 (8 group): Δrecall {F(b['recall']['point'])} [{F(b['recall']['CI95'][0])}; {F(b['recall']['CI95'][1])}], Δtiny {F(b['small_recall']['point'])} [{F(b['small_recall']['CI95'][0])}; {F(b['small_recall']['CI95'][1])}], Δprecision {F(b['precision']['point'])} [{F(b['precision']['CI95'][0])}; {F(b['precision']['CI95'][1])}], ΔFP/ảnh {F(b['FP_per_image']['point'], 2)} [{F(b['FP_per_image']['CI95'][0], 2)}; {F(b['FP_per_image']['CI95'][1], 2)}].")
        L += ['', 'Lớp bảo vệ theo bootstrap FT1−B0 (merged-held): ' + '; '.join(f"{k} {F(boot['merged_held40']['FT1_minus_B0'][k]['point'])} [{F(boot['merged_held40']['FT1_minus_B0'][k]['CI95'][0])}; {F(boot['merged_held40']['FT1_minus_B0'][k]['CI95'][1])}]" for k in ['recall_nodule', 'recall_atrophic_scar', 'recall_hypertrophic_scar', 'recall_melasma']) + '. CI không thay gate; 8 group, val dùng lại.', '',
              f"Panel `panel/FT1_vs_B0_merged_held.jpg` ({len(vr['cases'])} ca theo quy tắc cố định). Nhận xét kỹ thuật: {vr.get('notes', {}).get('general', 'xem visual_review.json')}", '',
              '## 7. Quá trình train và chi phí', '',
              f"- Loss/ảnh trung bình epoch 1 → 60: {epochs[0]['mean_loss_per_image']:.3f} → {epochs[-1]['mean_loss_per_image']:.3f}; grad norm trước clip tối đa {max(e['max_preclip'] for e in epochs):.1f}; retry {man['retries']}; affine fallback {sum(e['affine_fallback'] for e in epochs)}/{sum(e['affine_fallback']+e['affine_applied'] for e in epochs)} full input.",
              f"- Thời gian train {man['session_seconds']/3600:.2f} h, VRAM đỉnh {man['peak_reserved_GiB']:.2f} GiB. final_EMA sha `{ex['EMA']['sha256'][:16]}…` khớp last.pt FP16; EMA khác live và khác B0.",
              f"- Sự cố môi trường trước run chính: máy bị bóp CPU ở cấp hệ thống và có app GPU của người dùng; dry-run PASS kỹ thuật nhưng số đo tốc độ không hợp lệ. Người dùng đã sửa nguồn/chế độ và tắt app; đo lại {res['clean_measurement']['median_s_per_update']:.3f} s/update trước khi khóa (`technical_history.json`).",
              f"- Ngân sách: GPU {used('gpu')/3600:.2f}/4 h, CPU {used('cpu')/3600:.2f}/4 h, artifact {storage()['new_GiB']:.2f}/6 GiB.", '',
              '## 8. Giới hạn', '', '- Val40 là tập phát triển dùng nhiều vòng; ngưỡng merged-held chỉ tránh fit trên chính held. Một seed; NB1 cũng một seed.',
              '- B0 đã học da trước; so sánh chỉ cô lập nguồn khởi tạo trong cùng công thức/ngân sách giai đoạn này.', '- Coverage tile của nodule/hypertrophic vẫn hạn chế (giữ nguyên để cô lập biến).',
              '- Annotation completeness source-stated; FP so với nhãn nguồn. Không có cohort độc lập; không tuyên bố selfie/lâm sàng.', '',
              '## 9. Phạm vi đã giữ', '', 'Không chạy lại 45 test lịch sử; không đổi coverage/LR/epoch/loss/search/gate; không chọn epoch 20/40/live; không thêm seed/model; không deploy; không sửa thư mục NB1/C1/B0 cũ, API/demo/serving; không commit/push.', '']
        (RF/'FINAL_REPORT.md').write_text('\n'.join(L), encoding='utf-8')
        nxt = {1: 'Giữ FT1 làm ứng viên detector đơn. Bước kế tiếp: kế hoạch xác nhận riêng (thêm seed và/hoặc cohort độc lập khóa trước) trước mọi đề xuất triển khai.',
               2: 'Giữ cả FT1 và C1 làm ứng viên; trình bày đánh đổi chất lượng/chi phí cho người quyết định; xác nhận thêm ở kế hoạch riêng.',
               3: 'Báo cải thiện nghiên cứu và các điều kiện còn trượt; B0 serving và C1 ứng viên giữ nguyên. Nếu tiếp tục: thiết kế riêng tách thay đổi coverage/nhãn biên (chỉ tài liệu, chưa chạy).',
               4: 'Đóng giả thuyết khởi tạo trong phạm vi một seed; không tăng epoch/đổi LR/chọn checkpoint để cứu. Nếu tiếp tục: thiết kế riêng cho coverage/manifest (chỉ tài liệu).'}[dec['row']]
        (RF/'NEXT_ACTION.md').write_text('\n'.join(['# Bước tiếp theo', '', f"**{dec['next_action']}** (ma trận mục 9, dòng {dec['row']}; legacy gate {gates['status']}, quan hệ C1 {rel['classification']}).", '', nxt, '',
                                                   'Không tự chấm lại 45 test, không thêm seed 43/44, không train detector khác chỉ vì còn ngân sách, không deploy.', '']), encoding='utf-8')
        h = comp[('FT1_B0-FT-NB1_EMA60', 'merged_held40')]
        (RF/'MODEL_CARD.md').write_text('\n'.join([
            '# Model card — FT1 (B0-FT-NB1, EMA epoch 60)', '', f"- Trạng thái: **ứng viên nghiên cứu, không phục vụ**. Legacy gate {gates['status']}; quan hệ C1 {rel['classification']}.",
            f"- Weights: `runs/b0_ft_nb1_v1/train/final_EMA.pt` sha `{ex['EMA']['sha256']}` (FP16, 8 lớp, YOLO26s one2one).",
            f"- Khởi tạo: B0 `{B0_SHA[:16]}…` (toàn bộ 708 tensor). Dữ liệu: 190 ảnh train AcneDet (pool full + tile1920 của NB1), seed 2026, 60 epoch / 5.700 update, AdamW 2e-4→2e-6.",
            '- Lớp: closed_comedo, open_comedo, papule, pustule, nodule, melasma, atrophic_scar, hypertrophic_scar.',
            '- Inference: P0 (full + tile1920 overlap 25%, 1280 rect, FP16, floor 0,001, NMS 0,70, top500), ngưỡng theo lớp từ search V3.1/V4.',
            f"- Validation (40 ảnh, merged-held, phát triển): recall {F(float(h['recall']))}, tiny {F(float(h['small_recall']))}, precision {F(float(h['precision']))}, FP/ảnh {F(float(h['FP_per_image']), 2)}, AP50–95 {F(float(h['AP50_95_500']))}.",
            '- Không có đánh giá độc lập; không dùng cho selfie/lâm sàng; nhãn nguồn chưa được xác minh độc lập.', '']), encoding='utf-8')
        (RF/'RUNBOOK.md').write_text('\n'.join([
            '# RUNBOOK — b0_ft_nb1_v1', '', 'Tại `E:\\Project\\BinSpa_AI`, theo thứ tự đã chạy (mỗi lệnh GPU một tiến trình; GPU không có app khác, máy không bị bóp nguồn):', '', '```powershell',
            '.\\venv\\Scripts\\python.exe -m scripts.b0_ft_nb1_v1.preflight        # FT-00',
            '.\\venv\\Scripts\\python.exe -m scripts.b0_ft_nb1_v1.lock             # FT-01',
            '.\\venv\\Scripts\\python.exe -m scripts.b0_ft_nb1_v1.sampling         # FT-02',
            '.\\venv\\Scripts\\python.exe -m scripts.b0_ft_nb1_v1.init_check       # FT-03',
            '.\\venv\\Scripts\\python.exe -m scripts.b0_ft_nb1_v1.training_checks  # FT-04 (GPU)',
            '.\\venv\\Scripts\\python.exe -m scripts.b0_ft_nb1_v1.train --dryrun 50  # FT-05 (GPU)',
            '.\\venv\\Scripts\\python.exe -m scripts.b0_ft_nb1_v1.lock_main        # FT-05 estimate + FT-06 locks (needs reports/b0_ft_nb1_v1/speed_after_power_fix.json)',
            '.\\venv\\Scripts\\python.exe -m scripts.b0_ft_nb1_v1.train            # FT-07 (GPU, ~0.9 h)',
            '.\\venv\\Scripts\\python.exe -m scripts.b0_ft_nb1_v1.infer            # FT-08, FT-09 (GPU)',
            '.\\venv\\Scripts\\python.exe -m scripts.b0_ft_nb1_v1.evaluate         # FT-10',
            '.\\venv\\Scripts\\python.exe -m scripts.b0_ft_nb1_v1.analysis         # FT-11',
            '.\\venv\\Scripts\\python.exe -m scripts.b0_ft_nb1_v1.latency          # FT-11 (GPU)',
            '.\\venv\\Scripts\\python.exe -m scripts.b0_ft_nb1_v1.report           # FT-12, FT-13', '```', '',
            'Run bị ngắt: kiểm `runs/b0_ft_nb1_v1/train/run_manifest.json` rồi `... train --resume` (chỉ last.pt của FT1). Run COMPLETE không chạy lại. Các bước lock/infer từ chối ghi đè artifact đã có.',
            'Số đo tốc độ trong `speed_*.json` được tạo bằng script chẩn đoán tạm (không thuộc pipeline); xem `technical_history.json`.', '']), encoding='utf-8')
    task('FT-12', 'DONE', f"FINAL_REPORT.md, NEXT_ACTION.md ({dec['next_action']}), MODEL_CARD.md, decision.json")
    task('FT-13', 'IN_PROGRESS', 'handoff')
    prot = protected_check()
    user = read_json(RF/'protected_files.json')['user_in_progress_not_asserted']
    q = command(['nvidia-smi', '--query-compute-apps=pid,process_name', '--format=csv,noheader'])['stdout'].strip()
    sess = read_json(RF/'gpu_sessions.json')+read_json(RF/'cpu_sessions.json')
    running = [s['name'] for s in sess if s.get('status') == 'RUNNING' and s['name'] != 'FT-12_13_report']
    from scripts.skin_multicondition_v1.common import RUNS
    gl = (RUNS/'gpu.lock').exists()
    write_json(RF/'handoff.json', dict(
        at=now(), execution='COMPLETE', legacy_gate=gates['status'], C1_relation=rel['classification'], decision=dec, serving_unchanged=True, B0_kept=True, C1_kept=True,
        test_rerun=False, main_run=dict(successful_updates=man['updates'], epochs=man['epochs'], EMA_updates=man['EMA_updates'], criterion_updates=man['criterion_updates'], retries=man['retries']),
        hashes=dict(FT1_final_EMA=ex['EMA']['sha256'], FT1_final_live=ex['live']['sha256'], B0=B0_SHA, NB1=NB1_SHA, protocol=sha(CF/'protocol.json'), pool=sha(CF/'pool_manifest.jsonl'), order=sha(CF/'sample_order.jsonl'),
                    FT1_predictions=sha(FT1_REC)), code=code_hashes(), protected_verified=prot, user_in_progress_files_unchanged={p: sha(p) == h for p, h in user.items()},
        cost=dict(GPU_hours=used('gpu')/3600, CPU_hours=used('cpu')/3600, storage=storage()), remaining_jobs=len(running)+int(gl), gpu_compute_apps=q,
        artifacts=sorted(p.relative_to(ROOT).as_posix() for p in RF.rglob('*') if p.is_file()), runbook='reports/b0_ft_nb1_v1/RUNBOOK.md'))
    ok = not running and not gl
    task('FT-13', 'DONE' if ok else 'BLOCKED', f"handoff.json; protected {prot['hashed']} unchanged; remaining jobs {len(running)+int(gl)}")
    print('REPORT', dec, gates['status'], rel['classification'], ok, flush=True)


if __name__ == '__main__':
    main()
