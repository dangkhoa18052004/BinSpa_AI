"""C2-09 conclusion (FINAL_REPORT.md, NEXT_ACTION.md, decision.json) and C2-10 handoff (RUNBOOK.md, handoff.json, protected check)."""
import csv
from .common import *

F = lambda x, n=4: '—' if x is None else f'{x:.{n}f}'
SYS = [('B0', 'B0'), ('C1', 'C1_B0+NB1_routed'), ('FT2', 'FT2_shifted_context_EMA60'), ('C2', 'C2_FT2+B0_routed')]
LAB = dict(SYS)
COMPS = ['full_vs_deployed', 'full_vs_B0_refit', 'held_vs_deployed', 'held_vs_B0_refit']


def ci(b, k, n=4):
    v = b[k]
    return f"{F(v['point'], n)} [{F(v['CI95'][0], n)}; {F(v['CI95'][1], n)}]" if v['CI95'] else F(v['point'], n)


def main():
    protected_check()
    task('C2-09', 'IN_PROGRESS', 'report')
    with session('cpu', 'C2-09_10_report'):
        comp = {(r['model'], r['scope']): r for r in csv.DictReader(open(RF/'comparison.csv', encoding='utf8'))}
        pc = {(r['model'], r['scope'], r['label']): r for r in csv.DictReader(open(RF/'per_class.csv', encoding='utf8'))}
        gj = read_json(RF/'gates.json')
        g = gj['C2']
        rel = read_json(RF/'c1_relation.json')
        cv = read_json(RF/'c2_vs_ft2.json')
        boot = read_json(RF/'paired_bootstrap.json')['results']['merged_held40']
        trs = read_json(RF/'transitions_summary.json')['transitions']
        an = read_json(RF/'analysis.json')
        mt = read_json(RF/'merge_trace_summary.json')
        perf = read_json(RF/'performance.json')
        vr = read_json(RF/'visual_review.json')
        prot = cv['protected']
        d = cv['deltas']['merged_held40']
        H = lambda k, x: float(comp[(LAB[k], 'merged_held40')][x])
        act = 'KEEP_C2_AS_DEVELOPMENT_CANDIDATE' if g['status'] == 'PASS' else 'REPORT_C2_IMPROVEMENTS_AND_FAILED_CONDITIONS_KEEP_EXISTING_CANDIDATES'
        failed = {c: g[c]['failed'] for c in COMPS if not g[c]['passes']}
        worse = {s: [k for k, r in rel['scopes'][s].items() if r['status'] == 'worse'] for s in rel['scopes']}
        better = {s: [k for k, r in rel['scopes'][s].items() if r['status'] == 'better'] for s in rel['scopes']}
        ms = an['mechanism_summary']['merged_held40']
        write_json(RF/'decision.json', dict(at=now(), execution='COMPLETE', legacy_gate=g['status'], failed_conditions=failed, C1_relation=rel['classification'], next_action=act,
                                            rule='configs/c2_ft2_b0_routing_v1/protocol.json -> decision (locked before scoring)', deploy=False, independent_confirmation=False))
        cp = perf['cells']
        L = ['# C2 — FT2 làm detector chính, B0 phụ trách nodule và sẹo phì đại (đánh giá phát triển, không train)', '',
             f"Ngày {now()[:10]}. Protocol `configs/c2_ft2_b0_routing_v1/protocol.json` (sha `{sha(CF/'protocol.json')[:12]}…`) khóa trước khi có output C2. Routing được đề xuất **sau khi xem validation của FT2** → bằng chứng phát triển trên val40 dùng lại, chưa độc lập.", '',
             '## Kết luận', '',
             f"- **Execution: COMPLETE.** Không train. B0 raw P0 (tái dùng, tái lập cache 40/40) + FT2-EMA60 raw P0 chạy lại (tái lập cache 40/40) → routing cố định → NMS 0,70 theo lớp → cap 2000 → top500 chung → ngưỡng. QA ghép PASS; online = offline trên val 6/7/8 trước khi chấm và 40/40 khi đo latency.",
             f"- **Legacy gate so B0: {g['status']}** — " + ('; '.join(f"{c}: trượt {', '.join(v)}" for c, v in failed.items()) if failed else 'cả 4 phép so PASS') + f"; các phép còn lại PASS. (FT2: {gj['references']['FT2']['status']}; C1: {gj['references']['C1'].get('status') or 'FAIL'}.)",
             f"- **Nodule/sẹo sau pipeline thực tế (merged-held):** nodule C2 {prot['nodule']['merged_held40']['C2']} = B0 {prot['nodule']['merged_held40']['B0']} (FT2 {prot['nodule']['merged_held40']['FT2']}); hypertrophic {prot['hypertrophic_scar']['merged_held40']['C2']} (B0 {prot['hypertrophic_scar']['merged_held40']['B0']}, FT2 {prot['hypertrophic_scar']['merged_held40']['FT2']}); "
             f"atrophic {prot['atrophic_scar']['merged_held40']['C2']} (B0 {prot['atrophic_scar']['merged_held40']['B0']}, FT2 {prot['atrophic_scar']['merged_held40']['FT2']}); melasma {prot['melasma']['merged_held40']['C2']} (B0 {prot['melasma']['merged_held40']['B0']}, FT2 {prot['melasma']['merged_held40']['FT2']}). "
             f"Precision held nodule {F(prot['nodule']['precision_held']['C2'])} (B0 {F(prot['nodule']['precision_held']['B0'])}), hypertrophic {F(prot['hypertrophic_scar']['precision_held']['C2'])} (B0 {F(prot['hypertrophic_scar']['precision_held']['B0'])}). "
             f"Điều kiện trượt duy nhất là nodule so mốc **deployed** (18/32 ở ngưỡng lịch sử của B0); cùng scope merged-held, nodule C2 bằng B0 (17/32).",
             f"- **So FT2:** recall {F(H('FT2', 'recall'))} → {F(H('C2', 'recall'))}, tiny {F(H('FT2', 'small_recall'))} → {F(H('C2', 'small_recall'))}, precision {F(H('FT2', 'precision'))} → {F(H('C2', 'precision'))}, FP/ảnh {F(H('FT2', 'FP_per_image'), 2)} → {F(H('C2', 'FP_per_image'), 2)}, AP50–95 {F(d['AP50_95']['FT2'])} → {F(d['AP50_95']['C2'])}, macro-F1 {F(H('FT2', 'macro_F1'))} → {F(H('C2', 'macro_F1'))}: giữ phần cải thiện của FT2 và sửa nodule; FP/ảnh tăng nhẹ.",
             f"- **So C1: {rel['classification']}** (quy tắc 8.3, epsilon 1e-12). Kém C1 ở merged-held: {', '.join(worse['merged_held40']) or '—'}; full40_refit: {', '.join(worse['full40_refit']) or '—'}. Tốt hơn ở merged-held: {', '.join(better['merged_held40'])}.",
             f"- **Chi phí:** 2 detector, 20,75 pass/ảnh (FT2: 1 detector, 10,375). Đo cùng session (hợp lệ: {perf['timing_valid']}): p50/p95 B0 {cp['B0']['p50_ms']:.0f}/{cp['B0']['p95_ms']:.0f} ms, C1 {cp['C1']['p50_ms']:.0f}/{cp['C1']['p95_ms']:.0f}, FT2 {cp['FT2']['p50_ms']:.0f}/{cp['FT2']['p95_ms']:.0f}, C2 {cp['C2']['p50_ms']:.0f}/{cp['C2']['p95_ms']:.0f} ms → C2/FT2 p50 ×{perf['ratios']['C2_over_FT2_p50']:.2f}, C2/C1 ×{perf['ratios']['C2_over_C1_p50']:.2f}. VRAM 3 detector nạp {perf['VRAM_loaded']['after_FT2_load_GiB']:.2f} GiB; đỉnh mỗi lần gọi C2 {cp['C2']['peak_allocated_GiB_in_call']:.2f} GiB.",
             f"- **Quyết định (đã khóa): {act}.** B0 tiếp tục phục vụ; C1, FT1, FT2 giữ nguyên; không deploy, không thử routing khác.", '',
             '## 1. Bảng bốn hệ thống (40 val, 4.491 GT, cùng fold/search/evaluator)', '',
             'AP50/AP50–95@500 từ raw top500 (không phụ thuộc ngưỡng). `full40_fixed` = ngưỡng lịch sử B0, chỉ mô tả; `merged_held40` là phân tích chính.', '',
             '| Hệ thống | Scope | TP | FP | FN | Recall | Tiny | Precision | FP/ảnh | Macro acne | Macro-F1 | AP50 | AP50–95 |', '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for k, lab in SYS:
            for s in ['full40_fixed', 'full40_refit', 'merged_held40']:
                r = comp[(lab, s)]
                L.append(f"| {k} | {s} | {r['TP']} | {r['FP']} | {r['FN']} | {F(float(r['recall']))} | {F(float(r['small_recall']))} | {F(float(r['precision']))} | {F(float(r['FP_per_image']), 2)} | {F(float(r['macro_acne_recall']))} | {F(float(r['macro_F1']))} | {F(float(r['AP50']))} | {F(float(r['AP50_95_500']))} |")
        L += ['', '### Từng lớp (merged_held40): recall / precision (TP/GT) — nguồn trong C2', '', '| Lớp | Nguồn C2 | B0 | C1 | FT2 | C2 |', '|---|---|---|---|---|---|']
        for i, l in enumerate(LABELS):
            L.append(f"| {l} | {ROUTE2[i]} | " + ' | '.join(f"{F(float(pc[(lab, 'merged_held40', l)]['recall']))} / {F(float(pc[(lab, 'merged_held40', l)]['precision']))} ({pc[(lab, 'merged_held40', l)]['TP']}/{pc[(lab, 'merged_held40', l)]['GT']})" for _, lab in SYS) + ' |')
        L += ['', '### Từng lớp (full40_refit): recall (TP/GT)', '', '| Lớp | B0 | C1 | FT2 | C2 |', '|---|---|---|---|---|']
        for l in LABELS:
            L.append(f"| {l} | " + ' | '.join(f"{F(float(pc[(lab, 'full40_refit', l)]['recall']))} ({pc[(lab, 'full40_refit', l)]['TP']}/{pc[(lab, 'full40_refit', l)]['GT']})" for _, lab in SYS) + ' |')
        L += ['', '## 2. Legacy gate so B0 (hàm gốc, 4 phép so, không nới)', '', '| So sánh | C2 | Điều kiện trượt |', '|---|---|---|']
        L += [f"| {c} | {'PASS' if g[c]['passes'] else 'FAIL'} | {', '.join(g[c]['failed']) or '—'} |" for c in COMPS]
        L += ['', 'held_vs_deployed giữ mốc B0 deployed full40 (nodule 18/32 ở ngưỡng lịch sử) để bảo toàn lịch sử; khác phép so cùng scope.', '',
              f"## 3. C2 so C1: {rel['classification']}", '', '| Chỉ số | full40_refit C2 / C1 | merged_held40 C2 / C1 |', '|---|---|---|']
        for k in rel['scopes']['merged_held40']:
            a, b = rel['scopes']['full40_refit'][k], rel['scopes']['merged_held40'][k]
            L.append(f"| {k} | {F(a['C2'])} / {F(a['C1'])} ({a['status']}) | {F(b['C2'])} / {F(b['C1'])} ({b['status']}) |")
        L += ['', '## 4. C2 so FT2 (và B0) — delta', '', '| Chỉ số | merged-held FT2 → C2 (Δ) | full40_refit FT2 → C2 (Δ) | B0 merged-held |', '|---|---|---|---|']
        dr = cv['deltas']['full40_refit']
        for k in ['recall', 'small_recall', 'precision', 'FP_per_image', 'AP50_95', 'macro_acne_recall', 'macro_F1'] + [f'recall_{l}' for l in LABELS] + [f'precision_{LABELS[c]}' for c in [4, 5, 6, 7]]:
            n = 2 if k == 'FP_per_image' else 4
            L.append(f"| {k} | {F(d[k]['FT2'], n)} → {F(d[k]['C2'], n)} ({F(d[k]['delta_C2_minus_FT2'], n)}) | {F(dr[k]['FT2'], n)} → {F(dr[k]['C2'], n)} ({F(dr[k]['delta_C2_minus_FT2'], n)}) | {F(d[k]['B0'], n)} |")
        L += ['', '## 5. Routing, cap chung và cơ chế thay đổi', '',
              f"- Mức raw top500 (trước ngưỡng), {mt['images_at_500']}/40 ảnh đầy 500; trung bình {mt['mean_output']['FT2']:.0f} box FT2 + {mt['mean_output']['B0']:.0f} box B0 mỗi ảnh.",
              f"- Box lớp-B0 (nodule/hypertrophic) so B0 đơn lẻ: bị cap chung đẩy ra {mt['routed_class_boxes_removed_by_shared_cap']['B0']}, được thêm nhờ slot trống {mt['routed_class_boxes_added_from_freed_slots']['B0']}.",
              f"- Box lớp-FT2 so FT2 đơn lẻ: bị đẩy ra {mt['routed_class_boxes_removed_by_shared_cap']['FT2']}, được thêm {mt['routed_class_boxes_added_from_freed_slots']['FT2']}. Routing bỏ khỏi top500 riêng của từng model: B0 {sum(mt['other_class_boxes_dropped_by_routing_from_model_alone_top500']['B0'].values())} box lớp khác, FT2 {sum(mt['other_class_boxes_dropped_by_routing_from_model_alone_top500']['FT2'].values())} box nodule/hypertrophic.",
              f"- Cơ chế GT đổi trạng thái (merged-held), lớp B0 phụ trách so B0 đơn lẻ: {ms['B0_classes_vs_B0_alone'] or 'không có'}; lớp FT2 phụ trách so FT2 đơn lẻ: {ms['FT2_classes_vs_FT2_alone']}. Toàn bộ thay đổi ở lớp FT2 do ngưỡng được chọn lại trên output C2 (không do cap/routing); nodule không đổi so B0; hypertrophic thêm 1 nhờ slot trống (cap). Chi tiết `mechanism_by_id.csv`.",
              f"- Box khác lớp chồng vùng IoU ≥ 0,5 trên ngưỡng (quy tắc C1, merged-held): " + ', '.join(f"{k} {v.get('pairs', 0)} cặp" for k, v in an['same_region_multiclass']['merged_held40'].items()) + f"; nguồn cặp trong C2: {', '.join(f'{k[8:]} {v}' for k, v in an['same_region_multiclass']['merged_held40']['C2'].items() if k.startswith('sources:'))}.", '',
              '## 6. GT transitions (theo annotation ID) và bất định (merged-held)', '']
        for ref in ['B0', 'C1', 'FT2']:
            t = trs[f'merged_held40|C2_vs_{ref}']
            b = boot[f'C2_minus_{ref}']
            L.append(f"- C2 so {ref}: cả hai {t['overall'].get('both', 0)}, C2 thêm {t['overall'].get('gain', 0)}, C2 mất {t['overall'].get('loss', 0)}; tiny thêm/mất {t['tiny'].get('gain', 0)}/{t['tiny'].get('loss', 0)} (ròng {t['tiny_net']:+d}); "
                     f"nodule thêm/mất {t['by_class']['nodule'].get('gain', 0)}/{t['by_class']['nodule'].get('loss', 0)}, hypertrophic {t['by_class']['hypertrophic_scar'].get('gain', 0)}/{t['by_class']['hypertrophic_scar'].get('loss', 0)}, atrophic {t['by_class']['atrophic_scar'].get('gain', 0)}/{t['by_class']['atrophic_scar'].get('loss', 0)}. "
                     f"Bootstrap 2.000 (8 group): Δrecall {ci(b, 'recall')}, Δtiny {ci(b, 'small_recall')}, Δprecision {ci(b, 'precision')}, ΔFP/ảnh {ci(b, 'FP_per_image', 2)}, Δnodule {ci(b, 'recall_nodule')}, Δhypertrophic {ci(b, 'recall_hypertrophic_scar')}.")
        L += ['', 'CI không thay gate; 8 inferred group không phải bệnh nhân; val dùng lại nhiều vòng.', '',
              f"Panel `panel/C2_vs_B0_merged_held.jpg`, `panel/C2_vs_FT2_merged_held.jpg` (quy tắc cố định trước chấm, ca mất trước ca thêm). Nhận xét kỹ thuật: {vr['notes']['general']}", '',
              '## 7. Chi phí thực hiện', '', f"GPU {used('gpu')/3600:.2f}/1 h, CPU {used('cpu')/3600:.2f}/2 h, artifact {storage()['new_GiB']:.2f}/3 GiB (ổ còn {storage()['free_GiB']:.0f} GiB).", '',
              '## 8. Giới hạn', '', '- Routing chọn sau khi xem kết quả FT2 trên cùng val40; ngưỡng merged-held chỉ tránh fit trên chính held. Không phải kiểm chứng độc lập.',
              '- Một seed cho FT2; nodule chỉ 32 GT (mỗi GT ≈ 3 điểm recall). Annotation completeness source-stated; FP so với nhãn nguồn. Không tuyên bố selfie/lâm sàng.', '',
              '## 9. Phạm vi đã giữ', '', 'Không train/fine-tune, không thêm seed/model/routing, không đổi checkpoint/profile/gate/search, không dùng GT để ghép, không chạy 45 test, không deploy, không sửa B0/C1/FT1/FT2/API/demo, không commit/push.', '']
        (RF/'FINAL_REPORT.md').write_text('\n'.join(L), encoding='utf-8')
        nxt = ('Giữ C2 làm ứng viên phát triển (không deploy, chưa kiểm chứng độc lập). Bước kế tiếp đề xuất: kế hoạch xác nhận riêng trên dữ liệu chưa dùng / seed khác, khóa trước.' if g['status'] == 'PASS' else
               f"Báo cải thiện của C2 (so B0 ở recall/tiny/precision/FP/AP; so FT2 ở nodule và macro) và điều kiện còn trượt ({'; '.join(f'{c}: {v}' for c, v in failed.items())}). Giữ B0 serving, C1/FT1/FT2 nguyên trạng; không thử thêm routing, không nới gate. "
               'Nếu tiếp tục: chỉ một kế hoạch xác nhận riêng (dữ liệu độc lập hoặc seed khác) khóa trước; câu hỏi mốc nodule deployed 18/32 cần được người quyết định xem xét chứ không sửa trong vòng này.')
        (RF/'NEXT_ACTION.md').write_text('\n'.join(['# Bước tiếp theo', '', f"**{act}** (legacy gate {g['status']}; quan hệ C1 {rel['classification']}).", '', nxt, '',
                                                   'Không tự chạy 45 test, không train/thử routing khác trong vòng này, không deploy.', '']), encoding='utf-8')
        (RF/'RUNBOOK.md').write_text('\n'.join([
            '# RUNBOOK — c2_ft2_b0_routing_v1', '', 'Tại `E:\\Project\\BinSpa_AI` (GPU không có compute process khác):', '', '```powershell',
            '.\\venv\\Scripts\\python.exe -m scripts.c2_ft2_b0_routing_v1.prepare preflight   # C2-00',
            '.\\venv\\Scripts\\python.exe -m scripts.c2_ft2_b0_routing_v1.prepare lock        # C2-01 protocol (before any C2 output)',
            '.\\venv\\Scripts\\python.exe -m scripts.c2_ft2_b0_routing_v1.prepare audit       # C2-02',
            '.\\venv\\Scripts\\python.exe -m scripts.c2_ft2_b0_routing_v1.raw_ft2             # C2-03 (GPU)',
            '.\\venv\\Scripts\\python.exe -m scripts.c2_ft2_b0_routing_v1.combine             # C2-04',
            '.\\venv\\Scripts\\python.exe -m scripts.c2_ft2_b0_routing_v1.online_check        # C2-05 (GPU)',
            '.\\venv\\Scripts\\python.exe -m scripts.c2_ft2_b0_routing_v1.evaluate            # C2-06',
            '.\\venv\\Scripts\\python.exe -m scripts.c2_ft2_b0_routing_v1.analysis            # C2-07',
            '.\\venv\\Scripts\\python.exe -m scripts.c2_ft2_b0_routing_v1.latency             # C2-08 (GPU)',
            '.\\venv\\Scripts\\python.exe -m scripts.c2_ft2_b0_routing_v1.report              # C2-09, C2-10', '```', '',
            'Các bước lock/raw/combine từ chối ghi đè artifact đã có. Ghi chú review panel trong visual_review.json được ghi tay sau khi xem ảnh.', '']), encoding='utf-8')
    task('C2-09', 'DONE', f"FINAL_REPORT.md, NEXT_ACTION.md ({act}), decision.json")
    task('C2-10', 'IN_PROGRESS', 'handoff')
    prot_ok = protected_check()
    user = read_json(RF/'protected_files.json')['user_in_progress_not_asserted']
    sess = read_json(RF/'gpu_sessions.json')+read_json(RF/'cpu_sessions.json')
    running = [s['name'] for s in sess if s.get('status') == 'RUNNING' and s['name'] != 'C2-09_10_report']
    from scripts.skin_multicondition_v1.common import RUNS
    gl = (RUNS/'gpu.lock').exists()
    write_json(RF/'handoff.json', dict(
        at=now(), execution='COMPLETE', legacy_gate=g['status'], failed_conditions=failed, C1_relation=rel['classification'], next_action=act, routing={LABELS[k]: ROUTE2[k] for k in range(8)},
        protected_classes_held={k: v['merged_held40'] for k, v in prot.items()}, latency_p50_ms={k: v['p50_ms'] for k, v in cp.items()},
        serving_unchanged=True, training=False, test_rerun=False, deploy=False,
        hashes=dict(B0=B0_SHA, FT2=FT2_SHA, protocol=sha(CF/'protocol.json'), C2_predictions=sha(C2_REC), FT2_raw={f.name: sha(f) for f in sorted((UF/'raw/FT2').glob('*.npz'))}),
        code=code_hashes(), protected_verified=prot_ok, user_in_progress_files_unchanged={p: sha(p) == h for p, h in user.items()},
        cost=dict(GPU_hours=used('gpu')/3600, CPU_hours=used('cpu')/3600, storage=storage()), remaining_jobs=len(running)+int(gl),
        artifacts=sorted(p.relative_to(ROOT).as_posix() for p in RF.rglob('*') if p.is_file()), runbook='reports/c2_ft2_b0_routing_v1/RUNBOOK.md'))
    ok = not running and not gl
    task('C2-10', 'DONE' if ok else 'BLOCKED', f"handoff.json; protected {prot_ok['hashed']} unchanged; remaining jobs {len(running)+int(gl)}")
    print('REPORT', g['status'], failed, rel['classification'], act, ok, flush=True)


if __name__ == '__main__':
    main()
