"""R-07: decision (A/B/C), FINAL_REPORT.md, NEXT_ACTION.md, RUNBOOK.md, handoff.json (all tables regenerated from artifacts)."""
import csv
from .common import *


def f(x, n=4):
    return f'{float(x):.{n}f}'


def main():
    protected_check()
    with session('cpu', 'R-07_report'):
        prot = protected_check()
        comp = {(r['model'], r['scope']): r for r in csv.DictReader(open(RR/'comparison.csv', encoding='utf8'))}
        pc = {(r['model'], r['scope'], r['label']): r for r in csv.DictReader(open(RR/'per_class.csv', encoding='utf8'))}
        g = read_json(RR/'gates.json')['SYSTEM']
        tr = read_json(RR/'transitions_summary.json')['transitions']
        boot = read_json(RR/'paired_group_bootstrap.json')
        an = read_json(RR/'analysis.json')
        mt = read_json(RR/'merge_trace_summary.json')
        perf = read_json(RR/'performance.json')
        p2 = read_json(RR/'performance_run2_sequential.json')
        p1 = read_json(RR/'performance_contaminated_OBS.json')
        S, B = 'B0+NB1_routed', 'B0'
        hb, hs = comp[(B, 'merged_held40')], comp[(S, 'merged_held40')]
        fb, fs = comp[(B, 'full40_refit')], comp[(S, 'full40_refit')]
        improved = float(hs['recall']) > float(hb['recall']) and float(hs['precision']) > float(hb['precision'])
        if g['passes']:
            concl, action = 'A', 'KEEP_AS_CANDIDATE_PLAN_INDEPENDENT_CONFIRMATION'
        elif improved:
            concl, action = 'B', 'KEEP_B0_IMPROVED_BUT_FAILS_GATE'
        else:
            concl, action = 'C', 'CLOSE_BRANCH_KEEP_B0'
        failed = {k: g[k]['failed'] for k in ['full_vs_deployed', 'full_vs_B0_refit', 'held_vs_deployed', 'held_vs_B0_refit']}
        dec = dict(at=now(), conclusion=concl, next_action=action, gates_pass=g['passes'], gate_failures=failed, unsupported_protected=g['unsupported_protected'],
                   held_vs_deployed_margins=an['held_vs_deployed_margins'], serving_changed=False, B0_kept=True, training=False, test_used=False, extra_variants_tried=False,
                   development_only=True)
        write_json(RR/'decision.json', dec)
        m = an['held_vs_deployed_margins']
        L = ['# B0 + NB1 phân công theo lớp — đánh giá phát triển', '',
             {'A': '**Kết luận A — đạt toàn bộ gate phát triển.**', 'B': '**Kết luận B — có cải thiện nhưng trượt gate. Giữ B0.**', 'C': '**Kết luận C — không cải thiện. Đóng nhánh, giữ B0.**'}[concl], '',
             f"Hệ thống: open_comedo, papule lấy từ NB1-EMA60; closed_comedo, pustule, nodule, melasma, atrophic_scar, hypertrophic_scar lấy từ B0. Merged-held (phân tích chính): recall {f(hb['recall'])}→{f(hs['recall'])}, small {f(hb['small_recall'])}→{f(hs['small_recall'])}, precision {f(hb['precision'])}→{f(hs['precision'])}, FP/ảnh {f(hb['FP_per_image'], 2)}→{f(hs['FP_per_image'], 2)}, AP50–95 {f(hb['AP500'])}→{f(hs['AP500'])}.", '',
             'Gate: full40 so B0 deployed **đạt**, full40 so B0 refit **đạt**, merged-held so B0 refit **đạt**, merged-held so B0 deployed **trượt** ở đúng 3 điều kiện:', '',
             f"- `recall_gain`: cần ≥ {m['recall_gain']['required']:.5f} (B0 deployed 0,39991 + 0,02), đạt {m['recall_gain']['observed']:.5f} — thiếu {m['recall_gain']['required']-m['recall_gain']['observed']:.5f} (≈2 TP trên 4.491 GT).",
             f"- `FP_per_image`: cần ≤ {m['FP_per_image']['required_max']:.2f} (giảm 5% so 63,95), đạt {m['FP_per_image']['observed']:.2f} (giảm {1-m['FP_per_image']['observed']/63.95:.1%}).",
             f"- `recall_nodule`: cần ≥ {m['recall_nodule']['required']:.4f} (18/32 ở ngưỡng deployed), đạt {m['recall_nodule']['observed']:.4f} (17/32). B0 tự chấm merged-held cũng chỉ 17/32; hệ thống không mất nodule nào so với B0 cùng scope, nhưng gate so với deployed không được nới.", '',
             'Gate không được nới, mẫu số không đổi, không thử phân công lớp khác. Phân công hai lớp được chọn **sau khi đã xem validation** nên đây là bằng chứng phát triển, chưa phải kiểm định độc lập, kể cả với chọn ngưỡng theo fold.', '',
             '## Checkpoint và tái lập', '',
             f"- B0 `detector.pt` SHA `{B0_SHA[:12]}…`; NB1 `final_EMA.pt` epoch 60 SHA `{NB1_SHA[:12]}…` (khớp run manifest). Không dùng final_live, checkpoint epoch 20/40 hay last.",
             '- Cache cũ của cả hai model đều đã cắt **top500 trên mọi ảnh** (sau floor 0,001, head cap 2000, NMS 0,70, cap 2000; chưa áp ngưỡng) nên **không dùng được để ghép**: bỏ các lớp của model kia sẽ giải phóng slot mà box điểm thấp hơn của lớp được giữ (không có trong cache) phải lấp vào.',
             '- B0: dùng lại pass raw P0 đã lưu ở vòng post-pilot; merge lại tái lập cache B0 **exact 40/40**. B0 metric tái lập: TP 1.796, AP50–95 0,113795; ngưỡng refit/held B0 là bản đã chứng minh trùng pilot.',
             '- NB1: chạy lại inference P0 ở mức pass (không train); merge lại tái lập cache NB1 **exact 40/40**. Đầu ra trực tuyến của hệ thống khi đo latency trùng khớp prediction offline 40/40.', '',
             '## Pipeline đã khóa (protocol có hash trước khi chấm)', '',
             'Inference P0 từng checkpoint (full + tile1920, 1280 rect, FP16, floor 0,001, head cap 2000, ánh xạ về tọa độ nguồn) → chọn lớp theo checkpoint trên proposal raw (mỗi lớp một nguồn, B0 trước NB1) → NMS 0,70 theo lớp trên tập hợp (lớp không trùng giữa hai nguồn nên không có triệt tiêu chéo model) → cap trung gian 2000 theo score → **top500 cho cả hệ thống** → ngưỡng theo lớp → matching. Không đổi score, NMS, quota theo lớp hay dùng GT.', '',
             f"Ảnh hưởng của cap chung (mức raw top500, trước ngưỡng): trung bình {mt['mean_output_B0']:.0f} box B0 + {mt['mean_output_NB1']:.0f} box NB1 mỗi ảnh; cả 40 ảnh đầy 500. So với B0 đơn lẻ, box lớp-B0 bị đẩy khỏi top500 bởi box NB1: " + ', '.join(f'{k} {v}' for k, v in mt['B0_class_boxes_lost_by_shared_cap'].items()) + '; được thêm nhờ slot open_comedo/papule của B0 bỏ trống: ' + ', '.join(f'{k} {v}' for k, v in mt['B0_class_boxes_gained_from_freed_slots'].items()) + '.', '',
             '## Bảng so sánh (40 ảnh val, cùng fold 8 nhóm, cùng search V3.1/V4)', '', 'AP từ prediction raw top500 (không phụ thuộc ngưỡng). `full40_fixed` = ngưỡng lịch sử B0, chỉ mô tả. Full refit có selection optimism; merged-held là phân tích chính.', '',
             '| Hệ thống | Scope | TP | FP | FN | Recall | Small | Precision | FP/ảnh | Macro acne | Macro-F1 | AP50 | AP50–95 |', '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for k in [B, S]:
            for sc in ['full40_fixed', 'full40_refit', 'merged_held40']:
                r = comp[(k, sc)]
                L.append(f"| {k} | {sc} | {r['TP']} | {r['FP']} | {r['FN']} | {f(r['recall'])} | {f(r['small_recall'])} | {f(r['precision'])} | {f(r['FP_per_image'], 2)} | {f(r['macro_acne_recall'])} | {f(r['macro_F1'])} | {f(r['AP50'])} | {f(r['AP500'])} |")
        L += ['', '### Từng lớp (merged-held)', '', '| Lớp | Nguồn | GT | B0 TP/FP | Hệ thống TP/FP | B0 R | Hệ thống R | B0 P | Hệ thống P | AP50–95 B0→hệ thống | mất / thêm theo ID |', '|---|---|---:|---|---|---:|---:|---:|---:|---|---|']
        for k, lab in enumerate(LABELS):
            b, s = pc[(B, 'merged_held40', lab)], pc[(S, 'merged_held40', lab)]
            t = tr[f'merged_held40|{lab}']
            L.append(f"| {lab} | {ROUTE[k]} | {b['GT']} | {b['TP']}/{b['FP']} | {s['TP']}/{s['FP']} | {f(b['recall'])} | {f(s['recall'])} | {f(b['precision'])} | {f(s['precision'])} | {f(b['AP50_95'], 3)}→{f(s['AP50_95'], 3)} | {t.get('B0_TP_system_lost', 0)} / {t.get('B0_missed_system_gained', 0)} |")
        t = tr['merged_held40|tiny_all']
        L += ['', f"Tiny <8px (định nghĩa hiện hành, full1280), held: B0 đúng nhưng hệ thống mất {t.get('B0_TP_system_lost', 0)}, B0 bỏ sót nhưng hệ thống thêm {t.get('B0_missed_system_gained', 0)}, cả hai đúng {t.get('both', 0)}.",
              'Lớp bảo vệ được kiểm chứng sau toàn bộ pipeline và chọn ngưỡng: nodule 17→17 (0 mất/0 thêm), melasma 379→376 (mất 3), atrophic 464→461 (mất 3), hypertrophic 37→38 (thêm 1). Precision nodule/melasma/hai sẹo trong giới hạn gate so B0 refit. Đã kiểm cả 6/6 ca melasma/atrophic bị mất (`analysis.json` → `protected_loss_mechanism`): hệ thống vẫn giữ đúng box B0 với cùng score và IoU, nhưng ngưỡng held chọn lại của hệ thống cao hơn một chút (melasma 0,2598 so 0,2409; atrophic 0,2012 so 0,1949), không phải do cap hay lấy sai nguồn.',
              'Danh sách theo annotation ID: `GT_transitions.csv` (mọi GT, full và held) và `focus_lost_gained_by_id.csv` (tiny, nodule, melasma, hai sẹo).', '',
              '## Gate chi tiết', '', '| So sánh | Đạt | Điều kiện trượt |', '|---|---|---|']
        for k in ['full_vs_deployed', 'full_vs_B0_refit', 'held_vs_deployed', 'held_vs_B0_refit']:
            L.append(f"| {k} | {g[k]['passes']} | {', '.join(g[k]['failed']) or '—'} |")
        L += ['', f"Unsupported protected calibration class: {g['unsupported_protected'] or 'không'}.", '', '## Theo nhóm và bất định (hệ thống − B0, bootstrap paired 2.000 lần theo 8 inferred group, seed 2026)', '',
              '| Scope | Recall | Small | Precision | FP/ảnh | Nodule R | Atrophic R | Hypertrophic R | Melasma R |', '|---|---|---|---|---|---|---|---|---|']
        for sc, res in boot['results'].items():
            L.append(f"| {sc} | " + ' | '.join(f"[{res[k]['CI95'][0]:+.3f}; {res[k]['CI95'][1]:+.3f}]" for k in ['recall', 'small_recall', 'precision', 'FP_per_image', 'nodule_recall', 'atrophic_scar_recall', 'hypertrophic_scar_recall', 'melasma_recall']) + ' |')
        L += ['', 'Theo từng fold held (ΔTP/ΔFP): ' + '; '.join(f"{x['fold']} {x['dTP']:+d}/{x['dFP']:+d}" for x in boot['per_group']['merged_held40']) + '. Group suy ra, không phải bệnh nhân; CI không thay gate.', '',
              '## Cùng một vùng bị dự đoán nhiều lớp (box trên ngưỡng khác lớp, IoU ≥ 0,5; không dùng GT)', '']
        mc = an['same_region_multiclass']['merged_held40']
        L += [f"Merged-held: B0 {mc['B0']['pairs']} cặp; hệ thống {mc['SYSTEM']['pairs']} cặp, trong đó {mc['SYSTEM'].get('B0|NB1', 0)} cặp giữa box B0 và box NB1, {mc['SYSTEM'].get('NB1|NB1', 0)} cặp open_comedo–papule của NB1. Cặp tăng nhiều nhất: closed_comedo–open_comedo {mc['B0'].get('closed_comedo|open_comedo', 0)}→{mc['SYSTEM'].get('closed_comedo|open_comedo', 0)}, closed_comedo–papule {mc['B0'].get('closed_comedo|papule', 0)}→{mc['SYSTEM'].get('closed_comedo|papule', 0)}, hypertrophic–papule {mc['B0'].get('hypertrophic_scar|papule', 0)}→{mc['SYSTEM'].get('hypertrophic_scar|papule', 0)}. Hai model không triệt tiêu nhau nên các vùng mơ hồ comedo đóng/mở/papule có thể ra hai nhãn.", '',
              '## Latency và chi phí (cùng GPU, 40 ảnh, warmup 5, CUDA sync; decode 1 lần + tiền xử lý + forward + merge)', '',
              '| Lần đo | Điều kiện | B0 p50/p95 ms | Hệ thống p50/p95 ms | Tỉ lệ p50/p95 |', '|---|---|---|---|---|',
              f"| 3 (chính, khai báo trước) | GPU rảnh; xen kẽ B0/hệ thống từng ảnh | {perf['B0_alone']['p50_ms']:.0f}/{perf['B0_alone']['p95_ms']:.0f} | {perf['B0+NB1_routed']['p50_ms']:.0f}/{perf['B0+NB1_routed']['p95_ms']:.0f} | ×{perf['ratio_p50']:.2f}/×{perf['ratio_p95']:.2f} |",
              f"| 2 | GPU rảnh; hai khối tuần tự (đuôi p95 dài) | {p2['B0_alone']['p50_ms']:.0f}/{p2['B0_alone']['p95_ms']:.0f} | {p2['B0+NB1_routed']['p50_ms']:.0f}/{p2['B0+NB1_routed']['p95_ms']:.0f} | ×{p2['ratio_p50']:.2f}/×{p2['ratio_p95']:.2f} |",
              f"| 1 (loại, nhiễu) | OBS Studio đang dùng GPU | {p1['B0_alone']['p50_ms']:.0f}/{p1['B0_alone']['p95_ms']:.0f} | {p1['B0+NB1_routed']['p50_ms']:.0f}/{p1['B0+NB1_routed']['p95_ms']:.0f} | ×{p1['ratio_p50']:.2f}/×{p1['ratio_p95']:.2f} |", '',
              f"Hệ thống chạy 20,75 pass/ảnh (gấp đôi B0), trung vị tỉ lệ thời gian theo từng ảnh ×{perf['per_image_ratio_median']:.2f}; VRAM khi nạp cả hai model {perf['VRAM_after_both_loaded_GiB']:.3f} GiB, đỉnh {perf['B0+NB1_routed']['peak_reserved_GiB']:.3f} GiB (cùng mức B0); CPU process {perf['B0+NB1_routed']['cpu_process_s_40']:.0f} s/40 ảnh so {perf['B0_alone']['cpu_process_s_40']:.0f}. Đây là số đo thật, không cộng p50 cũ. Không đặt SLO.", '',
              '## Panel', '', '`panel/system_vs_B0_changes.jpg`: 24 ca theo rule cố định (mất trước: nodule → melasma → hypertrophic → atrophic → tiny; rồi thêm: nodule → hypertrophic → tiny → open_comedo/papule; sort theo ID; ngưỡng held). Không có ca nodule/hypertrophic bị mất. Xanh lá GT, đỏ box B0 cùng lớp, magenta box NB1 cùng lớp, cam lớp khác. Nhận xét kỹ thuật trong `visual_review.json`; không xác nhận chẩn đoán, không relabel.', '',
              '## Giới hạn', '', '- Phân công lớp hình thành sau khi xem validation; 40 ảnh đã dùng nhiều vòng; 8 inferred group không phải bệnh nhân; 32 nodule; NB1 một seed.',
              '- Score của hai model không được hiệu chỉnh chung; cap 500 cạnh tranh theo score thô (đã khóa, không chỉnh để vượt gate).',
              '- Annotation trust là source-provided; không dùng test, không bảo đảm selfie ngoài miền.', '',
              '## Ngoài phạm vi đã giữ', '', 'Không train/fine-tune, không classifier/kiến trúc khác, không tải dữ liệu hay sửa nhãn, không dùng test, không xóa artifact cũ, không deploy/thay serving, không commit/push. Bảng cộng TP/FP từ báo cáo NB1 chỉ là tham khảo, không dùng làm kết quả.', '',
              f"Chi phí: GPU {used('gpu')/3600:.3f}/1 giờ, CPU {used('cpu')/3600:.3f}/2 giờ, artifact {storage()['new_GiB']:.3f}/3 GiB. File bảo vệ kiểm lại: {prot['hashed']} hash + {prot['size_mtime']} size/mtime, không đổi."]
        (RR/'FINAL_REPORT.md').write_text('\n'.join(L)+'\n', encoding='utf-8')
        nxt = {'A': 'Giữ hệ thống làm ứng viên; lập bước xác nhận độc lập (dữ liệu chưa dùng để chọn phân công lớp). Chưa thay serving.',
               'B': f"Giữ B0. Hệ thống tăng recall/small/precision, giảm FP và tăng AP so với B0, đạt gate ở full40 (deployed và refit) và merged-held so B0 refit, nhưng **trượt merged-held so B0 deployed** ở recall_gain (thiếu {m['recall_gain']['required']-m['recall_gain']['observed']:.5f}), FP_per_image ({m['FP_per_image']['observed']:.2f} > {m['FP_per_image']['required_max']:.2f}) và recall_nodule (17/32 < 18/32). Dừng thử nghiệm; không mở biến thể phân công/ngưỡng/cap khác để cứu kết quả.",
               'C': 'Đóng nhánh, giữ B0.'}[concl]
        (RR/'NEXT_ACTION.md').write_text(f"# Kết luận và bước tiếp\n\n**{concl} — {action}**\n\n{nxt}\n", encoding='utf-8')
        rb = ['# RUNBOOK — b0_nb1_class_routing_v1', '', 'Tại `E:\\Project\\BinSpa_AI` (mỗi lệnh GPU là một tiến trình riêng):', '', '```powershell']
        rb += [f'.\\venv\\Scripts\\python.exe -m scripts.b0_nb1_class_routing_v1.prepare {s}' for s in ['preflight', 'lock', 'audit']]
        rb += [f'.\\venv\\Scripts\\python.exe -m scripts.b0_nb1_class_routing_v1.{m}' for m in ['raw_nb1', 'combine', 'evaluate', 'analysis', 'latency', 'report']] + ['```', '',
               'GPU lock: cùng file khóa dùng chung, nhưng chấp nhận ứng dụng hiển thị/quay màn hình của người dùng (OBS, dwm); mọi tiến trình compute khác vẫn chặn. Không train trong vòng này.']
        (RR/'RUNBOOK.md').write_text('\n'.join(rb)+'\n', encoding='utf-8')
        write_json(RR/'handoff.json', dict(at=now(), execution='COMPLETE', conclusion=concl, next_action=action, gate_failures=failed,
                                           hashes=dict(B0=B0_SHA, NB1_EMA60=NB1_SHA, protocol=sha(CR/'protocol.json'), system_predictions=sha(RR/'predictions/predictions.jsonl')),
                                           cost=dict(GPU_hours=used('gpu')/3600, CPU_hours=used('cpu')/3600, artifact_GiB=storage()['new_GiB']), serving_unchanged=True, B0_kept=True,
                                           committed=False, protected_verified=prot, code=code_hashes()))
    task('R-07', 'DONE', f'conclusion {concl}: {action}')
    print(concl, action, flush=True)


if __name__ == '__main__':
    main()
