"""C1-10 conclusion (FINAL_REPORT.md, NEXT_ACTION.md, NEXT_TRAIN_DESIGN.md, RUNBOOK.md) and C1-11 handoff (protected check, jobs, hashes)."""
import csv
from collections import defaultdict
from .common import *

F = lambda x, n=4: '—' if x is None else f'{x:.{n}f}'


def tiny_by_class():
    rows = [r for r in csv.DictReader(open(RR/'GT_transitions.csv', encoding='utf8')) if r['size'] == 'lt8px']
    out = defaultdict(lambda: dict(GT=0, B0_deployed=0, B0_valfit=0, C1_valfit=0))
    for r in rows:
        d = out[r['label']]
        if r['comparison'] == 'C1_vs_B0_deployed':
            d['GT'] += 1
            d['B0_deployed'] += r['B0_TP'] == 'True'
            d['C1_valfit'] += r['C1_TP'] == 'True'
        else:
            d['B0_valfit'] += r['B0_TP'] == 'True'
    return out


def main():
    protected_check()
    task('C1-10', 'IN_PROGRESS', 'report')
    with session('cpu', 'C1-10_11_report'):
        th = read_json(RR/'threshold_lock.json')['policies']
        cand = read_json(RR/'candidate_lock.json')
        coh = read_json(RR/'cohort_lock.json')
        dec = read_json(RR/'branch_decision.json')
        ov = read_json(RR/'overlap_audit.json')
        rep = read_json(RR/'reproduction.json')
        met = read_json(RR/'metrics.json')['policies']
        g = read_json(RR/'gates.json')
        an = read_json(RR/'analysis.json')
        bs = read_json(RR/'paired_bootstrap.json')['results']
        rc = read_json(RR/'runtime_check.json')
        ms = read_json(RR/'merge_trace_summary.json')
        pg = list(csv.DictReader(open(RR/'per_group.csv', encoding='utf8')))
        v1 = read_json(ROOT/'reports/skin_multicondition_v1/final_evaluation/test_metrics.json')['deploy']
        tiny = tiny_by_class()
        dep, fit = g['C1_vs_B0_deployed'], g['C1_vs_B0_valfit']
        P = POLICIES
        L = ['# C1 (B0 + NB1 phân công theo lớp) — đối chiếu hồi cứu trên test lịch sử', '',
             f"Ngày {now()[:10]}. Kế hoạch: `docs/AGENT_EXECUTION_PLAN_C1_VERIFICATION.md` (sha `{sha(PLAN)[:12]}…`). Protocol khóa trước inference: `configs/c1_verification_v1/protocol.json` (sha `{sha(CR/'protocol.json')[:12]}…`).", '',
             '## Kết luận', '',
             f"- **evidence_type: B — đối chiếu hồi cứu trên 45 ảnh test lịch sử, không phải xác nhận độc lập mới.** Test này đã được xem từ phase2/phase3, selfie_v1 (T1) và V1 P20 (chính B0).",
             f"- **quality_gate: {g['aggregate']}.** C1 so B0_deployed: **{dep['status']}** (trượt {', '.join(dep['failed']) or '—'}); C1 so B0_valfit: **{fit['status']}**.",
             f"- **uncertainty:** bootstrap ghép cặp theo 8 inferred group: Δrecall {F(bs['C1_vs_B0_deployed']['recall']['point'])} CI95 [{F(bs['C1_vs_B0_deployed']['recall']['CI95'][0])}; {F(bs['C1_vs_B0_deployed']['recall']['CI95'][1])}], Δtiny {F(bs['C1_vs_B0_deployed']['small_recall']['point'])} CI95 [{F(bs['C1_vs_B0_deployed']['small_recall']['CI95'][0])}; {F(bs['C1_vs_B0_deployed']['small_recall']['CI95'][1])}] (bao trùm 0).",
             '- Theo ma trận mục 9 (B, trượt gate): **giữ B0**, đóng vòng; không cứu C1 bằng tuning trên test. B0 và serving không thay đổi; không train, không commit.', '',
             'Hướng của thay đổi giống val (recall, precision, FP/ảnh đều tốt hơn B0), nhưng mức tăng recall và tiny recall trên test chỉ khoảng một nửa ngưỡng +0,02 so với B0_deployed.', '',
             '## 1. Nhánh và lịch sử test', '',
             '- Nhánh A: không có. Tập box 8 lớp duy nhất ngoài train/val là test lịch sử (đã xem). Các nguồn khác (DetectDataSkin-2/T2, kbm0q, xnbio, ACNE04, MEMI, Kaggle, SCIN, test_img) thiếu ontology box 8 lớp (không có melasma/sẹo theo subtype), nhãn chưa xác minh/completeness không rõ, hoặc đã từng được chấm; ảnh 40 có group chưa giải quyết (nằm giữa các ảnh train cùng group). Bảng đầy đủ: `cohort_inventory.csv`.',
             f"- Nhánh B: toàn bộ 45 ảnh `datasets/skin_multicondition_v1/coco/test.json` (sha `{coh['annotation_file']['sha256'][:12]}…`, trùng hash test trong bundle B0), {coh['counts']['GT']} GT, {coh['groups']['n']} inferred group, không lọc ảnh.",
             f"- Overlap: SHA256 trùng train/val {len(ov['exact_image_sha256_overlap_with_train_val_excluded'])}; pHash nhỏ nhất {ov['phash']['min_distance_to_dev']} (không cặp ≤4); inferred group trùng {len(ov['inferred_groups']['overlap_with_dev_groups'])}; lineage selfie_v1 của ảnh test chỉ thuộc vai trò T1; tile/crop/pool của B0 và NB1 chỉ từ 190 ảnh train.",
             '- Weights B0/NB1 chưa từng học ảnh test (B0: COCO → train190 → recovery fine-tune train190; NB1: COCO → pool parent train190). Kết quả test đã được xem trước đây; ảnh hưởng gián tiếp của số test V1 lên các quyết định sau V1: UNKNOWN.',
             '- Nhánh được chọn và cohort được khóa trước khi chạy inference hay xem metric C1 trên test (`branch_decision.json`, `cohort_lock.json`). Chi tiết: `data_history_audit.md`.', '',
             '## 2. Ứng viên và ba chính sách ngưỡng', '',
             f"- B0 `{cand['checkpoints']['B0']['path']}` SHA `{B0_SHA}`; NB1 `{cand['checkpoints']['NB1']['path']}` (EMA epoch 60) SHA `{NB1_SHA}`. C1 = hai checkpoint cùng routing, không có weights mới.",
             '- Routing cố định: NB1 → open_comedo, papule; B0 → closed_comedo, pustule, nodule, melasma, atrophic_scar, hypertrophic_scar.',
             '- Pipeline P0 (full + tile1920, 1280 rect, FP16, floor 0,001, head cap 2000) → chọn lớp trên raw → NMS 0,70 theo lớp → cap 2000 → top500 chung trước ngưỡng → ngưỡng theo lớp → matching IoU 0,5. Gate `skin_multicondition_v4/gates.py` sha `ded5c464…` (không đổi).', '',
             '| Chính sách | closed | open | papule | pustule | nodule | melasma | atrophic | hypertrophic | Nguồn |', '|---|---|---|---|---|---|---|---|---|---|']
        for p in P:
            L.append(f"| {p} | " + ' | '.join(f'{x:.6g}' for x in th[p]['vector']) + f" | `{Path(th[p]['primary_source']).relative_to(ROOT).as_posix()}` |")
        L += ['', 'Không chạy threshold search; không refit trên test; B0_deployed và B0_valfit chỉ khác ngưỡng hypertrophic.', '',
              '## 3. QA trước khi chấm', '',
              f"- Tái tính từ cache val: B0_deployed TP/FP {rep['metrics']['B0_deployed']['TP']}/{rep['metrics']['B0_deployed']['FP']}, B0_valfit {rep['metrics']['B0_valfit']['TP']}/{rep['metrics']['B0_valfit']['FP']}, C1_valfit {rep['metrics']['C1_valfit']['TP']}/{rep['metrics']['C1_valfit']['FP']}; AP khớp nguồn.",
              f"- Entry point mới ghép lại raw val cũ: C1 {rep['reroute_old_raw']['C1_exact']}/40, B0 {rep['reroute_old_raw']['B0_alone_exact']}/40 khớp exact. Online trên val 6, 7, 8: raw và record B0/NB1/C1 khớp exact.",
              f"- Cohort: đủ 45 ID một lần, không record rỗng, không trường nhãn trong prediction, mỗi lớp đúng một nguồn, cap 500; ghép lại từ raw đã lưu khớp {rc['cache_vs_remerge']['C1_exact']}/45 (C1) và {rc['cache_vs_remerge']['B0_exact']}/45 (B0).",
              f"- Nhất quán với lịch sử: B0_deployed trên test cho AP50–95 {F(met['B0_deployed']['AP50_95_500'], 5)}, FP/ảnh {F(met['B0_deployed']['FP_per_image'], 2)}, macro-F1 {F(met['B0_deployed']['macro_F1'], 5)}, trùng số V1 P20 ({F(v1['AP_primary'], 5)}, {F(v1['FP_per_image'], 2)}, {F(v1['macro_F1'], 5)}).", '',
              '## 4. Kết quả trên cohort (45 ảnh, 4.319 GT, 8 group)', '',
              'AP từ raw top500 floor 0,001 (hai hàng B0 dùng chung AP). Tiny = <8px theo ảnh full 1280.', '',
              '| Chính sách | TP | FP | FN | Recall | Tiny | Precision | FP/ảnh | Macro acne | Macro-F1 | AP50 | AP50–95 |', '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for p in P:
            m = met[p]
            L.append(f"| {p} | {m['TP']} | {m['FP']} | {m['FN']} | {F(m['recall'])} | {F(m['small_recall'])} | {F(m['precision'])} | {F(m['FP_per_image'], 2)} | {F(m['macro_acne_recall'])} | {F(m['macro_F1'])} | {F(m['AP50'])} | {F(m['AP50_95_500'])} |")
        L += ['', '### Từng lớp', '', '| Lớp | Nguồn C1 | GT (ảnh/group) | B0_dep TP/FP | B0_valfit TP/FP | C1 TP/FP | R B0→C1 | P B0_dep→C1 | Tiny GT: B0_dep/B0_valfit/C1 TP | AP50–95 B0→C1 |', '|---|---|---|---|---|---|---|---|---|---|']
        for k, lab in enumerate(LABELS):
            a, b, c = met['B0_deployed']['per_class'][k], met['B0_valfit']['per_class'][k], met['C1_valfit']['per_class'][k]
            t = tiny[lab]
            L.append(f"| {lab} | {ROUTE[k]} | {a['GT']} ({coh['counts']['images_per_class'][lab]}/{coh['counts']['groups_per_class'][lab]}) | {a['TP']}/{a['FP']} | {b['TP']}/{b['FP']} | {c['TP']}/{c['FP']} | {F(a['recall'])}→{F(c['recall'])} | {F(a['precision'])}→{F(c['precision'])} | {t['GT']}: {t['B0_deployed']}/{t['B0_valfit']}/{t['C1_valfit']} | {F(met['B0_deployed']['AP_per_class'][lab]['AP50_95'])}→{F(met['C1_valfit']['AP_per_class'][lab]['AP50_95'])} |")
        L += ['', f"Theo kích thước: chi tiết `per_size.csv`. Nodule chỉ có 34 GT (15 ảnh, 7 group); hypertrophic 115 GT.", '',
              '## 5. Gate (hàm gốc, mốc là B0 trên cùng cohort)', '',
              '| Điều kiện | C1 so B0_deployed: cần / đạt | Kết quả | C1 so B0_valfit: cần / đạt | Kết quả |', '|---|---|---|---|---|']
        for k, v in dep['targets'].items():
            req = v.get('required', v.get('required_max'))
            f2 = fit['targets'].get(k)
            r2 = f"{('≤' if 'required_max' in f2 else '≥')}{F(f2.get('required', f2.get('required_max')))} / {F(f2['observed'])}" if f2 else '— (không áp)'
            L.append(f"| {k} | {('≤' if 'required_max' in v else '≥')}{F(req)} / {F(v['observed'])} | {dep['checks'][k]} | {r2} | {fit['checks'].get(k, '—')} |")
        L += ['', f"Tổng hợp **{g['aggregate']}** (cần cả hai PASS). Không có điều kiện NOT_ESTIMABLE. FP/ảnh giảm 5% so B0_deployed: đạt ({F(met['C1_valfit']['FP_per_image'], 2)} ≤ {F(met['B0_deployed']['FP_per_image']*.95, 2)}).", '',
              '## 6. Bất định (bootstrap ghép cặp 2.000 lần, seed 2026, 8 inferred group)', '',
              '| Chỉ số (C1 − B0) | so B0_deployed: điểm [CI95] | so B0_valfit: điểm [CI95] |', '|---|---|---|']
        for lab in ['recall', 'small_recall', 'precision', 'FP_per_image', 'macro_acne_recall', 'macro_F1', 'recall_closed_comedo', 'recall_open_comedo', 'recall_papule', 'recall_pustule',
                    'recall_nodule', 'recall_melasma', 'recall_atrophic_scar', 'recall_hypertrophic_scar', 'precision_hypertrophic_scar']:
            a, b = bs['C1_vs_B0_deployed'][lab], bs['C1_vs_B0_valfit'][lab]
            fmt = lambda v: f"{F(v['point'])} [{F(v['CI95'][0])}; {F(v['CI95'][1])}]"
            L.append(f'| {lab} | {fmt(a)} | {fmt(b)} |')
        L += ['', 'Recall, precision, FP/ảnh, macro: CI không bao 0 (lợi ích theo hướng nhất quán) nhưng biên trên Δrecall (≈0,020) chỉ chạm mốc gate +0,02; Δtiny bao trùm 0. Closed_comedo và atrophic giảm nhỏ nhưng nhất quán (do ngưỡng C1 cao hơn). 8 group không phải bệnh nhân; CI thô và không thay gate.', '',
              'Theo group (ΔTP/ΔFP so B0_deployed): ' + '; '.join(f"{r['group_id'].replace('acnedet_inferred_', 'g')} ({r['images']} ảnh) {int(r['C1_vs_B0_deployed_dTP']):+d}/{int(r['C1_vs_B0_deployed_dFP']):+d}" for r in pg) + '.', '',
              '## 7. Cơ chế mất/thêm (theo annotation ID, `GT_transitions.csv`)', '']
        t = an['transitions']['C1_vs_B0_deployed']
        L += [f"- Tổng (so B0_deployed): cả hai đúng {t['overall'].get('both', 0)}, B0 đúng C1 mất {t['overall'].get('B0_TP_C1_lost', 0)}, B0 sót C1 thêm {t['overall'].get('B0_missed_C1_gained', 0)}. Lớp NB1: mất {t['by_source']['NB1'].get('B0_TP_C1_lost', 0)} / thêm {t['by_source']['NB1'].get('B0_missed_C1_gained', 0)}; lớp B0: mất {t['by_source']['B0'].get('B0_TP_C1_lost', 0)} / thêm {t['by_source']['B0'].get('B0_missed_C1_gained', 0)}. So B0_valfit giống hệt (hai vector B0 chỉ khác hypertrophic, không đổi TP).",
              f"- Tiny: mất {t['by_size']['lt8px'].get('B0_TP_C1_lost', 0)}, thêm {t['by_size']['lt8px'].get('B0_missed_C1_gained', 0)}, cả hai {t['by_size']['lt8px'].get('both', 0)}.",
              f"- Lớp lấy từ B0 bị mất: {t['loss_mechanism_B0_routed']} — box B0 vẫn còn trong top500 của C1 với cùng score/tọa độ, nhưng nằm dưới ngưỡng C1 (closed_comedo 0,1394 so 0,1343; atrophic 0,1974 so 0,1949). Không ca nào do cap chung đẩy box ra hay do lấy sai nguồn. Thêm ở lớp B0: {t['gain_mechanism_B0_routed']} (pustule, ngưỡng C1 thấp hơn).",
              f"- Lớp bảo vệ: nodule 14→14, melasma 171→171, hypertrophic 46→46, atrophic 458→454 (4 mất: {', '.join(str(x['annotation_id']) for x in t['protected_losses'])}; đều do ngưỡng).",
              f"- Cap chung (mức raw top500, trước ngưỡng): trung bình {ms['mean_output_B0']:.0f} box B0 + {ms['mean_output_NB1']:.0f} box NB1/ảnh; box lớp-B0 bị đẩy khỏi top500 {ms['B0_class_boxes_pushed_out_by_shared_cap']}; được thêm nhờ slot trống {ms['B0_class_boxes_gained_from_freed_slots']}.",
              f"- Cùng vùng nhiều lớp (box trên ngưỡng khác lớp, IoU≥0,5): B0_deployed {an['cross_class_pairs_above_threshold_iou50']['B0_deployed'].get('pairs', 0)} cặp, C1 {an['cross_class_pairs_above_threshold_iou50']['C1_valfit'].get('pairs', 0)} cặp (B0–NB1 {an['cross_class_pairs_above_threshold_iou50']['C1_valfit'].get('src:B0|NB1', 0)}). Không thêm NMS khác lớp.",
              '- Panel `panel/C1_vs_B0_deployed_changes.jpg` (24 ca theo quy tắc cố định; không có ca nodule/melasma/hypertrophic bị mất nên phần còn lại chuyển sang tiny). Đã xem trực tiếp: ca atrophic mất là box B0 đúng vị trí bị cắt bởi ngưỡng C1; ca tiny open_comedo mất phần lớn do NB1 không có box trên ngưỡng 0,368, một số do box NB1 lệch/lớn hơn GT tiny (IoU<0,5); ca thêm là box NB1 trùng GT mà B0 bỏ sót. Ghi nhận kỹ thuật, không xác nhận chẩn đoán (`visual_review.json`).', '',
              '## 8. Latency và chi phí', '',
              f"- Không đo lại. Dùng số đo hợp lệ của vòng routing (run 3, GPU rảnh, xen kẽ, warmup 5, CUDA sync, 40 ảnh val): B0 p50/p95 {rc['latency_reference']['B0']['p50_ms']:.0f}/{rc['latency_reference']['B0']['p95_ms']:.0f} ms; C1 {rc['latency_reference']['C1']['p50_ms']:.0f}/{rc['latency_reference']['C1']['p95_ms']:.0f} ms (×{rc['latency_reference']['ratio_p50']:.2f}/×{rc['latency_reference']['ratio_p95']:.2f}); 20,75 pass/ảnh so 10,4; VRAM nạp cả hai model {rc['latency_reference']['VRAM_after_both_loaded_GiB']:.3f} GiB.",
              f"- Thời gian predict trong vòng inference cohort (mô tả, không phải latency): B0 {rc['cohort_inference_timing_not_latency']['B0_seconds_mean']:.2f} s/ảnh, NB1 {rc['cohort_inference_timing_not_latency']['NB1_seconds_mean']:.2f} s/ảnh.",
              f"- Chi phí vòng này: GPU {rc['cost']['GPU_hours']:.3f}/1 giờ, CPU {rc['cost']['CPU_hours']:.3f}/2 giờ (trước bước báo cáo), artifact {rc['cost']['storage']['new_GiB']:.3f}/3 GiB, ổ còn {rc['cost']['storage']['free_GiB']:.0f} GiB.", '',
              '## 9. Đối chiếu với kết luận vòng routing (val)', '',
              '- Vòng routing giữ nguyên: 3/4 phép so sánh đạt, tổng hợp NOT_QUALIFIED, giữ B0 (`reports/b0_nb1_class_routing_v1/`, không sửa).',
              '- Val merged-held: recall +0,023 (0,3963→0,4195), precision +0,026, FP/ảnh −3,2. Test lịch sử với ngưỡng full40: recall +0,011, tiny +0,012, precision +0,028, FP/ảnh −5,4. Precision/FP lặp lại tốt hơn val; recall và tiny chỉ còn khoảng nửa.',
              '- Điều kiện nodule trượt ở val (18/32 so 17/32) không lặp lại trên test (14/34 cả hai); trên test điều kiện trượt là recall tổng và tiny so B0_deployed. Không coi đây là "sửa" kết quả val: hai mẫu số khác nhau và được báo riêng.', '',
              '## 10. Giới hạn', '']
        L += [f'- {x}.' for x in coh['limitations']]
        L += ['- C1 routing được chọn sau khi xem val; NB1 một seed; ngưỡng C1 fit trên 40 ảnh val.', '- Score hai model không được hiệu chỉnh chung; cap 500 cạnh tranh theo score thô (đã khóa).', '',
              '## 11. Phạm vi đã giữ', '',
              'Không train/fine-tune, không thêm model/routing/ngưỡng, không threshold search, không lọc ảnh, không sửa nhãn hay báo cáo cũ, không deploy/thay serving, không commit/push, không tải dữ liệu. File người dùng đang sửa không bị ghi. B0 (`models/candidates/skin_multicondition_v1_rr1`) và API giữ nguyên (đã kiểm hash).', '',
              '## Artifact', '',
              'Báo cáo `reports/c1_verification_v1/`: `task_board.csv`, `preflight.json`, `protected_files.json`, `candidate_lock.json`, `threshold_lock.json`, `data_history_audit.md`, `cohort_inventory.csv`, `overlap_audit.json`, `cohort_lock.json`, `branch_decision.json`, `reproduction.json`, `technical_checks.json`, `protocol_lock.json`, `execution_manifest.json`, `predictions/`, `inference_ledger.json`, `merge_trace_summary.json`, `comparison.csv`, `per_class.csv`, `per_size.csv`, `gates.json`, `metrics.json`, `GT_transitions.csv`, `per_group.csv`, `paired_bootstrap.json`, `analysis.json`, `panel/`, `visual_review.json`, `runtime_check.json`, `candidate_manifest.json`, `NEXT_ACTION.md`, `NEXT_TRAIN_DESIGN.md`, `RUNBOOK.md`, `handoff.json`. Raw pass-level: `runs/c1_verification_v1/raw/`.', '']
        (RR/'FINAL_REPORT.md').write_text('\n'.join(L), encoding='utf-8')
        (RR/'NEXT_ACTION.md').write_text('\n'.join([
            '# Bước tiếp theo', '', '**KEEP_B0 — đóng vòng C1.** Nhánh B (test lịch sử), gate tổng hợp FAIL (so B0_deployed trượt recall_gain và small_recall; so B0_valfit đạt).', '',
            'Một bước đề xuất: nếu vẫn muốn theo hướng C1 hoặc model mới, việc cần trước tiên là **có một cohort đánh giá độc lập thật** (ảnh/nguồn chưa dùng, nhãn box 8 lớp có kiểm soát completeness, group có xác minh) và khóa nó trước khi phát triển tiếp. Test lịch sử 45 ảnh nay đã thêm một lần sử dụng; không dùng nó để chọn hay chỉnh C1.', '',
            'Không làm: tuning ngưỡng/routing trên test, promote C1, thay serving, tự mở training. Hướng train kế tiếp ở mức tài liệu: `NEXT_TRAIN_DESIGN.md`.', '']), encoding='utf-8')
        (RR/'NEXT_TRAIN_DESIGN.md').write_text('\n'.join([
            '# Thiết kế hướng train kế tiếp (chỉ tài liệu, chưa chạy)', '',
            '## Bằng chứng đầu vào', '',
            '- C1 cải thiện open_comedo/papule nhờ NB1 (test: open recall 0,304→0,332, papule 0,385→0,437, open precision 0,22→0,41) nhưng lợi ích tổng chỉ +0,011 recall trên test; tiny +0,012 với CI bao 0.',
            '- Lớp B0 không bị cap chung làm mất ở mức ngưỡng; các mất nhỏ ở closed_comedo/atrophic đến từ ngưỡng C1 fit trên 40 val. Chi phí C1: ×1,42 p50, gấp đôi số pass.',
            '- Ca tiny open_comedo bị mất cho thấy NB1 thiếu box trên ngưỡng hoặc box lệch khỏi GT tiny — giả thuyết về coverage/định vị nốt nhỏ, chưa phải kết luận.', '',
            '## Nếu tiếp tục một detector (ưu tiên cân nhắc)', '',
            '- **B0 fine-tuning** để đưa phần lợi của NB1 vào một model, giữ kiến thức lớp bảo vệ (nodule, atrophic, hypertrophic, melasma) và cải thiện context coverage. Không hứa tăng recall.',
            '- NB1-COCO khác B0 đồng thời nhiều yếu tố (khởi tạo COCO, recipe, manifest parent/context, số update, EMA). Muốn tách tác dụng khởi tạo: một nhánh B0-init với recipe/manifest NB1 giữ nguyên. Muốn kiểm tra coverage: tách riêng thay đổi manifest. Không chạy hai nhánh này trong vòng C1.', '',
            '## Điều kiện trước lần train mới', '',
            '- Audit train-only: số GT unique của lớp bảo vệ thực sự xuất hiện trong context/tile, nhãn bị cắt ở biên tile, số lần lặp mỗi GT, mức tập trung theo parent; không suy coverage tốt từ tổng số crop.',
            '- Khóa cohort đánh giá độc lập trước khi phát triển (xem `NEXT_ACTION.md`). Không dùng ca lỗi test cụ thể làm danh sách mining hay chỉnh recipe; nếu dùng thông tin test để thiết kế thì ghi test đã thành dữ liệu phát triển và cần xác nhận khác.',
            '- Gate và mẫu số khai báo trước; giữ evaluator/cap/pipeline P0.', '',
            '## Nếu giữ hướng C1 hai model', '',
            '- Lợi ích đo được: precision +0,028, FP/ảnh −5,4, recall +0,011 trên test lịch sử; chi phí ×1,4 latency. Thiếu: cohort độc lập, hiệu chỉnh score chung. Không tự thêm classifier/distillation hay routing mới.', '']), encoding='utf-8')
        (RR/'RUNBOOK.md').write_text('\n'.join([
            '# RUNBOOK — c1_verification_v1', '', 'Tại `E:\\Project\\BinSpa_AI`, mỗi lệnh một tiến trình (GPU: C1-04 online, C1-06):', '', '```powershell',
            '.\\venv\\Scripts\\python.exe -m scripts.c1_verification_v1.preflight        # C1-00',
            '.\\venv\\Scripts\\python.exe -m scripts.c1_verification_v1.lock             # C1-01',
            '.\\venv\\Scripts\\python.exe -m scripts.c1_verification_v1.audit            # C1-02, C1-03',
            '.\\venv\\Scripts\\python.exe -m scripts.c1_verification_v1.reproduce offline  # C1-04',
            '.\\venv\\Scripts\\python.exe -m scripts.c1_verification_v1.reproduce online   # C1-04 (GPU)',
            '.\\venv\\Scripts\\python.exe -m scripts.c1_verification_v1.protocol         # C1-05',
            '.\\venv\\Scripts\\python.exe -m scripts.c1_verification_v1.infer            # C1-06 (GPU, một lần)',
            '.\\venv\\Scripts\\python.exe -m scripts.c1_verification_v1.evaluate         # C1-07',
            '.\\venv\\Scripts\\python.exe -m scripts.c1_verification_v1.analysis         # C1-08',
            '.\\venv\\Scripts\\python.exe -m scripts.c1_verification_v1.package          # C1-09',
            '.\\venv\\Scripts\\python.exe -m scripts.c1_verification_v1.report           # C1-10, C1-11', '```', '',
            'Các script có guard một-lần (preflight/lock/protocol/infer từ chối chạy lại khi artifact đã tồn tại). Tái lập metric từ prediction đã lưu: chạy lại `evaluate`, `analysis` (CPU, không cần GPU).',
            'Tái lập toàn bộ từ đầu: chuyển thư mục `reports|configs|runs/c1_verification_v1` sang chỗ khác rồi chạy lại theo thứ tự. Kiểm tra hash: `protocol_lock.json`, `execution_manifest.json`, `inference_ledger.json`.', '']), encoding='utf-8')
    task('C1-10', 'DONE', 'FINAL_REPORT.md, NEXT_ACTION.md, NEXT_TRAIN_DESIGN.md, RUNBOOK.md')
    # ---- C1-11 handoff
    task('C1-11', 'IN_PROGRESS', 'handoff')
    prot = protected_check()
    user = read_json(RR/'protected_files.json')['user_in_progress_not_asserted']
    user_now = {p: (sha(p) == h) for p, h in user.items()}
    q = command(['nvidia-smi', '--query-compute-apps=pid,process_name', '--format=csv,noheader'])
    sess = read_json(RR/'gpu_sessions.json')+read_json(RR/'cpu_sessions.json')
    running = [s['name'] for s in sess if s['status'] == 'RUNNING' and s['name'] != 'C1-10_11_report']
    gl = (ROOT/'runs/skin_multicondition_v1/gpu.lock').exists()
    g = read_json(RR/'gates.json')
    rc = read_json(RR/'runtime_check.json')
    arts = sorted(p.relative_to(ROOT).as_posix() for p in RR.rglob('*') if p.is_file() and p.suffix != '.tmp')
    write_json(RR/'handoff.json', dict(
        at=now(), execution='COMPLETE', evidence_type='B_retrospective_historical_test', quality_status=g['aggregate'],
        gates={k: dict(status=g[k]['status'], failed=g[k]['failed']) for k in ['C1_vs_B0_deployed', 'C1_vs_B0_valfit']},
        conclusion='B, gate FAIL: keep B0; C1 stays a research candidate; not independent confirmation', next_action='KEEP_B0_CLOSE_C1_ROUND',
        serving_unchanged=True, B0_kept=True, training=False, committed=False,
        test_exposure_this_round='historical test 45 images used once more for a locked retrospective comparison (inference once, three fixed policies); no tuning/selection on it',
        hashes=dict(B0=B0_SHA, NB1=NB1_SHA, protocol=sha(CR/'protocol.json'), cohort=read_json(RR/'cohort_lock.json')['cohort_sha256'], gates_code=sha(GATES),
                    B0_predictions=sha(RR/'predictions/B0_predictions.jsonl'), C1_predictions=sha(RR/'predictions/C1_predictions.jsonl'), final_report=sha(RR/'FINAL_REPORT.md')),
        code=code_hashes(), protected_verified=prot, user_in_progress_files_unchanged=user_now,
        cost=dict(GPU_hours=sum(s.get('seconds', 0) for s in read_json(RR/'gpu_sessions.json'))/3600, CPU_hours_before_report=rc['cost']['CPU_hours'], storage=storage()),
        jobs_running=len(running)+(1 if gl else 0), gpu_compute_apps=q['stdout'].strip(), shared_gpu_lock_left=gl,
        artifacts=arts, reproduce='see RUNBOOK.md'))
    ok = not running and not gl
    task('C1-11', 'DONE' if ok else 'BLOCKED', f"handoff.json; protected {prot['hashed']} hashes unchanged; jobs running {len(running)}; serving unchanged")
    print('HANDOFF', ok, prot, user_now, flush=True)


if __name__ == '__main__':
    main()
