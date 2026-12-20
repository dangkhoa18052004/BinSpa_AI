"""NB1-11: preservation check, FINAL_REPORT.md, RUNBOOK.md, handoff.json (all tables regenerated from artifacts)."""
import csv
from collections import Counter
import numpy as np
from .common import *


def f(x, n=4):
    return f'{float(x):.{n}f}'


def main():
    task('NB1-11', 'IN_PROGRESS', 'report')
    with session('cpu', 'NB1-11_report'):
        prot = protected_check()
        st = storage()
        gpu, cpu = used('gpu'), used('cpu')
        dec = read_json(RN/'decision.json')
        man = read_json(UN/'train/run_manifest.json')
        init = read_json(UN/'train/init_report.json')
        cov = read_json(RN/'coverage.json')
        samp = read_json(RN/'sampling_summary.json')
        geo = read_json(RN/'geometry_checks.json')
        tc = read_json(RN/'training_checks.json')
        ep = read_jsonl(UN/'train/epochs.jsonl')
        trace = read_jsonl(UN/'train/trace.jsonl')
        comp = list(csv.DictReader(open(RN/'comparison.csv', encoding='utf8')))
        pc = list(csv.DictReader(open(RN/'per_class.csv', encoding='utf8')))
        g = read_json(RN/'gates.json')['NB1']
        trans = read_json(RN/'transitions_summary.json')['transitions']
        boot = read_json(RN/'paired_group_bootstrap.json')['results']
        perf = read_json(RN/'performance.json')['cells']
        ex = read_json(RN/'export_verification.json')
        aff = Counter(a for r in trace for a in r['affine'])
        sa = list(csv.DictReader(open(RN/'sampling_audit.csv', encoding='utf8')))
        hb = {k: float(v) for k, v in dec['held']['B0'].items()}
        hn = {k: float(v) for k, v in dec['held']['NB1'].items()}
        L = ['# NB1 — YOLO26s từ COCO, sampling cân theo ảnh nguồn, full + tile1920', '',
             f"**{dec['quality']}** (thực thi: {dec['execution']}). Bước tiếp duy nhất: **{dec['next_action']}** — xem `NEXT_ACTION.md`. B0/serving giữ nguyên; không deploy, không seed 43/44, không RF-DETR, không dùng test.", '',
             f"Merged-held (phân tích chính): recall {f(hb['recall'])}→{f(hn['recall'])}, small {f(hb['small_recall'])}→{f(hn['small_recall'])}, precision {f(hb['precision'])}→{f(hn['precision'])}, FP/ảnh {f(hb['FP_per_image'], 2)}→{f(hn['FP_per_image'], 2)}, AP50–95 {f(hb['AP500'])}→{f(hn['AP500'])}. Gate đạt: **{g['passes']}**.", '',
             'Đây là so sánh gói baseline NB1 với B0, không tách được tác dụng riêng của khởi tạo/sampling/recipe/EMA. Một seed, validation phát triển đã dùng nhiều vòng.', '',
             '## Khởi tạo và chuyển 8 lớp', '',
             f"`yolo26s.pt` (SHA `{PRETRAINED_SHA[:12]}…`) → `DetectionModel(yaml, nc=8)` seed 2026 + native `.load()`: {init['init']['transferred']}/{init['init']['total_target_tensors']} tensor nạp nguyên giá trị (kiểm tra bằng nhau: {init['init']['transferred_values_equal']}); {len(init['init']['shape_mismatch_reinitialized'])} tensor lớp cuối phân loại (80→8, cả nhánh one2many và one2one) khởi tạo lại; không key thiếu/thừa; không map lớp COCO theo tên hay index. Hai head one2many/one2one có mặt, loss native `E2ELoss`; `end2end` của bản Ultralytics này là cờ chọn head khi inference (B0 cũng vậy), predictor P0 chọn one2one.", '',
             '## Dữ liệu, exposure và augmentation thực', '',
             f"Pool: 190 full + {cov['safe_tiles']}/{cov['geometric_tiles']} tile1920 an toàn; {cov['excluded_tiles']} tile bị loại **nguyên tile** vì có GT hiển thị trong (0; 0,5) (không xóa riêng GT). {len(cov['parents_full_fallback'])} parent không có tile an toàn dùng `FULL_FALLBACK_NO_SAFE_TILE` ({samp['fallback_inputs']} input); {len(cov['parents_pool_lt3'])} parent có 1–2 tile phải lặp ({samp['repeated_tile_within_epoch_inputs']} input lặp trong epoch). {cov['empty_unverified_negative_tiles']} tile rỗng chỉ được gắn `empty_unverified_negative`.",
             f"Full∪tile phủ 100% GT. Riêng tile phủ: " + ', '.join(f"{r['label']} {r['tile_only_GT']}/{r['GT']}" for r in cov['per_class']) + '. Phần còn lại chỉ được thấy ở full.', '',
             f"Lịch: {samp['inputs']} input, {samp['microbatches']} microbatch, {samp['updates']} update; mỗi parent đúng 4 input/epoch; 0 microbatch trùng parent; mọi tile an toàn được dùng (dùng ít nhất {samp['tile_usage_min']}, nhiều nhất {samp['tile_usage_max']} lần; gap tối đa {samp['max_gap_epochs']} epoch). 45.600 input không phải 45.600 ảnh độc lập: 190 parent, {samp['unique_groups']} inferred group.", '',
             '| View | Lớp | GT thấy/GT | Exposure | Median/GT | p90 | Top-5 parent share |', '|---|---|---:|---:|---:|---:|---:|']
        for r in sa:
            if r['label'] in ('nodule', 'atrophic_scar', 'hypertrophic_scar', 'closed_comedo') and r['view'] in ('full', 'context'):
                L.append(f"| {r['view']} | {r['label']} | {r['unique_GT_seen']}/{r['GT']} | {r['exposures']} | {float(r['per_GT_median']):.0f} | {float(r['p90']):.0f} | {float(r['top5_parent_share']):.3f} |")
        L += ['', 'View `context` gồm cả full fallback. Parent có ít tile làm tile đó lặp nhiều (tới 180 lần), nên exposure context của hypertrophic/nodule tập trung ở vài parent; cân parent không đồng nghĩa cân lớp hay bệnh nhân.', '',
              f"Augmentation thực trong run: affine áp dụng {aff['applied']}, `AFFINE_FALLBACK` {aff['AFFINE_FALLBACK']} ({aff['AFFINE_FALLBACK']/max(1, aff['applied']+aff['AFFINE_FALLBACK']):.1%} input full); tile không affine ({aff['none']} input chỉ màu/lật). Lật ngang {sum(r['flips'] for r in trace)} input. QA: roundtrip {geo['roundtrip_max_source_px']:.1e} px, oracle affine ≤{geo['affine_oracle']['max_px_error']:.2f} px, ID/lớp giữ nguyên; panel `panel/inputs.jpg` đã xem.", '',
              '## Optimizer, loss và counts', '',
              f"AdamW lr0 2e-4, betas 0,9/0,999, eps 1e-8; WD 5e-4 cho {tc['effective_optimizer']['group_sizes']['decay']} tensor weight, 0 cho {tc['effective_optimizer']['group_sizes']['nodecay']} norm weight và {tc['effective_optimizer']['group_sizes']['bias']} bias (hệ số WD theo batch = {tc['effective_optimizer']['wd_scale']}). LR tuyến tính theo epoch, epoch 1 = 2e-4, epoch 60 = 2e-6. Loss native batch-scaled cộng 4 microbatch (kiểm tra gradient lệch {tc['accumulation']['relative_grad_difference']:.2%} so tổng loss); BN dùng thống kê từng microbatch 2 ảnh, không tuyên bố tương đương batch 8.",
              f"Run: {man['updates']} successful update, {man['epochs']} epoch, criterion.update {man['criterion_updates']} lần (o2m cuối {ep[-1]['o2m']:.3f}), EMA update {man['EMA_updates']} lần, AMP retry {man['retries']} (window thử {man['attempted_windows']}); scale cuối {ep[-1]['scale']:.0f}; preclip grad norm tối đa {max(e['max_preclip'] for e in ep):.0f} (clip 10 hoạt động, không phải bằng chứng overflow). Loss/ảnh epoch 1 {ep[0]['mean_loss_per_image']:.3f} → epoch 60 {ep[-1]['mean_loss_per_image']:.3f} (loss giảm không chứng minh val tốt). VRAM đỉnh {man['peak_reserved_GiB']:.2f} GiB; {man['session_seconds']/3600:.2f} giờ.",
              f"Kết quả chính: `final_EMA.pt` (EMA epoch 60, SHA `{ex['EMA']['sha256'][:12]}…`), khớp checkpoint cuối và reload ổn định; `final_live.pt` chỉ kiểm roundtrip trên 2 ảnh train, không chấm val. Không chọn best epoch, không early-stop.", '',
              '## Kết quả B0 vs NB1 (40 val, profile P0)', '', 'AP50/AP50–95 là AP raw floor 0,001 cap 500 (không phụ thuộc ngưỡng). `full40_fixed` dùng ngưỡng lịch sử B0 (chỉ mô tả). So sánh chính: full refit và merged-held.', '',
              '| Model | Scope | TP | FP | FN | Recall | Small | Precision | FP/ảnh | Macro acne | Macro-F1 | AP50 | AP50–95 |', '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for r in comp:
            L.append(f"| {r['model']} | {r['scope']} | {r['TP']} | {r['FP']} | {r['FN']} | {f(r['recall'])} | {f(r['small_recall'])} | {f(r['precision'])} | {f(r['FP_per_image'], 2)} | {f(r['macro_acne_recall'])} | {f(r['macro_F1'])} | {f(r['AP50'])} | {f(r['AP500'])} |")
        L += ['', '### Từng lớp (merged-held; full refit trong `per_class.csv`)', '', '| Lớp | GT | B0 TP/FP | NB1 TP/FP | B0 recall | NB1 recall | B0 P | NB1 P | held: both/loss/gain |', '|---|---:|---|---|---:|---:|---:|---:|---|']
        cl = {(r['model'], r['scope'], r['label']): r for r in pc}
        for lab in LABELS:
            b, n = cl[('B0', 'merged_held40', lab)], cl[('NB1_EMA60', 'merged_held40', lab)]
            t = trans[f'merged_held40|{lab}']
            L.append(f"| {lab} | {b['GT']} | {b['TP']}/{b['FP']} | {n['TP']}/{n['FP']} | {f(b['recall'])} | {f(n['recall'])} | {f(b['precision'])} | {f(n['precision'])} | {t.get('both', 0)}/{t.get('loss', 0)}/{t.get('gain', 0)} |")
        t = trans['merged_held40|tiny_all']
        L += ['', f"Tiny <8px (full1280), mọi lớp, held: both {t.get('both', 0)}, loss {t.get('loss', 0)}, gain {t.get('gain', 0)}. Gain/loss đếm từ matching từng GT (`GT_transitions.csv`), không suy từ chênh lệch tổng.", '',
              '## Gate (V3.1/V4 nguyên bản)', '', '| So sánh | Đạt | Điều kiện trượt |', '|---|---|---|']
        for k in ['full_vs_deployed', 'full_vs_B0_refit', 'held_vs_deployed', 'held_vs_B0_refit']:
            L.append(f"| {k} | {g[k]['passes']} | {', '.join(g[k]['failed']) or '—'} |")
        L += ['', f"Unsupported protected calibration class: {g['unsupported_protected'] or 'không'}.", '', '## Bootstrap paired theo 8 inferred group (NB1 − B0, 2.000 lần, seed 2026)', '', '| Scope | Recall | Small | Precision | FP/ảnh | Nodule R | Atrophic R | Hypertrophic R |', '|---|---|---|---|---|---|---|---|']
        for scope, res in boot.items():
            L.append(f"| {scope} | " + ' | '.join(f"[{res[k]['CI95'][0]:+.3f}; {res[k]['CI95'][1]:+.3f}]" for k in ['recall', 'small_recall', 'precision', 'FP_per_image', 'nodule_recall', 'atrophic_scar_recall', 'hypertrophic_scar_recall']) + ' |')
        L += ['', 'Tử/mẫu tính lại mỗi lần; số replicate hợp lệ trong `paired_group_bootstrap.json`. CI không thay gate lớp bảo vệ; group không phải bệnh nhân đã xác minh.', '',
              '## Latency (cùng 40 ảnh/môi trường/wrapper P0; warmup 5; CUDA sync; decode+preprocess+forward+merge)', '', '| Model | p50 ms | p95 ms | Proposal thô/ảnh | Sau NMS/ảnh | Ảnh chạm cap2000 | CPU s/40 | VRAM GiB |', '|---|---:|---:|---:|---:|---:|---:|---:|']
        for k, p in perf.items():
            L.append(f"| {k} | {p['p50_ms']:.0f} | {p['p95_ms']:.0f} | {p['mean_raw_proposals']:.0f} | {p['mean_after_nms']:.0f} | {p['cap2000_hits']} | {p['cpu_process_s_40']:.0f} | {p['peak_reserved_GiB']:.3f} |")
        L += ['', 'Cùng kiến trúc/profile (10,4 pass/ảnh) nên khác biệt latency chủ yếu do số proposal trên floor và merge CPU. Không đặt SLO.', '',
              '## Panel', '', '`panel/NB1_vs_B0_changes.jpg`: tối đa 24 ca theo rule cố định (nodule loss/gain → hypertrophic → atrophic → tiny; sort theo ID), ngưỡng held; xanh lá GT, đỏ cùng lớp, cam lớp khác. Nhận xét kỹ thuật trong `visual_review.json`; không xác nhận chẩn đoán, không relabel.', '',
              '## Giới hạn', '', '- 40 ảnh validation đã dùng nhiều vòng; full refit có selection optimism; 8 inferred group không phải bệnh nhân; 32 nodule GT; một seed.',
              '- Train dùng square letterbox và chỉ tile an toàn; inference P0 dùng rect letterbox và mọi tile hình học — không giống tuyệt đối.',
              '- Annotation completeness/label trust là source-provided; tile rỗng không phải negative đã xác minh. Không bảo đảm selfie ngoài miền.', '',
              '## Chi phí', '', '| Hạng mục | Đã dùng | Giới hạn |', '|---|---:|---:|', f"| GPU compute session | {gpu/3600:.3f} giờ | 4 giờ |", f"| CPU compute session | {cpu/3600:.3f} giờ | 4 giờ |",
              f"| Artifact mới | {st['new_GiB']:.3f} GiB | 6 GiB |", f"| Ổ E còn trống | {st['free_GiB']:.1f} GiB | ≥15 GiB |", '',
              f"File bảo vệ kiểm lại: {prot['hashed']} hash + {prot['size_mtime']} size/mtime, không thay đổi. Không dịch vụ trả phí, không commit/push. Lịch sử kỹ thuật: `technical_history.json`."]
        (RN/'FINAL_REPORT.md').write_text('\n'.join(L)+'\n', encoding='utf-8')
        rb = ['# RUNBOOK — nb1_parent_context_v1', '', 'Tại `E:\\Project\\BinSpa_AI`, theo thứ tự đã chạy (mỗi lệnh GPU là một tiến trình riêng):', '', '```powershell']
        rb += [f'.\\venv\\Scripts\\python.exe -m scripts.nb1_parent_context_v1.{m}' for m in ['preflight', 'lock', 'pool', 'schedule', 'checks', 'training_checks']]
        rb += ['.\\venv\\Scripts\\python.exe -m scripts.nb1_parent_context_v1.train --dryrun 50', '.\\venv\\Scripts\\python.exe -m scripts.nb1_parent_context_v1.b0repro',
               '.\\venv\\Scripts\\python.exe -m scripts.nb1_parent_context_v1.train', '.\\venv\\Scripts\\python.exe -m scripts.nb1_parent_context_v1.infer',
               '.\\venv\\Scripts\\python.exe -m scripts.nb1_parent_context_v1.evaluate', '.\\venv\\Scripts\\python.exe -m scripts.nb1_parent_context_v1.decide',
               '.\\venv\\Scripts\\python.exe -m scripts.nb1_parent_context_v1.report', '```', '',
               'Nếu run chính bị ngắt: kiểm tra `runs/nb1_parent_context_v1/train/run_manifest.json` rồi chạy `... train --resume` (khôi phục model/EMA/optimizer/scheduler/scaler/criterion/RNG/vị trí lịch tại optimizer boundary; trace sau checkpoint được tách riêng). Không chạy lại run COMPLETE, không đổi LR/epoch. `preflight`/`lock`/`pool`/`schedule` từ chối ghi đè artifact đã khóa.']
        (RN/'RUNBOOK.md').write_text('\n'.join(rb)+'\n', encoding='utf-8')
        cost = dict(at=now(), GPU_hours=gpu/3600, CPU_hours=cpu/3600, artifact_GiB=st['new_GiB'], free_GiB=st['free_GiB'], limits=LIMITS, paid_services=False)
        write_json(RN/'cost.json', cost)
        write_json(RN/'handoff.json', dict(at=now(), execution=dec['execution'], quality=dec['quality'], next_action=dec['next_action'], gate_failures=dec['gate_failures'],
                                           hashes=dict(pretrained=PRETRAINED_SHA, B0=B0_SHA, final_EMA=ex['EMA']['sha256'], final_live=ex['live']['sha256'], checkpoints=man['checkpoints'],
                                                       pool=sha(CN/'pool_manifest.jsonl'), order=sha(CN/'sample_order.jsonl'), protocol=sha(CN/'protocol.json'),
                                                       evaluation_lock=sha(RN/'evaluation_lock.json'), NB1_predictions=sha(RN/'validation/NB1/predictions.jsonl')),
                                           counts=dict(updates=man['updates'], epochs=man['epochs'], EMA_updates=man['EMA_updates'], criterion_updates=man['criterion_updates'], retries=man['retries'], inputs=45600),
                                           cost=cost, serving_unchanged=True, B0_kept=True, NB1_saved_as_candidate=False, committed=False, protected_verified=prot, code=code_hashes()))
    task('NB1-11', 'DONE', f"FINAL_REPORT/RUNBOOK/handoff; protected {prot['hashed']}+{prot['size_mtime']} verified")
    print('REPORT DONE', flush=True)


if __name__ == '__main__':
    main()
