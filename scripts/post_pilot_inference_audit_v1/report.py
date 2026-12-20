"""PIA-09: preservation check, FINAL_REPORT.md, RUNBOOK.md, handoff.json (tables regenerated from CSV/JSON artifacts)."""
import csv
from .common import *

ORDER = ['B0_P0', 'B0_P1', 'C_P0', 'C_P1']


def rows(name):
    return list(csv.DictReader(open(RP/name, encoding='utf8')))


def f(x, n=4):
    return f'{float(x):.{n}f}'


def main():
    task('PIA-09', 'IN_PROGRESS', 'preservation + report')
    with session('cpu', 'PIA-09_report'):
        prot = protected_check()
        st = storage()
        gpu, cpu = used('gpu'), used('cpu')
        comp = rows('comparison.csv')
        pc = rows('per_class.csv')
        fac = rows('factor_comparison.csv')
        lin = rows('fp_lineage.csv')
        dec = read_json(RP/'decision.json')
        gates = read_json(RP/'gates.json')
        perf = read_json(RP/'performance.json')['cells']
        boot = read_json(RP/'paired_group_bootstrap.json')['results']
        es = read_json(RP/'error_summary.json')
        p0 = read_json(RP/'P0_reproduction.json')
        eq = read_json(RP/'threshold_search/summary.json')['P0_equivalence_with_pilot']
        L = ['# Post-pilot inference audit: B0/candidate × P0/P1 (grid768)', '',
             f"**Execution: {dec['execution']} · Quality: {dec['quality']}.** Bước tiếp duy nhất: **{dec['next_action']}** (`NEW_BASELINE_DESIGN.md`). Không train, không dùng test, không relabel; B0/serving và mọi artifact cũ giữ nguyên ({prot['hashed']} file hash + {prot['size_mtime']} file size/mtime đã kiểm lại).", '',
             '## Trả lời nhanh', '',
             '- **Thêm detail grid768 có ích không?** Không. Với B0, P1 phá kết quả (held recall 0,3963→0,2614, FP/ảnh 64,5→78,2, AP50–95 0,1138→0,0680): box từ detail768 chiếm trung bình ~390/500 slot đầu ra và gần như toàn FP, khiến cap500 đẩy TP ra và ngưỡng refit phải nâng. Với C, P1 gần như trung tính (held recall −0,008, small +0,018, FP +1,3/ảnh) — không đủ bù chi phí.',
             '- **Weights candidate có ích thêm không?** Có tín hiệu ở recall/small (C/P0−B0/P0 held: recall +0,022, small +0,047) nhưng mất nodule (held TP 17→7) và hypertrophic (37→32), AP giảm 0,0127; C/P1 thắng B0/P1 nhưng chỉ vì B0/P1 hỏng, và vẫn trượt gate nodule so B0/P1. Không chứng minh lợi ích đủ điều kiện.',
             '- **Giữ nodule/sẹo/P/FP/AP?** Không ô nào giữ được đồng thời; xem bảng gate.',
             f"- **Chi phí:** P1 tăng latency p50 ×{dec['latency_ratio_P1_over_P0']['B0']['p50']:.1f} (B0) và ×{dec['latency_ratio_P1_over_P0']['C']['p50']:.1f} (C); passes/ảnh 10,4→59,1. Vòng này dùng {gpu/3600:.3f} GPU-giờ, {cpu/3600:.3f} CPU-giờ, {st['new_GiB']:.3f} GiB artifact.",
             '', '## Kiểm tra trước khi chấm', '',
             f"- P0 tái lập từ cache pilot: counts exact, sai lệch metric {max(v['metric_max_abs_dev'] for v in p0['cells'].values())} (B0 TP1796/FP2558/AP50–95 0,113795; C TP2175/FP4251 ở ngưỡng lịch sử).",
             '- Wrapper (backend thật sau setup, FP16 fused, one-to-one, decode guard trên model được forward): 8 ảnh val đầu khớp bit với cache cho cả B0 và C; 3 ảnh train (id 1–3) reload lại identical. Trong mọi lần infer P1, tập con pass P0 merge lại **khớp exact** cache pilot trên 40/40 ảnh của cả hai weights → có premerge trace cho P0.',
             f"- 18 bài toán ngưỡng B0/P0, C/P0 tính lại bằng cùng code/ngân sách khớp kết quả pilot (thresholds, số vector, grid hash): {all(v['all_equal'] for v in eq.values())}; gate C/P0 tái lập đúng danh sách fail của pilot.",
             '- Grid768 khóa trước inference, chỉ từ kích thước ảnh: 48/54/42 window cho ảnh 3448×4600/3456×5184/3128×4171, không padding, không chọn ROI/tile theo score, 9 unit test hình học/merge/matching/gate đạt (`geometry_checks.json`; lần chạy đầu đếm 18 do class bị thu thập hai lần — đã sửa, xem `technical_history.json`). Dry-run chỉ trên 3 ảnh train.',
             '', '## Bảng 4 ô', '', 'AP50/AP50–95 là AP raw floor0,001 cap500, không phụ thuộc ngưỡng. `full40_fixed` = ngưỡng lịch sử B0 (chẩn đoán, không chọn winner); `full40_refit` có selection optimism; `merged_held40` (8 fold fit35/held5) là phân tích chính.', '',
             '| Ô | Scope | TP | FP | Recall | Small | Precision | FP/ảnh | Macro-F1 | AP50 | AP50–95 |', '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for c in ORDER:
            for r in comp:
                if r['cell'] == c:
                    L.append(f"| {c} | {r['scope']} | {r['TP']} | {r['FP']} | {f(r['recall'])} | {f(r['small_recall'])} | {f(r['precision'])} | {f(r['FP_per_image'], 2)} | {f(r['macro_F1'])} | {f(r['AP50'])} | {f(r['AP500'])} |")
        L += ['', '### Lớp bảo vệ (TP/GT, FP)', '', '| Ô | Scope | nodule | atrophic | hypertrophic |', '|---|---|---|---|---|']
        for c in ORDER:
            for scope in ['full40_fixed', 'full40_refit', 'merged_held40']:
                cl = {r['label']: r for r in pc if r['cell'] == c and r['scope'] == scope}
                L.append(f"| {c} | {scope} | " + ' | '.join(f"{cl[k]['TP']}/{cl[k]['GT']}, FP{cl[k]['FP']}" for k in ['nodule', 'atrophic_scar', 'hypertrophic_scar']) + ' |')
        L += ['', 'Mọi lớp còn lại trong `per_class.csv`.', '', '## Gate (V3.1/V4, không đổi)', '', '| Ô | Full vs deployed | Full vs B0 refit | Held vs deployed | Held vs B0 refit | vs B0/P1 refit (full/held) | Đạt |', '|---|---|---|---|---|---|---|']
        for c in ['B0_P1', 'C_P0', 'C_P1']:
            g = gates['cells'][c]
            extra = f"{g['full_vs_B0_P1_refit']['passes']}/{g['held_vs_B0_P1_refit']['passes']}" if c == 'C_P1' else '—'
            L.append(f"| {c} | {g['full_vs_deployed']['passes']} | {g['full_vs_B0_new']['passes']} | {g['held_vs_deployed']['passes']} | {g['held_vs_B0_new']['passes']} | {extra} | **{g['passes']}** |")
        L += ['']
        for c in ['B0_P1', 'C_P0', 'C_P1']:
            L.append(f"- {c} trượt held vs B0 refit: {', '.join(gates['cells'][c]['held_vs_B0_new']['failed'])}" + (f"; vs B0/P1 refit: {', '.join(gates['cells'][c]['held_vs_B0_P1_refit']['failed'])}" if c == 'C_P1' else '') + '.')
        L += ['', 'B0/P1 không bị áp điều kiện “thắng chính nó”. Gate unit test (tăng tiny nhưng mất nodule, FP gần như không giảm, AP giảm ⇒ fail) đạt.', '',
              '## Tách tác dụng view và weights (held, refit cùng phương pháp)', '', '| So sánh | Recall | Small | Precision | FP/ảnh | Macro-F1 | AP50–95 | ΔTP nodule | ΔTP atrophic | ΔTP hypertrophic | CI95 recall (bootstrap group) |', '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
        for r in fac:
            if r['scope'] == 'merged_held40':
                ci = boot['merged_held40'][r['comparison']]['recall']['CI95']
                L.append(f"| {r['comparison']} | {float(r['recall']):+.4f} | {float(r['small_recall']):+.4f} | {float(r['precision']):+.4f} | {float(r['FP_per_image']):+.2f} | {float(r['macro_F1']):+.4f} | {float(r['AP500']):+.4f} | {float(r['TP_nodule']):+.0f} | {float(r['TP_atrophic_scar']):+.0f} | {float(r['TP_hypertrophic_scar']):+.0f} | [{ci[0]:+.3f}; {ci[1]:+.3f}] |")
        L += ['', 'Full40 refit và fixed-threshold trong `factor_comparison.csv` (không trộn scope). Bootstrap paired 2.000 lần theo 8 inferred group, seed 2026, tính lại tử/mẫu; không thay gate lớp bảo vệ. Tương tác (C_P1−C_P0)−(B0_P1−B0_P0) dương chủ yếu vì B0/P1 sụp, không phải vì C/P1 tốt hơn C/P0.', '',
              '## Vì sao P1 thất bại — trace theo stage', '', '| Ô | Scope | TP/FP từ full | TP/FP từ tile1920 | TP/FP từ detail768 |', '|---|---|---|---|---|']
        for r in lin:
            L.append(f"| {r['cell']} | {r['scope']} | {r['full_TP']}/{r['full_FP']} | {r['tile1920_TP']}/{r['tile1920_FP']} | {r['detail768_TP']}/{r['detail768_FP']} |")
        cap = es['cap']
        L += ['', f"Cap trung gian 2.000: B0 chạm ở {cap['B0']['cap2000_hit_P0_images']}/40 ảnh (P0) và {cap['B0']['cap2000_hit_P1_images']}/40 (P1; trung bình {cap['B0']['mean_after_nms_P1']:.0f} box sau NMS); C chạm {cap['C']['cap2000_hit_P0_images']}→{cap['C']['cap2000_hit_P1_images']}/40. Box có nguồn detail trong top500: B0 {cap['B0']['mean_output_from_detail']:.0f}/ảnh, C {cap['C']['mean_output_from_detail']:.0f}/ảnh.", '',
              'Chuyển trạng thái P0→P1 cùng weights (held, mọi GT bảo vệ và mọi tiny):', '', '| Weights | Nhóm | both | loss | gain | neither | Outcome của loss ở P1 |', '|---|---|---:|---:|---:|---:|---|']
        for key, s in es['summary'].items():
            w, scope = key.split('|')
            if scope != 'merged_held40':
                continue
            for lab, x in s.items():
                t = x['transitions']
                L.append(f"| {w} | {lab} | {t.get('both', 0)} | {t.get('loss', 0)} | {t.get('gain', 0)} | {t.get('neither', 0)} | {'; '.join(k.replace('|', ' @ ')+f' {v}' for k, v in x['P1_loss_outcomes'].items()) or '—'} |")
        L += ['', 'Outcome không đếm chồng theo thứ tự: đúng lớp, score thấp, sai lớp, định vị, cạnh tranh matching/NMS, cap, thiếu proposal; stage lấy từ pass trace thật (không còn UNKNOWN). Với B0, mất do `score_low` nghĩa là box vẫn còn nhưng ngưỡng refit phải nâng để chặn FP detail; `cap|cap500` là box bị đẩy khỏi top500 bởi box detail điểm cao. Không giả định union nhiều proposal tăng recall.', '',
              '## Audit có trọng tâm (PIA-03)', '', 'Chi tiết: `TARGETED_AUDIT.md`. Toàn bộ GT có ở view A của pilot; B (detail768) chỉ phủ 12/143 nodule, 998/6.228 atrophic, 80/520 hypertrophic. 125/131 nodule vắng ở B có crop hợp lệ chứa trọn nhưng quy tắc “một crop/context, gần tâm context” chọn crop khác; không nodule nào >768px. Đây là cơ chế sampling mô tả được từ train, chưa chứng minh nhân quả với mất TP trên val. Kiểm tra kỹ thuật nhãn: mapping 0–7 khớp, 0 box hình học sai, 0 duplicate/near-duplicate IoU≥0,9 (train và val). Không phát hiện lỗi kỹ thuật/ontology; annotation trust vẫn chưa được xác minh độc lập.', '',
              '## Latency (cùng môi trường, wrapper, ảnh; warmup 5 ảnh đầu theo id, 1 lượt 40 ảnh, CUDA synchronize; gồm đọc ảnh+preprocess+forward+merge)', '', '| Ô | p50 ms | p95 ms | first call ms | passes/ảnh | input px/ảnh | CPU process s/40 | VRAM đỉnh GiB |', '|---|---:|---:|---:|---:|---:|---:|---:|']
        for c in ORDER:
            p = perf[c]
            L.append(f"| {c} | {p['p50_ms']:.0f} | {p['p95_ms']:.0f} | {p['first_call_ms']:.0f} | {p['mean_passes']:.1f} | {p['input_pixels_per_image']/1e6:.1f}M | {p['cpu_process_s_40']:.0f} | {p['peak_reserved_GiB']:.3f} |")
        L += ['', f"GPU: {read_json(RP/'performance.json')['gpu']}. B0 chậm hơn C cùng profile vì B0 sinh nhiều proposal trên floor hơn (merge CPU nặng hơn), không phải do forward. Không đặt SLO mới.", '',
              '## Quyết định', '', f"Bảng mục 8: **{dec['decision_row']}** ⇒ dừng search grid; bàn giao `NEW_BASELINE_DESIGN.md` (NB1: YOLO26s từ COCO, manifest cân theo parent, view train khớp profile P0, detail nhắm theo GT, recipe V1-A, EMA cuối khóa trước). RF-DETR Small chỉ được đề xuất re-evaluation checkpoint V1 sẵn có. Không có job training nào được tạo.", '',
              '## Giới hạn', '', '- Validation 40 ảnh đã dùng nhiều vòng (repeated development validation); refit full40 có selection optimism; 8 inferred group không phải bệnh nhân đã xác minh; 32 nodule GT; một seed cho C.',
              '- Annotation completeness/label trust là source-provided, chưa kiểm định độc lập; FP vùng không nhãn chỉ có thể flag, không được miễn trừ.',
              '- Không có box ở floor/cap không có nghĩa là trần tuyệt đối của model.', '',
              '## Chi phí và artifact', '', '| Hạng mục | Đã dùng | Giới hạn |', '|---|---:|---:|',
              f"| GPU compute session | {gpu/3600:.3f} giờ | 4 giờ |", f"| CPU compute session | {cpu/3600:.3f} giờ | 8 giờ |", f"| Artifact mới | {st['new_GiB']:.3f} GiB | 8 GiB |", f"| Ổ E còn trống | {st['free_GiB']:.1f} GiB | giữ ≥15 GiB |", '',
              'Compute session là elapsed time (gồm dry-run, inference, latency, search); một lần mở phiên GPU thứ hai bị khóa từ chối vì chính tiến trình còn giữ CUDA context — xử lý bằng tiến trình riêng, không mất output (`technical_history.json`). Không dịch vụ trả phí.', '',
              'Artifact chính: `preflight.json`, `protected_files.json`, `input_manifest.json`, `protocol_lock.json` (+ `configs/post_pilot_inference_audit_v1/protocol.json`), `P0_reproduction.json`, `wrapper_checks.json`, `TARGETED_AUDIT.md`, `coverage_by_class*.csv`, `protected_transitions.csv`, `protected_absent_from_B.csv`, `grid_manifest.json`, `geometry_checks.json`, `dryrun.json`, `resource_estimate.json`, `predictions/`, `passes/`, `raw_metrics.csv`, `threshold_search/`, `comparison.csv`, `per_class.csv`, `gates.json`, `factor_comparison.csv`, `error_analysis.csv`, `error_summary.json`, `fp_lineage.csv`, `paired_group_bootstrap.json`, `performance.json`, `panel/`, `visual_review.json`, `decision.json`, `NEXT_ACTION.md`, `NEW_BASELINE_DESIGN.md`, `baseline_inventory.json`. Pass trace nén: `runs/post_pilot_inference_audit_v1/P1/{B0,C}/`.']
        (RP/'FINAL_REPORT.md').write_text('\n'.join(L)+'\n', encoding='utf-8')
        rb = ['# RUNBOOK — post_pilot_inference_audit_v1', '', 'Tại `E:\\Project\\BinSpa_AI`, `venv\\Scripts\\python.exe`. Các lệnh đã thực thi đúng thứ tự:', '', '```powershell',
              '.\\venv\\Scripts\\python.exe -m scripts.post_pilot_inference_audit_v1.preflight',
              '.\\venv\\Scripts\\python.exe -m scripts.post_pilot_inference_audit_v1.lock',
              '.\\venv\\Scripts\\python.exe -m scripts.post_pilot_inference_audit_v1.p0check',
              '.\\venv\\Scripts\\python.exe -m scripts.post_pilot_inference_audit_v1.audit',
              '.\\venv\\Scripts\\python.exe -m unittest tests.post_pilot_inference_audit_v1.test_geometry -v',
              '.\\venv\\Scripts\\python.exe -m scripts.post_pilot_inference_audit_v1.dryrun',
              '.\\venv\\Scripts\\python.exe -m scripts.post_pilot_inference_audit_v1.infer B0',
              '.\\venv\\Scripts\\python.exe -m scripts.post_pilot_inference_audit_v1.infer C',
              '.\\venv\\Scripts\\python.exe -m scripts.post_pilot_inference_audit_v1.evaluate',
              '.\\venv\\Scripts\\python.exe -m scripts.post_pilot_inference_audit_v1.analysis latency',
              '.\\venv\\Scripts\\python.exe -m scripts.post_pilot_inference_audit_v1.analysis analysis',
              '.\\venv\\Scripts\\python.exe -m scripts.post_pilot_inference_audit_v1.decide',
              '.\\venv\\Scripts\\python.exe -m scripts.post_pilot_inference_audit_v1.report', '```', '',
              'Mỗi phiên GPU phải là một tiến trình riêng (khóa GPU dùng chung từ chối khi tiến trình còn giữ CUDA context). `infer` resume theo ảnh với `run_key.json` (protocol/weights/code hash); lệch key thì dừng, không trộn output. `preflight` và `lock` từ chối chạy lại để không reset danh sách bảo vệ/protocol. Search ngưỡng dùng lại `threshold_search/*/result.json` đã có.',
              '', 'Không có lệnh train trong vòng này; NB1 chỉ là thiết kế.']
        (RP/'RUNBOOK.md').write_text('\n'.join(rb)+'\n', encoding='utf-8')
        write_json(RP/'cost.json', dict(at=now(), GPU_hours=gpu/3600, CPU_hours=cpu/3600, artifact_GiB=st['new_GiB'], free_GiB=st['free_GiB'], limits=LIMITS, paid_services=False))
        write_json(RP/'handoff.json', dict(at=now(), execution='COMPLETE', quality=dec['quality'], next_action=dec['next_action'], next_artifact=str(RP/'NEW_BASELINE_DESIGN.md'),
                                           hashes=dict(B0=B0_SHA, C=read_json(CP/'protocol.json')['weights']['C']['sha256'], protocol=sha(CP/'protocol.json'),
                                                       predictions={c: sha(RP/'predictions'/c/'predictions.jsonl') for c in ['B0_P1', 'C_P1']},
                                                       P0_cache={w: v['predictions_sha256'] for w, v in p0['cells'].items()}),
                                           cost=read_json(RP/'cost.json'), gate_failures=dec['gate_failures'],
                                           source_coverage='40/40 val images, all 4491 GT; train audit 190 images/20814 GT; test not opened',
                                           protected_files_verified=prot, training_jobs_created=0, serving_changed=False, committed=False,
                                           limits=dec['limits'], code=code_hashes()))
    task('PIA-08', 'DONE', 'decision.json, NEXT_ACTION.md, NEW_BASELINE_DESIGN.md; no training job')
    task('PIA-07', 'DONE', 'factor/error/fp_lineage/bootstrap/performance; P1 panel viewed')
    task('PIA-09', 'DONE', f"FINAL_REPORT/RUNBOOK/handoff; protected {prot['hashed']}+{prot['size_mtime']} verified")
    print('REPORT DONE', flush=True)


if __name__ == '__main__':
    main()
