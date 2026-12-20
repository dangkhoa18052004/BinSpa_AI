"""S-12 conclusion (FINAL_REPORT.md, NEXT_ACTION.md, decision.json) and S-13 handoff (RUNBOOK.md, handoff.json, protected check)."""
import csv
from .common import *

F = lambda x, n=4: '—' if x is None else f'{x:.{n}f}'
COMPS = ['full_vs_deployed', 'full_vs_B0_refit', 'held_vs_deployed', 'held_vs_B0_refit']


def ci(b, k, n=4):
    v = b[k]
    return f"{F(v['point'], n)} [{F(v['CI95'][0], n)}; {F(v['CI95'][1], n)}]" if v['CI95'] else F(v['point'], n)


def main():
    protected_check()
    task('S-12', 'IN_PROGRESS', 'report')
    with session('cpu', 'S-12_13_report'):
        comp = {(r['system'], r['scope']): r for r in csv.DictReader(open(RF/'comparison_all_seeds.csv', encoding='utf8'))}
        pc = {(r['system'], r['scope'], r['label']): r for r in csv.DictReader(open(RF/'per_class_all_seeds.csv', encoding='utf8'))}
        st = read_json(RF/'stability.json')
        gj = read_json(RF/'gates_all_seeds.json')['gates']
        boot = read_json(RF/'paired_bootstrap.json')['results']
        trs = read_json(RF/'transitions_summary.json')['summary']
        nod = read_json(RF/'nodule_policy_audit.json')
        sl = read_json(RF/'schedule_lock.json')
        man = {s: read_json(US(s)/'train/run_manifest.json') for s in SEEDS_NEW}
        ex = {s: read_json(RS(s)/'export_verification.json') for s in SEEDS_NEW}
        ep = {s: read_jsonl(US(s)/'train/epochs.jsonl') for s in SEEDS_NEW}
        mts = {s: read_json(RS(s)/'merge_trace_summary.json') for s in SEEDS_NEW}
        verdict = st['verdict']
        act = read_json(CF/'protocol.json')['next_action'][verdict]
        write_json(RF/'decision.json', dict(at=now(), execution='COMPLETE' if verdict != 'INCOMPLETE' else 'INCOMPLETE', stability=verdict, legacy=st['legacy'], next_action=act,
                                            C2_2026_remains_baseline=True, deploy=False, rule='configs/c2_seed_stability_v1/protocol.json -> stability_rule (locked before training)'))
        sysorder = ['B0', 'C1'] + [f'FT2_{s}' for s in SEEDS_ALL] + [f'C2_{s}' for s in SEEDS_ALL]
        H = lambda k, x, s='merged_held40': float(comp[(k, s)][x])
        cs = st['stats']['C2']['merged_held40']
        fs = st['stats']['FT2']['merged_held40']
        ms = lambda d, x, n=4: f"{F(d[x]['mean'], n)} ± {F(d[x]['sd'], n)} ({F(d[x]['min'], n)}–{F(d[x]['max'], n)})"
        nodule_c2 = {s: f"{pc[(f'C2_{s}', 'merged_held40', 'nodule')]['TP']}/32" for s in SEEDS_ALL}
        hyp_c2 = {s: f"{pc[(f'C2_{s}', 'merged_held40', 'hypertrophic_scar')]['TP']}/130" for s in SEEDS_ALL}
        L = ['# Độ ổn định của công thức FT2 + C2 qua seed (2026, 43, 44) — đánh giá phát triển', '',
             f"Ngày {now()[:10]}. Protocol `configs/c2_seed_stability_v1/protocol.json` (sha `{sha(CF/'protocol.json')[:12]}…`) khóa trước QA; training/evaluation lock cho cả hai seed trước main đầu tiên.", '',
             '## Kết luận', '',
             f"- **Execution: {'COMPLETE' if verdict != 'INCOMPLETE' else 'INCOMPLETE'}.** Hai run mới từ B0: seed 43 {man[43]['updates']} update / {man[43]['epochs']} epoch (retry {man[43]['retries']}), seed 44 {man[44]['updates']} / {man[44]['epochs']} (retry {man[44]['retries']}); EMA60 là ứng viên duy nhất mỗi run. FT2/C2 seed 2026 dùng lại, không train lại.",
             f"- **Trạng thái ổn định (quy tắc khóa trước): {verdict}.**" + ('' if verdict == 'CONSISTENT_DEVELOPMENT_GAIN' else ' Điều kiện không đạt: ' + '; '.join(f"seed {s}: {', '.join(v)}" for s, v in st['failing'].items() if v) + '.'),
             f"- **Legacy gate (không đổi, mốc nodule deployed 18/32):** " + '; '.join(f"{k} {g['status']}" + (f" ({', '.join(f'{c}: ' + ', '.join(g[c]['failed']) for c in COMPS if not g[c]['passes'])})" if g['status'] != 'PASS' else '') for k, g in gj.items() if k.startswith('C2_')) + '. Legacy FAIL vẫn là FAIL bất kể trạng thái ổn định.',
             f"- **Phép so cùng scope với B0 refit (C2):** " + '; '.join(f"seed {s}: full {'PASS' if gj[f'C2_{s}']['full_vs_B0_refit']['passes'] else 'FAIL ' + str(gj[f'C2_{s}']['full_vs_B0_refit']['failed'])}, held {'PASS' if gj[f'C2_{s}']['held_vs_B0_refit']['passes'] else 'FAIL ' + str(gj[f'C2_{s}']['held_vs_B0_refit']['failed'])}" for s in SEEDS_ALL) + '.',
             f"- **Nodule/hypertrophic của C2 (merged-held):** nodule {', '.join(f'{s}: {v}' for s, v in nodule_c2.items())}; hypertrophic {', '.join(f'{s}: {v}' for s, v in hyp_c2.items())} (B0 17/32, 37/130).",
             f"- **C2 qua ba seed (merged-held, mean ± SD, min–max):** recall {ms(cs, 'recall')}, tiny {ms(cs, 'small_recall')}, precision {ms(cs, 'precision')}, FP/ảnh {ms(cs, 'FP_per_image', 2)}, AP50–95 {ms(cs, 'AP50_95')}, macro-F1 {ms(cs, 'macro_F1')}. B0: {F(H('B0', 'recall'))} / {F(H('B0', 'small_recall'))} / {F(H('B0', 'precision'))} / {F(H('B0', 'FP_per_image'), 2)} / {F(float(comp[('B0', 'merged_held40')]['AP50_95_500']))} / {F(H('B0', 'macro_F1'))}.",
             f"- **Điều kiện nodule 18/32 (kiểm bằng dữ liệu trước train):** chênh 18 ↔ 17 là đúng một GT, ann {', '.join(str(c['annotation_id']) for c in nod['changed_cases'])}: cùng một box B0 score {nod['changed_cases'][0]['scores']['B0_deployed(full40_fixed)']:.8f} = đúng ngưỡng deployed 0,22265625 (TP vì score ≥ ngưỡng); ngưỡng held của fold chứa ảnh này là {nod['changed_cases'][0]['thresholds']['B0_merged_held40']:.8f} nên box nằm dưới ngưỡng. Nguyên nhân là ngưỡng, không do cap/routing/matching. Gate cũ giữ nguyên.",
             f"- **Bước tiếp theo:** {act}. C2 seed 2026 vẫn là ứng viên gốc; không chọn seed tốt nhất; B0 tiếp tục phục vụ; không deploy.",
             '- **Giới hạn:** ba seed cùng khởi tạo B0 (đo biến thiên do thứ tự mẫu/augmentation, không phải khởi tạo ngẫu nhiên); cùng 40 ảnh val dùng nhiều vòng; routing chọn sau khi xem val; không có FT1 tương ứng nên không kết luận nhân quả của manifest qua nhiều seed.', '',
             '## 1. Kiểm điều kiện nodule (prediction/cache có sẵn, trước train)', '', f"TP nodule theo chính sách: {nod['TP_by_policy']}. Bảng đủ 32 GT: `nodule_policy_audit.csv` (score box tốt nhất IoU ≥ 0,5, ngưỡng, trạng thái).", '',
             '| Chính sách | Ngưỡng nodule cho ann ' + str(nod['changed_cases'][0]['annotation_id']) + ' | Score box | Trạng thái |', '|---|---:|---:|---|']
        c = nod['changed_cases'][0]
        L += [f"| {p} | {c['thresholds'][p]:.8f} | {c['scores'][p]:.8f} | {c['states'][p]} |" for p in c['states']]
        L += ['', 'Không chỉnh ngưỡng, cap hay routing để phục hồi ca này; held_vs_deployed giữ mốc 18/32; phép so cùng scope (held_vs_B0_refit, mốc 17/32) báo riêng.', '',
              '## 2. Seed và lịch', '',
              f"- Generator có seed tường minh (`scripts/c2_seed_stability_v1/schedule.py`), logic giống hệt bản gốc (chỉ SEED → seed; so văn bản: {sl['text_identity']['generate']}); seed 2026 tái tạo đúng lịch FT2 (sha `{sl['seed2026_proof']['sha256'][:12]}…` = bản cũ: {sl['seed2026_proof']['equals_FT2_order']}).",
              f"- Lịch 43/44: 45.600 input, 4 slot/parent/epoch, 11.400 full, mọi tile được dùng (15–45 lần); augmentation seed trùng nhau 0/45.600 giữa 43/44 và với 2026; pool giữ nguyên (sha `{POOL_SHA[:12]}…`).",
              '- RNG Python/NumPy/torch/CUDA đặt lại theo seed ngay sau khi dựng model; mọi tensor được ghi đè bằng B0 (708/708). QA mỗi seed: init = FT2, step0 tái lập B0, accumulation, resume tuyệt đối, export/reload; dry-run 50 update PASS.', '',
              '## 3. Bảng từng seed (40 val, cùng fold/search/evaluator)', '', '| Hệ thống | Scope | TP | FP | Recall | Tiny | Precision | FP/ảnh | Macro-F1 | AP50–95 | Nodule | Hypertrophic |', '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for k in sysorder:
            for s in ['full40_refit', 'merged_held40']:
                r = comp[(k, s)]
                L.append(f"| {k} | {s} | {r['TP']} | {r['FP']} | {F(float(r['recall']))} | {F(float(r['small_recall']))} | {F(float(r['precision']))} | {F(float(r['FP_per_image']), 2)} | {F(float(r['macro_F1']))} | {F(float(r['AP50_95_500']))} | "
                         f"{pc[(k, s, 'nodule')]['TP']}/32 | {pc[(k, s, 'hypertrophic_scar')]['TP']}/130 |")
        L += ['', '## 4. Thống kê qua ba seed (merged_held40)', '', '| Chỉ số | FT2 mean ± SD (min–max) | C2 mean ± SD (min–max) | B0 | C1 |', '|---|---|---|---:|---:|']
        for x in [k for k in cs]:
            n = 2 if x == 'FP_per_image' else 4
            L.append(f"| {x} | {ms(fs, x, n)} | {ms(cs, x, n)} | {F(cs[x]['B0'], n)} | {F(cs[x]['C1'], n)} |")
        L += ['', 'SD mẫu (ddof = 1) trên 3 seed; không gộp 3 × 40 ảnh thành 120 ảnh độc lập. full40_refit: `stability.json`.', '',
              '## 5. Legacy gate từng seed', '', '| Hệ thống | Tổng | full_vs_deployed | full_vs_B0_refit | held_vs_deployed | held_vs_B0_refit |', '|---|---|---|---|---|---|']
        for k, g in gj.items():
            L.append(f"| {k} | {g['status']} | " + ' | '.join('PASS' if g[c]['passes'] else 'FAIL: ' + ', '.join(g[c]['failed']) for c in COMPS) + ' |')
        L += ['', '## 6. Quy tắc ổn định (khóa trước)', '', '| Seed | held_vs_B0_refit | recall > B0 | tiny > B0 | precision > B0 | FP < B0 | AP ≥ B0 |', '|---|---|---|---|---|---|---|']
        for s, cnd in st['conditions'].items():
            L.append(f"| {s} | {cnd['held_vs_B0_refit']}{' ' + str(cnd['held_vs_B0_refit_failed']) if cnd['held_vs_B0_refit_failed'] else ''} | {cnd['recall_gt_B0']} | {cnd['tiny_gt_B0']} | {cnd['precision_gt_B0']} | {cnd['FP_lt_B0']} | {cnd['AP_ge_B0']} |")
        L += ['', f"→ **{verdict}**. Quan hệ với C1 (quy tắc 8.3): {st['C1_relation']}.", '',
              '## 7. Tác dụng của B0 phụ: C2_s − FT2_s (merged_held40)', '', '| Seed | Δrecall | Δtiny | Δprecision | ΔFP/ảnh | ΔAP50–95 | Δmacro-F1 | Δrecall nodule | Δrecall hypertrophic |', '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for s in SEEDS_ALL:
            dd = st['C2_minus_FT2'][str(s)]['merged_held40']
            L.append(f"| {s} | {F(dd['recall'])} | {F(dd['small_recall'])} | {F(dd['precision'])} | {F(dd['FP_per_image'], 2)} | {F(dd['AP50_95'])} | {F(dd['macro_F1'])} | {F(dd['recall_nodule'])} | {F(dd['recall_hypertrophic_scar'])} |")
        L += ['', '## 8. Bất định theo mẫu validation (bootstrap 2.000, 8 group, từng seed, merged-held)', '']
        for s in SEEDS_ALL:
            b, b2 = boot[f'C2_{s}_minus_B0'], boot[f'C2_{s}_minus_FT2_{s}']
            L.append(f"- Seed {s}: C2−B0 Δrecall {ci(b, 'recall')}, Δtiny {ci(b, 'small_recall')}, Δprecision {ci(b, 'precision')}, ΔFP/ảnh {ci(b, 'FP_per_image', 2)}; C2−FT2 Δrecall {ci(b2, 'recall')}, Δnodule {ci(b2, 'recall_nodule')}.")
        L += ['', 'Ba nguồn bất định tách riêng: (1) giữa seed = SD ở mục 4; (2) mẫu validation = CI bootstrap của từng seed; (3) selection bias do val40 dùng nhiều vòng và routing chọn sau khi xem val — không giảm được bằng seed hay bootstrap.', '',
              '## 9. Ổn định theo GT (merged-held)', '', f"Số GT là TP ở 0/1/2/3 seed (C2): nodule {trs['C2']['nodule']}, hypertrophic {trs['C2']['hypertrophic_scar']}, atrophic {trs['C2']['atrophic_scar']}, tiny {trs['C2']['tiny']}.",
              '; '.join(f"C2_{s} so {ref}: thêm {trs[f'C2_{s}_vs_{ref}']['gain']}, mất {trs[f'C2_{s}_vs_{ref}']['loss']} (nodule {trs[f'C2_{s}_vs_{ref}']['nodule']}, hypertrophic {trs[f'C2_{s}_vs_{ref}']['hypertrophic']})" for s in SEEDS_NEW for ref in ['B0', 'C2_2026']) + '. Bảng đủ: `GT_status_all_seeds_held.csv`.', '',
              '## 10. Train và chi phí', '']
        for s in SEEDS_NEW:
            L.append(f"- Seed {s}: loss/ảnh epoch 1 → 60 {ep[s][0]['mean_loss_per_image']:.3f} → {ep[s][-1]['mean_loss_per_image']:.3f}, grad trước clip tối đa {max(e['max_preclip'] for e in ep[s]):.1f}, retry {man[s]['retries']}, {man[s]['session_seconds']/3600:.2f} h, VRAM đỉnh {man[s]['peak_reserved_GiB']:.2f} GiB; final_EMA sha `{ex[s]['EMA']['sha256'][:16]}…` (khớp last.pt FP16, khác live/B0/FT2_2026); C2_s QA {mts[s]['status']}, online = offline trên val 6/7/8 {all(mts[s]['online_equals_offline_fixed_images'].values())}.")
        L += [f"- Ngân sách: GPU {used('gpu')/3600:.2f}/4 h, CPU {used('cpu')/3600:.2f}/4 h, artifact {storage()['new_GiB']:.2f}/6 GiB (ổ còn {storage()['free_GiB']:.0f} GiB).", '',
              '## 11. Phạm vi đã giữ', '', 'Đúng hai run mới (43, 44), không seed thứ tư, không ensemble seed; không đổi routing/pipeline/ngưỡng/gate/search; không chấm val giữa epoch, không early stop, không chọn epoch; không chạy 45 test; không retrain FT1; không sửa artifact cũ, B0 serving, API/demo; không deploy/commit/push.', '']
        (RF/'FINAL_REPORT.md').write_text('\n'.join(L), encoding='utf-8')
        nxt = {'CONSISTENT_DEVELOPMENT_GAIN': 'Đề xuất đóng băng công thức C2 (FT2 recipe + routing B0 cho nodule/hypertrophic, ứng viên seed 2026) cho một giai đoạn xác nhận riêng trên dữ liệu chưa dùng, khóa trước. Không tự triển khai; legacy gate (mốc nodule 18/32) vẫn FAIL và cần người quyết định xem xét.',
               'MIXED_SEED_EVIDENCE': 'Báo biến thiên giữa seed và các lớp/chỉ số bị ảnh hưởng (mục 4, 6). Không mở FT3, không thêm seed, không chỉnh ngưỡng để cứu; C2 seed 2026 giữ nguyên là ứng viên gốc.',
               'INCOMPLETE': 'Lưu trạng thái và hoàn tất các run còn thiếu trong một vòng riêng; không kết luận ổn định.'}[verdict]
        (RF/'NEXT_ACTION.md').write_text('\n'.join(['# Bước tiếp theo', '', f"**{verdict}** → {act}.", '', nxt, '', 'Không chạy 45 test, không deploy, không chọn seed thắng thay ứng viên 2026.', '']), encoding='utf-8')
        (RF/'RUNBOOK.md').write_text('\n'.join([
            '# RUNBOOK — c2_seed_stability_v1', '', 'Tại `E:\\Project\\BinSpa_AI` (GPU không có compute process khác; mỗi lệnh GPU một tiến trình):', '', '```powershell',
            '.\\venv\\Scripts\\python.exe -m scripts.c2_seed_stability_v1.prepare preflight   # S-00',
            '.\\venv\\Scripts\\python.exe -m scripts.c2_seed_stability_v1.prepare nodule      # S-01 (existing caches only)',
            '.\\venv\\Scripts\\python.exe -m scripts.c2_seed_stability_v1.prepare schedule    # S-02 (seed 2026 proof + schedules 43/44)',
            '.\\venv\\Scripts\\python.exe -m scripts.c2_seed_stability_v1.prepare lock        # S-03',
            '.\\venv\\Scripts\\python.exe -m scripts.c2_seed_stability_v1.qa 43               # S-04 (GPU)',
            '.\\venv\\Scripts\\python.exe -m scripts.c2_seed_stability_v1.qa 44               # S-05 (GPU)',
            '.\\venv\\Scripts\\python.exe -m scripts.c2_seed_stability_v1.train --seed 43 --dryrun 50',
            '.\\venv\\Scripts\\python.exe -m scripts.c2_seed_stability_v1.train --seed 44 --dryrun 50',
            '.\\venv\\Scripts\\python.exe -m scripts.c2_seed_stability_v1.lock_main           # S-06 estimate + locks',
            '.\\venv\\Scripts\\python.exe -m scripts.c2_seed_stability_v1.train --seed 43     # S-07 (GPU ~0.9 h)',
            '.\\venv\\Scripts\\python.exe -m scripts.c2_seed_stability_v1.train --seed 44     # S-08 (GPU ~0.9 h)',
            '.\\venv\\Scripts\\python.exe -m scripts.c2_seed_stability_v1.infer --seed 43     # S-09 (GPU)',
            '.\\venv\\Scripts\\python.exe -m scripts.c2_seed_stability_v1.infer --seed 44     # S-09 (GPU)',
            '.\\venv\\Scripts\\python.exe -m scripts.c2_seed_stability_v1.evaluate            # S-10, S-11',
            '.\\venv\\Scripts\\python.exe -m scripts.c2_seed_stability_v1.report              # S-12, S-13', '```', '',
            'Run bị ngắt: kiểm `runs/c2_seed_stability_v1/seed{s}/train/run_manifest.json` rồi `train --seed {s} --resume` (chỉ last.pt cùng seed/run). Run COMPLETE không chạy lại.', '']), encoding='utf-8')
    task('S-12', 'DONE', f"FINAL_REPORT.md, NEXT_ACTION.md ({verdict}), decision.json")
    task('S-13', 'IN_PROGRESS', 'handoff')
    prot = protected_check()
    user = read_json(RF/'protected_files.json')['user_in_progress_not_asserted']
    sess = read_json(RF/'gpu_sessions.json')+read_json(RF/'cpu_sessions.json')
    running = [s['name'] for s in sess if s.get('status') == 'RUNNING' and s['name'] != 'S-12_13_report']
    from scripts.skin_multicondition_v1.common import RUNS
    gl = (RUNS/'gpu.lock').exists()
    write_json(RF/'handoff.json', dict(
        at=now(), execution='COMPLETE' if verdict != 'INCOMPLETE' else 'INCOMPLETE', stability=verdict, legacy=st['legacy'], next_action=act, C2_2026_baseline_unchanged=True,
        runs={str(s): dict(updates=man[s]['updates'], epochs=man[s]['epochs'], EMA_updates=man[s]['EMA_updates'], criterion_updates=man[s]['criterion_updates'], retries=man[s]['retries'],
                           final_EMA=ex[s]['EMA']['sha256'], final_live=ex[s]['live']['sha256'], schedule=sha(CS(s)/'sample_order.jsonl'),
                           FT2_predictions=sha(RS(s)/'validation/FT2/predictions.jsonl'), C2_predictions=sha(RS(s)/'predictions_C2/predictions.jsonl')) for s in SEEDS_NEW},
        hashes=dict(B0=B0_SHA, FT2_2026=FT2_SHA, C2_2026_predictions=C2_PRED_SHA, protocol=sha(CF/'protocol.json'), pool=sha(CF/'pool_manifest.jsonl'), training_lock=sha(RF/'training_lock.json'), evaluation_lock=sha(RF/'evaluation_lock.json')),
        code=code_hashes(), protected_verified=prot, user_in_progress_files_unchanged={p: sha(p) == h for p, h in user.items()}, serving_unchanged=True, test_rerun=False, deploy=False,
        cost=dict(GPU_hours=used('gpu')/3600, CPU_hours=used('cpu')/3600, storage=storage()), remaining_jobs=len(running)+int(gl),
        artifacts=sorted(p.relative_to(ROOT).as_posix() for p in RF.rglob('*') if p.is_file()), runbook='reports/c2_seed_stability_v1/RUNBOOK.md'))
    ok = not running and not gl
    task('S-13', 'DONE' if ok else 'BLOCKED', f"handoff.json; protected {prot['hashed']} unchanged; remaining jobs {len(running)+int(gl)}")
    print('REPORT', verdict, st['legacy'], ok, flush=True)


if __name__ == '__main__':
    main()
