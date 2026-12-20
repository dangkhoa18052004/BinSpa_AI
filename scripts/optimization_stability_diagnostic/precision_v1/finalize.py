"""Finalize this authorized continuation without touching the previous D4 handoff."""
from .common import *
from .analyze import GROUPS

def collect_tables():
    per_class=[];protected=[]
    folders=list((RD/'baseline/native').glob('*'))+list((RD/'baseline/canvas').glob('*'))+list((RD/'native').glob('*'))+list((RD/'canvas').glob('*'))+list((RD/'L_canvas/step_1000').glob('*'))
    folders += [UD/'L/step_1000'/a/'live' for a in ['A','B']]
    for folder in folders:
        if not (folder/'metrics.json').exists():continue
        m=read_json(folder/'metrics.json')
        for th,p in m['points'].items():
            for c in p['per_class']:
                r=dict(source=str(folder/'metrics.json'),threshold=th,**c);per_class.append(r)
                if th=='0.1' and c['label'] in ['nodule','atrophic_scar','hypertrophic_scar']:protected.append(r)
    write_csv(RD/'per_class.csv',per_class,list(per_class[0]));write_csv(RD/'protected_precision.csv',protected,list(protected[0]))
    exposures=list(csv.DictReader((OLD_RD/'exposure_comparison.csv').open(encoding='utf8')))
    verify=read_json(RD/'run_verification.json')
    exposures.append(dict(model='L',inputs=2000,GT_exposures=verify['GT_exposures'],nodule_one2one_positive_assignments=verify['nodule_one2one_positive_assignments'],AMP_skips=verify['skipped_steps']))
    write_csv(RD/'exposure_comparison.csv',exposures,list(exposures[0]))
    return exposures

def write_report(decision,verification,exposures,count):
    comparison=list(csv.DictReader((RD/'comparison.csv').open(encoding='utf8')))
    stability=read_json(RD/'stability.json')['models'];bn=read_json(RD/'pre_L_decision.json')
    b=read_json(RD/'baseline/canvas/M1000_AplusB/metrics.json');l=read_json(RD/'L_canvas/step_1000/L1000_AplusB/metrics.json')
    p=b['points']['0.1'];q=l['points']['0.1'];panel=read_json(RD/'panel_manifest.json')
    lines=['# D4 precision_v1 — hoàn tất sửa inference và đối chứng BN/L','',
        '**COMPLETE_DIAGNOSTIC_ROUND / LR_SIGNAL.** Lỗi runtime decode cache đã được sửa bằng wrapper riêng và baseline hiệu chỉnh đã PASS trước thí nghiệm. BN không đạt `BN_SIGNAL_USEFUL`; đã chạy đúng một L từ B0 với LR0,0001, đủ1.000 update và0 AMP skip. L đạt `LR_STABILITY_SIGNAL`, `LR_QUALITY_SIGNAL` và gate7.3 trên tập chẩn đoán. Kết quả chỉ cho phép lập thiết kế pilot; chưa chạy pilot/V5 hoặc đổi B0/serving.',
        '', '## Sửa lỗi và bảo toàn đối chứng', '',
        'Wrapper tạm trên instance kiểm tra toàn bộ feature shapes/dtype/device cùng anchors/strides layout/dtype/device ở đúng lúc decode. Cache không hợp lệ được vô hiệu hóa để native decoder tự tạo lại. Model/input FP32, inference AMP feature/cache FP16; BN calibration vẫn FP32. Không sửa package, forward/loss gốc hoặc evaluator/postprocess. Wrapper được tháo sau mỗi phép infer, không lưu vào model/serving.',
        '', 'B0 hai view, own-view A/B và M đủ98 tensor khớp historical FP16 đến sai khác0; roundtrip A/B/M98 tensor/model exact; M8 pair thuận/đảo exact; các phép làm hỏng cache dtype/device/layout và thay feature batch shape đều PASS. Hai ô cross-view A→B/B→A được tái lập thống nhất FP16, canvas A/B chấm lại; canvas M/B0 khớp metric/GT/target matching cũ. Baseline khóa hash trước BN/L. Xem `baseline_manifest.json` và `BASELINE_CORRECTION_REPORT.md`.',
        '', 'Báo cáo D4 cũ vẫn mang trạng thái TECHNICAL_FAILURE đúng với lần thực hiện trước, không bị ghi đè thành thành công. Revision này là phần tiếp tục được người dùng giao rõ. Các file D2/D3, weights, dữ liệu, evaluator và protocol cũ được bảo toàn.',
        '', '## So sánh đầy đủ', '',
        'Counts canonical tiny/100, nodule/20, atrophic/152, hypertrophic/29. Threshold0,10; FP/unit là native crop hoặc canvas, chưa phải ảnh gốc triển khai. Bảng dùng baseline đã thống nhất precision.',
        '', '| Model | Biến thể | View | Tiny | Nodule | Atrophic | Hypertrophic | P | FP/unit | AP50 | AP500 |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in comparison:
        lines.append(f"| {r['model']} | {r['variant']} | {r['view']} | {r['tiny_TP']} | {r['nodule_TP']} | {r['atrophic_scar_TP']} | {r['hypertrophic_scar_TP']} | {float(r['precision']):.6f} | {float(r['FP_per_unit']):.6f} | {float(r['AP50']):.8f} | {float(r['AP500']):.8f} |")
    lines+=['', 'Metric0,05/0,10/0,25 và per-class, gồm precision nodule/sẹo, nằm trong các metrics.json cùng `per_class.csv`/`protected_precision.csv`. Cap/floor, all-label matching trước subset, source-coordinate remap, NMS0,70, tie A-before-B và cap500 trước threshold giữ nguyên.',
        '', '## BN: có thay đổi, chưa đạt gate hữu ích', '',
        'Mỗi A/B/M được hiệu chỉnh đúng49 batch `[A_i,B_i]`, reset running stats, momentum=None, no_grad FP32; chỉ114 BN train, head và module khác eval. Learned parameters/BN affine giữ nguyên; chỉ BN running buffers được đổi; counters đều49; momentum khôi phục. Checkpoint gốc bất biến. Không hiệu chỉnh BN cho L.',
        '', f"M_BN native mean AP50 tăng {bn['native_mean_AP50_gain']:.8f}, chưa tới0,05; nodule A+B tăng12→13, chưa tới+4. Tiny82→88, atrophic144→147 nhưng hypertrophic26→25; P {bn['precision_original']:.6f}→{bn['precision_BN']:.6f}, FP/canvas {bn['FP_original']:.6f}→{bn['FP_BN']:.6f}. Gate usefulness không đạt, nên RUN_L đúng bảng5.3. Không thử recipe BN thứ hai hoặc kết hợp L+BN.",
        '', 'B1000_BN A+B tăng nodule11→14 nhưng vẫn cross-view collapse ở native A; A1000_BN A+B giảm FP song giảm tiny. Đây là độ nhạy với running statistics trong recipe đã khóa, không chứng minh BN là nguyên nhân duy nhất hoặc giải pháp deployment.',
        '', '## L: đối chứng LR và mức ổn định', '',
        'L khởi tạo B0 fresh; AdamW một group như M, betas0,9/0,999, eps1e-8, weight_decay0, micro/effective batch2; seed2026 và mixed_order D3 từng input giữ nguyên. Chỉ LR0,001→0,0001. Native20 epoch quy ước/criterion.update mỗi50 update, AMP scale1024/growth1.000.000/clip10, không augmentation/warmup/decay. Raw predictions, native loss, initial learned state, BN restore và RNG M/L parity PASS; effective args và optimizer groups khớp historical M ngoài LR. `LR_control_diff.json` và patch chỉ rõ metadata/precision fix và thay thứ tự ghi trace trước atomic checkpoint; không giấu khác biệt thuật toán.',
        '', 'Actual L1000 update,1.000 A+1.000 B;21 mốc live mỗi view và EMA riêng0/400/1000. Checkpoint400/1000/last đủ optimizer/scaler/criterion/RNG. Không chọn best950, không tăng update. Mỗi BN live tăng counter đúng1.000, chứng minh không bị calibration/eval cập nhật ngoài training. Update đầu của L khớp historical M chính xác loss/gradient/assignments; checkpoint cuối live và EMA reload đều tái lập output98 tensor/view-model đến sai khác0.',
        '', '| Chỉ số ổn định | M | L |','|---|---:|---:|',
        f"| Collapse trong50/100/150/200 | {stability['M']['collapse_count']} ({stability['M']['collapse_steps']}) | {stability['L']['collapse_count']} |",
        f"| V: mean positive AP50 drops | {stability['M']['V']:.10f} | {stability['L']['V']:.10f} |",
        f"| a1000: mean native AP50 | {stability['M']['a1000']:.10f} | {stability['L']['a1000']:.10f} |",
        '', f"V_L/V_M={stability['L']['V']/stability['M']['V']:.6f}≤0,75; a1000 không giảm quá0,02; collapse không tăng. **LR_STABILITY_SIGNAL PASS.** Đường học đủ21 mốc trong `learning_curves.csv/png`. Gradient/clipping/loss components và assignments từng head/lớp trong `trajectory_summary.csv`/`assignment_windows.csv`; preclip>10 là clipping, không gọi là AMP overflow. D2 components vẫn MISSING trong audit cũ; không cộng one-to-one components để suy ra weighted E2E total.",
        '', f"L A+B đạt96 tiny,20 nodule,150 atrophic,29 hypertrophic; M là82/12/144/26. P tăng {p['precision']:.8f}→{q['precision']:.8f}; FP/canvas giảm {p['FP_per_canvas']:.8f}→{q['FP_per_canvas']:.8f} ({(1-q['FP_per_canvas']/p['FP_per_canvas'])*100:.2f}%); AP500 tăng {b['AP500']:.8f}→{l['AP500']:.8f}. **LR_QUALITY_SIGNAL PASS và gate7.3 PASS.**",
        '', 'L A-only vẫn chỉ80 tiny, FP/canvas5,163 so M4,102; A1000 A-only có precision0,987856 và FP0,530612 cao hơn/thấp hơn nhiều so L. Vì vậy không nói mọi policy đều tốt hơn. A+B dùng98 input thay49 và windows train chọn theo nhãn; chưa chứng minh hiệu quả grid/ảnh gốc không nhìn GT hoặc latency sản phẩm.',
        '', '## Exposure, chuyển trạng thái và review', '',
        '| Run | Inputs | GT-exposures | Positive nodule one-to-one | AMP skips |','|---|---:|---:|---:|---:|']
    for r in exposures:lines.append(f"| {r['model']} | {r['inputs']} | {r['GT_exposures']} | {r['nodule_one2one_positive_assignments']} | {r['AMP_skips']} |")
    lines+=['','A/B mỗi nhánh2.000 input một view; M/L đều1.000A+1.000B vàGT-exposures57.717 khớp từng update. Positive assignments là tổng lượt, không phải tổn thương độc lập; thay đổi assignments theo weights không phải tự đổi nhãn/lịch.',
        '', f"Primary L A+B có{panel['gains_total']} canonical TP gains và{panel['losses_total']} losses so M, tại15/38 parent nguồn. `paired_transitions.csv` giữ đủ663 target và `parent_distribution.csv` giữ numerator/denominator. Đã xem trực tiếp12 ca theo rule khóa trước kết quả L; không có ca loss trong toàn bảng để đưa vào panel. Đã xem đủ8 nodule M mất so A1000. Ghi nhận chỉ về box/score/matching, không relabel hoặc tái chẩn đoán chuyên môn. Manifest/review có hash. Các score distributions0/400/1000 và BN transitions báo riêng.",
        '', 'Một seed trên49 pair/38 parent train chọn có chủ đích; nhiều box cùng nguồn, không phải bệnh nhân độc lập. Cải thiện trong1.000 update không suy rộng rằng LR0,0001 luôn tối ưu. Không chạy bootstrap hoặc dùng CI để tuyên bố generalization. Val đã được dùng nhiều vòng trước, không gọi là kiểm định độc lập.',
        '', '## Quyết định cuối', '',
        '**Đúng một hướng tiếp theo: lập pilot toàn train có đối chứng từ B0 để kiểm tra recipe LR thấp hơn trên dữ liệu hiện có, giữ cùng inference và gate sản phẩm.** `PILOT_DESIGN.md` là thiết kế chưa thực thi. Không dùng L1000 đã học49 pair làm initialization/candidate; không V5, không thay serving. Các mốc7.3 chỉ cho phép lập thiết kế, không thay gate V3.1/V4.',
        '', f'Đã verify{count} file bảo vệ, tất cả input/protocol/training/baseline hashes. Giữ nguyên B0 SHA256 `fcf6a55130ff32db9ec92594f87f5eba4e6ced9725d7619e9b749add7c00709d`. Không retrain A/B/M, thêm dataset, infer val/test, nâng package, xóa dữ liệu, commit/push hoặc đổi serving.',
        '', 'Tổng ngân sách D4 tính cả lần dừng kỹ thuật trước và revision; số cuối ở bảng dưới và `cost.json`. Các compute-session là elapsed time, không cộng CPU time từng core. Chờ Riot Client ghi riêng, không tự tắt ứng dụng người dùng.']
    (RD/'FINAL_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')

def main():
    with session('cpu','final_report_protocol_preservation_and_handoff'):
        decision=read_json(RD/'decision.json');verification=read_json(RD/'run_verification.json')
        assert verification['status']=='PASS' and read_json(RD/'visual_review.json')['status']=='REVIEWED'
        assert decision['LR_STABILITY_SIGNAL'] and decision['LR_QUALITY_SIGNAL'] and decision['gate7_3']
        assert read_json(RD/'baseline_manifest.json')['status']=='PASS' and read_json(RD/'pre_L_decision.json')['decision']=='RUN_L'
        assert len(read_json(RD/'bn_manifest.json')['models'])==3
        cfg=read_json(CD/'protocol.json');lock=read_json(RD/'protocol_lock.json')
        assert sha(CD/'protocol.json')==lock['sha256'] and sha(CD/'bn_order.json')==lock['bn_order_sha256']
        for p,h in cfg['input_hashes'].items():assert sha(p)==h
        for p,h in cfg['evaluator_hashes'].items():assert sha(p)==h
        count=protected_check();exposures=collect_tables();write_report(decision,verification,exposures,count)
        task(7,'DONE','Single L1000 complete; exact order/exposure, zero skips, final live/EMA reload PASS')
        task(8,'DONE','All locked gates computed;12 transitions and8 M-lost nodule cases directly reviewed')
        task(9,'DONE','Final report, exact one next action and pilot design only; source preservation verified')
        write_json(RD/'technical_history.json',dict(at=now(),parent_handoff_sha256=sha(OLD_RD/'handoff.json'),
            resolution='Versioned precision wrapper; frozen old reports retained. Baseline acceptance passed before BN; BN gate then permitted the sole L run.',
            training_differences='LR only; precision correction shared with control evaluation; trace written before atomic checkpoint for crash consistency',
            unsupported_artifacts_invalidated=[],gates_changed=False,BN_passes=3,L_runs=1,L_updates=1000,
            verification_retry='First final reload attempt was rejected by shared lock because external Riot process PID12880 was active. No run failed and no training was repeated; retry after GPU became free passed.'))
        decision.update(at=now(),status='COMPLETE_DIAGNOSTIC_ROUND',visual_review_sha256=sha(RD/'visual_review.json'));write_json(RD/'decision.json',decision)
    adjustment=read_json(RD/'cost_adjustments.json')
    cost=dict(at=now(),GPU_hours_cumulative=used('gpu')/3600,CPU_hours_cumulative=(used('cpu')+adjustment['CPU_retry_seconds'])/3600,CPU_retry_adjustment_seconds=adjustment['CPU_retry_seconds'],
        previous_GPU_seconds=prior.used('gpu'),previous_CPU_seconds=prior.used('cpu'),storage=storage(),limits=dict(GPU_hours=3,CPU_hours=2,artifact_GiB=5,reserve_GiB=10),BN_passes=3,L_runs=1,L_updates=1000)
    assert cost['GPU_hours_cumulative']<3 and cost['CPU_hours_cumulative']<2
    write_json(RD/'cost.json',cost)
    with (RD/'FINAL_REPORT.md').open('a',encoding='utf8') as f:f.write(f"\n| Ngân sách D4 tích lũy | Đã dùng | Giới hạn |\n|---|---:|---:|\n| GPU compute sessions | {cost['GPU_hours_cumulative']:.6f} giờ | 3 giờ |\n| CPU compute sessions | {cost['CPU_hours_cumulative']:.6f} giờ | 2 giờ |\n| Artifact mới toàn D4 | {cost['storage']['new_GiB']:.6f} GiB | 5 GiB |\n| E còn trống | {cost['storage']['free_GiB']:.3f} GiB | Giữ ≥10 GiB |\n| BN passes | 3 | 3 |\n| L runs | 1 | 1 |\n\nKhông có job D4 đang chạy; pilot mới chỉ được lập thiết kế.\n")
    sources={str(p):sha(p) for root in [Path(__file__).parent,CD] for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    sources.update(cfg['evaluator_hashes']);write_json(RD/'source_manifest.json',dict(at=now(),hashes=sources))
    write_json(RD/'handoff.json',dict(at=now(),status='COMPLETE_DIAGNOSTIC_ROUND',outcome='LR_SIGNAL',revision='precision_v1',parent_status='TECHNICAL_FAILURE',parent_handoff_sha256=sha(OLD_RD/'handoff.json'),
        precision_bug_resolved=True,baseline_acceptance='PASS',BN_SIGNAL_USEFUL=False,pre_L_decision='RUN_L',LR_STABILITY_SIGNAL=True,LR_QUALITY_SIGNAL=True,gate7_3=True,
        BN_passes=3,L_runs=1,L_updates=1000,run_verification_sha256=sha(RD/'run_verification.json'),baseline_manifest_sha256=sha(RD/'baseline_manifest.json'),
        protocol_sha256=sha(CD/'protocol.json'),final_report_sha256=sha(RD/'FINAL_REPORT.md'),source_manifest_sha256=sha(RD/'source_manifest.json'),
        NEXT_ACTION='DESIGN_ONE_CONTROLLED_FULL_TRAIN_PILOT_ONLY',next_action_sha256=sha(RD/'NEXT_ACTION.md'),pilot_design_sha256=sha(RD/'PILOT_DESIGN.md'),
        cost=cost,protected_files_verified=count,active_serving_changed=False,V5_started=False,pilot_started=False,active_D4_job=False))
    print('D4 COMPLETE: LR_SIGNAL, gate7.3 PASS; PILOT DESIGN ONLY',flush=True)

if __name__=='__main__':main()
