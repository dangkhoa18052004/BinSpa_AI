from collections import Counter
import numpy as np
from .common import *

def main():
    with session('cpu','final_result_report_and_preservation'):
        verification=read_json(RD/'run_verification.json');assert verification['status']=='PASS'
        decision=read_json(RD/'decision.json');cfg=read_json(CD/'protocol.json');thresholds=read_json(RD/'threshold_results.json')
        count=protected_check();rows=list(csv.DictReader((RD/'comparison.csv').open(encoding='utf8')));per=list(csv.DictReader((RD/'per_class.csv').open(encoding='utf8')))
        ap_rows=[]
        for n in ['B0','control','candidate']:
            m=read_json(RD/'validation'/n/'metrics.json')
            for label,values in m['AP_per_class'].items():ap_rows.append(dict(model=n,label=label,AP50=values['AP50'],AP500=values['AP50_95']))
        write_csv(RD/'per_class_AP.csv',ap_rows,list(ap_rows[0]))
        epoch_rows=[]
        for n in ['control','candidate']:
            trace=read_jsonl(UD/n/'loss_trace.jsonl')
            for epoch in range(1,21):
                rr=[r for r in trace if r['epoch']==epoch];grad=np.array([r['gradient_norm'] for r in rr]);epoch_rows.append(dict(model=n,epoch=epoch,updates=len(rr),mean_loss=float(np.mean([r['loss'] for r in rr])),mean_preclip_gradient=float(grad.mean()),fraction_preclip_gt10=float((grad>10).mean()),AMP_skips=max(r['skips'] for r in rr)))
        write_csv(RD/'training_epochs.csv',epoch_rows,list(epoch_rows[0]))
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
        for n in ['control','candidate']:
            rr=[r for r in epoch_rows if r['model']==n];ax[0].plot([r['epoch'] for r in rr],[r['mean_loss'] for r in rr],label=n);ax[1].plot([r['epoch'] for r in rr],[r['mean_preclip_gradient'] for r in rr],label=n)
        for a,title in zip(ax,['Native training loss per input','Mean preclip gradient norm']):a.set_title(title);a.set_xlabel('Completed epochs');a.legend();a.grid(alpha=.2)
        fig.savefig(RD/'training_curves.png',dpi=160);plt.close(fig)
        lines=['# Pilot toàn train: LR0,001 so LR0,0001','',f"**{decision['outcome']}**. Hai nhánh đã hoàn thành đúng20 epoch từ B0 fresh; kết quả chính là live checkpoint cuối22.360 update, không chọn best theo validation. Model đang dùng và mọi báo cáo cũ giữ nguyên; không deploy hoặc dùng test.",
            '',f"Nhánh đạt toàn bộ gate full-val, held-group và so B0-new: **{', '.join(decision['qualifying_arms']) or 'không có'}**. Đây là pilot một seed trên development validation đã dùng nhiều lần, không là xác nhận độc lập hoặc bằng chứng lâm sàng.",
            '', '## Thiết kế, dữ liệu và kiểm tra trước training', '',
            '190 ảnh train,20.814 annotation,40 ảnh validation; split/source/labels nguyên trạng. Context A190 full+928 tile1920 bảo đảm đủ mọi source GT. Mỗi context đi cùng một crop B768 an toàn cùng source, không dùng prediction chọn crop.1.118 pair/epoch,2.199 tensor view duy nhất; mỗi nhánh44.720 input/22.360 successful update trong20 epoch, A:B1:1 mỗi batch. Nhãn giao crop được giữ, không cho retained_fraction<0,5; tensor/source box roundtrip≤0,1px. Panel8 pair thực đã xem trước training.',
            '', 'A phủ toàn bộ143 nodule/56 parent,6.228 atrophic/189 parent và520 hypertrophic/110 parent. B chỉ phủ12 nodule/10 parent,998 atrophic/166 parent và80 hypertrophic/45 parent. Detail không đồng nghĩa cover mọi annotation ở độ phân giải cao; mức supervision giữa hai view không bằng nhau. Đây là giới hạn quan trọng khi diễn giải generalization từ D4. `class_exposure.csv`, `annotation_exposure.jsonl`, `parent_exposure.jsonl` giữ unique coverage và tổng exposure thực.',
            '', 'Cùng seed2026, mixed order và B0 SHA `fcf6a55130ff32db9ec92594f87f5eba4e6ced9725d7619e9b749add7c00709d`; chỉ LR0,001→0,0001. Native E2ELoss, AdamW1 group/betas0,9-0,999/eps1e-8/WD0, micro/effective batch2, AMP init1024/growth1.000.000, clip10. Criterion.update mỗi1.118 successful update. Không warmup/decay/augmentation/teacher/BN calibration. Không từ L1000, không LR thứ ba hoặc tăng epoch để cứu run. Initial states/first update và toàn bộ lịch input/GT của successful updates hai nhánh khớp. GradScaler thích ứng theo cùng policy; nếu có AMP retry, số input thử thực tế được báo riêng bên dưới.',
            '', 'Dry-run49 batch/nhánh gồm stress387 GT đạt, đỉnh3,055GiB; dự toán train hai nhánh1,714 giờ và dự phòng3,499 giờ. Ngân sách local riêng khóa12 GPUh/8 CPUh/32GiB, giữ15GiB disk; không thuê dịch vụ. Checkpoints full-state last mỗi100 update, lưu epoch5/10/15/20; exact resume state/order. Kế hoạch và source/input hashes khóa trước training trong `EXECUTION_PLAN.md`/`training_lock.json`.',
            '', '## B0 tái lập và inference chung', '',
            'Wrapper gắn trên **backend model thực sau setup/deepcopy**. Native prediction profile hiện hành: FP16/fused, one-to-one, input1280/rect, tile1920/overlap25%, cùng clipping/NMS0,70/remap ảnh gốc. Head nội bộ2.000, sau merge cap500 **trước threshold và chấm**, không cap500 riêng mỗi tile. Cache kiểm tra feature dtype/device/shape và anchors/strides layout. Native decoder/evaluator không đổi.',
            '', 'B0 corrected40 val tái lập exact historical top500 bbox/score/class và metrics: TP1.796,FP2.558,FN2.695,AP50:95@500=0,11379541560661177. Raw lịch sử có tới2.000 prediction/ảnh; comparator chấm dùng top500 như protocol cũ. Báo riêng B0_history, B0_corrected tại ngưỡng lịch sử và B0_new refit. Lỗi adapter ban đầu ở warmup do deepcopy đã được chặn/sửa trước training, không sửa guard D4 hoặc báo cáo cũ; `technical_history.json` giữ lịch sử.',
            '', '40 ảnh source gốc dùng full+grid không nhìn GT; cả control/candidate cùng profile và source. Chỉ đánh giá live cuối epoch20. Có lưu EMA cuối để truy nguyên nhưng không chọn kết quả theo EMA hoặc epoch sớm.',
            '', '## Kết quả tổng hợp', '',
            'Small recall dùng định nghĩa `<8px` của evaluator source. FP/ảnh tính trên40 ảnh gốc sau merge. AP50/AP500 là AP raw theo score-floor0,001/cap500 trước operating thresholds; AP500 = AP@[0,50:0,95], maxDets500.',
            '', '| Model | Scope | Recall | Small recall | Precision | FP/ảnh gốc | AP50 | AP500 | TP | FP | FN |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        def fmt(x,d=6):return 'N/A' if x in [None,'','None'] else f'{float(x):.{d}f}'
        for r in rows:lines.append(f"| {r['model']} | {r['scope']} | {fmt(r['recall'])} | {fmt(r['small_recall'])} | {fmt(r['precision'])} | {fmt(r['FP_per_image'])} | {fmt(r['AP50'])} | {fmt(r['AP500'])} | {r['TP']} | {r['FP']} | {r['FN']} |")
        lines+=['', 'B0_history/corrected giữ ngưỡng đã triển khai; B0_new/control/candidate dùng cùng phương pháp chọn lại ngưỡng. Full40 có selection optimism. Merged-held40 dùng8 lần fit trên35 ảnh/held5 ảnh theo fold nguồn, không dùng held scores/labels để fit; không chọn checkpoint theo các fold.',
            '', '## Từng lớp trên full40 tại ngưỡng refit', '', '| Model | Lớp | GT | Recall | Precision | TP | FP | FN |','|---|---|---:|---:|---:|---:|---:|---:|']
        for r in per:
            if r['scope']=='full40' and r['model'] in ['B0_new','control','candidate']:lines.append(f"| {r['model']} | {r['label']} | {r['GT']} | {fmt(r['recall'])} | {fmt(r['precision'])} | {r['TP']} | {r['FP']} | {r['FN']} |")
        lines+=['', 'Từng lớp merged-held cũng có trong `per_class.csv`; AP50 và AP50:95 từng lớp trong `per_class_AP.csv`. Không gộp nodule/sẹo với lớp khác để che suy giảm.',
            '', '## Gate và bất định', '',
            'Nguyên phương pháp V3.1/V4:65 score quantile fit-only + endpoints/maxF1, tối đa70 ngưỡng/lớp,6 starts/6 rounds, tối đa21.000 vector/problem; cùng Objective/lexicographic tie/ranking.3 model×(full+8 folds)=27 problems, không tìm tối ưu toàn cục. Unsupported protected calibration class làm kết quả không đủ điều kiện, không mượn held labels.',
            '', 'Gate so B0 deployed: recall+0,02,small+0,02,P+0,01,FP giảm5%; nodule/hypertrophic recall không giảm, atrophic giảm≤0,01, protected P giảm≤0,02, other recall giảm≤0,02; macro acne/F1/AP không giảm. So B0-new thêm recall+0,01, small/P/FP không kém và bảo vệ nodule/sẹo. Đòi cả full-val và merged-held. Không thay bằng gate7.3 trên49 pair train.',
            '', '| Nhánh | Full vs B0 | Full vs B0-new | Held vs B0 | Held vs B0-new | Toàn bộ |','|---|---|---|---|---|']
        for n,g in decision['gates'].items():lines.append(f"| {n} | {g['full_vs_deployed']['passes']} | {g['full_vs_B0_new']['passes']} | {g['held_vs_deployed']['passes']} | {g['held_vs_B0_new']['passes']} | {g['passes']} |")
        for n,g in decision['gates'].items():
            lines+=['',f"{n} — gate chưa đạt:"]
            for k in ['full_vs_deployed','full_vs_B0_new','held_vs_deployed','held_vs_B0_new']:lines.append(f"- {k}: {', '.join(g[k]['failed']) or 'không có'}.")
            if g['unsupported_protected']:lines.append('- Unsupported protected: '+str(g['unsupported_protected']))
        lines+=['', 'Bootstrap paired2.000 lần theo8 inferred source groups, seed2026, tính lại numerator/denominator; delta candidate-control và từng nhánh-B0_new nằm trong `paired_group_bootstrap.json`, có số replicate hợp lệ khi GT thiếu. Đây không phải resample box độc lập hay nhóm bệnh nhân xác minh; repeated validation và một seed giới hạn kết luận. `held_GT_transitions.csv` giữ gains/losses từng source GT.',
            '', '## Training và bảo toàn', '', '| Nhánh | Successful updates | Successful inputs A/B | Successful GT exposures | AMP skips | GPU session giây | VRAM peak GiB |','|---|---:|---|---:|---:|---:|---:|']
        for n,v in verification['runs'].items():
            lines.append(f"| {n} | {v['updates']} | {v['A_inputs']}/{v['B_inputs']} | {v['GT_exposures']} | {v['skipped_steps']} | {v['training_seconds']:.2f} | {v['peak_reserved_GiB']:.3f} |")
        lines+=['', '| Nhánh | Input attempts A/B, gồm retry | GT exposures thực, gồm retry |','|---|---|---:|']
        for n,v in verification['runs'].items():lines.append(f"| {n} | {v['attempted_A_inputs']}/{v['attempted_B_inputs']} | {v['actual_GT_exposures']} |")
        lines+=['', 'AMP retry là kết quả quan sát của cùng adaptive-scaler policy, không phải đổi LR hoặc bổ sung successful update/epoch. Retry forward cập nhật BN nên counter delta được kiểm tra bằng successful updates+skips. Chi tiết successful_step/indices/GT/scale trong run_verification.json; không gọi exposure thực bằng nhau nếu số retry khác. Estimand là tác dụng LR dưới native adaptive AMP, không phải đối chứng fixed-loss-scale tuyệt đối.',
            '', 'Metadata nguồn có34 inferred groups train và8 validation, không trùng nhóm. Đây là grouping suy ra, không phải patient identity được xác minh; annotation completeness/label trust là source-provided, chưa được đánh giá độc lập. source_group_audit.json giữ số liệu.']
        lines+=['', 'Preclip gradient>10 chỉ cho biết clipping hoạt động, không phải bằng chứng overflow hoặc LR quá cao. Loss giảm không đủ chứng minh validation tốt. `training_epochs.csv` và `training_curves.png` báo cả hai nhánh; components là native one-to-one box/cls/l1, total là weighted E2E nên không cộng chúng thành total.',
            '', f'Đã verify{count} artifact cũ cùng training/evaluation/cache/source/protocol hashes; B0/serving không thay đổi. Không thêm dataset, đổi split/model/loss/ratio, test tuning, paid service, commit/push hoặc deploy.',
            '', '## Bước tiếp theo', '']
        if decision['qualifying_arms']:
            action='Chỉ lập một bước xác nhận paired với hai seed bổ sung và protocol đã khóa, tập trung các nhánh đã qua gate; giữ final-budget checkpoint, inference và threshold methods, không thay B0/serving. Cần ngân sách và giao việc riêng trước khi chạy xác nhận; kết quả hiện là tín hiệu ban đầu trên development val.'
        else:
            action='Kết thúc pilot LR này và giữ B0. Chuyển sang audit dữ liệu/ontology/annotation coverage/duplicate-source groups và lệch train-val trên dữ liệu hiện có; chỉ flag nghi vấn chuyên môn, không tự relabel. Không thử LR thứ ba, thêm epoch/ratio/seed để cứu gate hoặc tạo thêm dataset trong vòng này.'
        lines.append(action);(RD/'NEXT_ACTION.md').write_text('# Một hướng tiếp theo\n\n'+action+'\n',encoding='utf8')
        (RD/'FINAL_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
        (RD/'RUNBOOK.md').write_text('''# Pilot CLI local thực tế

Tại E:\\Project\\BinSpa_AI, venv\\Scripts\\python.exe:
```powershell
.\\venv\\Scripts\\python.exe -m scripts.full_train_lr_pilot_v1.prepare
.\\venv\\Scripts\\python.exe -m scripts.full_train_lr_pilot_v1.data
.\\venv\\Scripts\\python.exe -m scripts.full_train_lr_pilot_v1.dryrun
.\\venv\\Scripts\\python.exe -m scripts.full_train_lr_pilot_v1.infer B0
.\\venv\\Scripts\\python.exe -m scripts.full_train_lr_pilot_v1.lock
.\\venv\\Scripts\\python.exe -m scripts.full_train_lr_pilot_v1.train control
.\\venv\\Scripts\\python.exe -m scripts.full_train_lr_pilot_v1.train candidate
.\\venv\\Scripts\\python.exe -m scripts.full_train_lr_pilot_v1.infer control
.\\venv\\Scripts\\python.exe -m scripts.full_train_lr_pilot_v1.infer candidate
.\\venv\\Scripts\\python.exe -m scripts.full_train_lr_pilot_v1.evaluate
.\\venv\\Scripts\\python.exe -m scripts.full_train_lr_pilot_v1.verify
.\\venv\\Scripts\\python.exe -m scripts.full_train_lr_pilot_v1.report
```
Queue đã thực hiện tuần tự phần còn lại sau control, có shared GPU lock/PID/creation time, chờ ứng dụng khác thay vì kill. Không chạy queue D2/D3/V4 cũ.

Nếu run bị ngắt, chỉ resume từ last.pt sau kiểm tra protocol/hash, ví dụ `python -m scripts.full_train_lr_pilot_v1.train control --resume`; optimizer/scaler/criterion/RNG/next order được khôi phục và trace ngoài checkpoint giữ riêng. Không chạy lại run COMPLETE, reset optimizer hoặc thay LR/epoch. Không chạy lại prepare/cache/dryrun vào thư mục hiện có; giữ artifact và tạo version riêng nếu cần một vòng khác được giao.

Kết quả chính: runs/full_train_lr_pilot_v1/{control,candidate}/final_live.pt tương ứng last epoch20; final_EMA.pt phụ lưu, không dùng để chọn checkpoint. Không candidate export vào serving. Báo cáo/thresholds đều dưới reports/full_train_lr_pilot_v1. Vẫn là nghiên cứu một seed, development val đã dùng nhiều lần.
''',encoding='utf8')
        task(9,'DONE','Final report, full/held/per-class/AP/gates/cost, preserved artifacts and one next action')
        decision.update(status='COMPLETE_PILOT_ROUND',at=now());write_json(RD/'decision.json',decision)
    cost=dict(at=now(),GPU_hours=used('gpu')/3600,CPU_hours=used('cpu')/3600,storage=storage(),limits=LIMITS,paid_services=False)
    write_json(RD/'cost.json',cost)
    with (RD/'FINAL_REPORT.md').open('a',encoding='utf8') as f:f.write(f"\n| Chi phí local thực tế | Đã dùng | Giới hạn |\n|---|---:|---:|\n| GPU compute sessions | {cost['GPU_hours']:.4f} giờ | 12 giờ |\n| CPU compute sessions | {cost['CPU_hours']:.4f} giờ | 8 giờ |\n| Artifact mới | {cost['storage']['new_GiB']:.3f} GiB | 32 GiB |\n| E còn trống | {cost['storage']['free_GiB']:.2f} GiB | Giữ≥15 GiB |\n\nCompute-session là elapsed duration, gồm dryrun/retry/inference, không cộng CPU time từng core. Thời gian chờ GPU nếu có ghi riêng. Không có dịch vụ trả phí; không còn job training pilot.\n")
    hashes={str(p):sha(p) for root in [Path(__file__).parent,CD] for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts};write_json(RD/'source_manifest.json',dict(at=now(),hashes=hashes))
    write_json(RD/'handoff.json',dict(at=now(),status='COMPLETE_PILOT_ROUND',outcome=decision['outcome'],qualifying_arms=decision['qualifying_arms'],training_complete=True,
        control_updates=cfg['updates_per_branch'],candidate_updates=cfg['updates_per_branch'],epochs=20,seed=2026,final_live_primary=True,val_images=40,test_used=False,old_reports_unchanged=True,
        protocol_sha256=sha(CD/'protocol.json'),final_report_sha256=sha(RD/'FINAL_REPORT.md'),run_verification_sha256=sha(RD/'run_verification.json'),source_manifest_sha256=sha(RD/'source_manifest.json'),cost=cost,
        protected_files_verified=count,active_serving_changed=False,paid_services=False,next_action=decision['next_action'],confirmation_started=False))
    print('PILOT REPORT COMPLETE',decision['outcome'],flush=True)

if __name__=='__main__':main()
