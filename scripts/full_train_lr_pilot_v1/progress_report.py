from .common import *

def main():
    if (RD/'handoff.json').exists():
        h=read_json(RD/'handoff.json')
        text=f'''# Trạng thái pilot: đã hoàn tất

Cập nhật {now()} (giờ Việt Nam). Pipeline hoàn tất lúc {h['at']}.

**{h['status']} / {h['outcome']}**. Cả hai nhánh đủ20 epoch,22.360 update/nhánh; đã đánh giá40 ảnh validation và đầy đủ gates.

Báo cáo kết quả cuối: [FINAL_REPORT.md](FINAL_REPORT.md).
Bảng so sánh: [comparison.csv](comparison.csv); từng lớp: [per_class.csv](per_class.csv); AP từng lớp: [per_class_AP.csv](per_class_AP.csv).

Không nhánh nào đạt toàn bộ gate. Giữ B0/serving; không deploy, không thêm epoch hoặc LR.
Không còn job pilot đang chạy. Báo cáo tiến độ cũ không còn đại diện cho trạng thái hiện tại.
'''
        (RD/'PROGRESS_REPORT.md').write_text(text,encoding='utf8');print('FINAL REPORT ALREADY COMPLETE');return
    cfg=read_json(CD/'protocol.json');control=read_json(UD/'control/progress.json');candidate=read_json(UD/'candidate/progress.json');b=read_json(RD/'validation/B0/metrics.json');point=b['fixed_metrics']
    remaining=(candidate['target']-candidate['step'])*candidate['session_seconds']/candidate['step']/60
    lines=['# Báo cáo tiến độ pilot toàn train LR','',f'Cập nhật: {now()} (giờ Việt Nam).','',
        '**BÁO CÁO TIẾN ĐỘ — chưa phải kết quả pilot cuối.** Control đã train xong; candidate vẫn đang chạy. Chưa có số validation cuối của hai nhánh, nên chưa thể kết luận model nào đạt gate hoặc tốt hơn B0.',
        '', '| Hạng mục | Trạng thái |','|---|---|',
        '| Manifest train/split | Đủ190 ảnh,20.814 nhãn; split giữ nguyên |',
        '| Input mỗi epoch | 1.118 pair,2.236 input A/B1:1 |',
        '| Ngân sách mỗi nhánh | 20 epoch,22.360 successful update,44.720 successful input |',
        '| B0 khởi tạo | Cùng B0 fresh; không dùng L1000 |',
        '| Dry-run và tensor QA | PASS; stress387 GT, VRAM khoảng3,05GiB |',
        '| B0 corrected inference40 val | PASS, exact historical top500 output/metric |',
        f"| Control LR0,001 | {control['status']}; {control['step']}/{control['target']} update, {control['completed_epochs']}/20 epoch; {control['skips']} AMP skip |",
        f"| Candidate LR0,0001 | {candidate['status']}; {candidate['step']}/{candidate['target']} update, {candidate['completed_epochs']}/20 epoch; {candidate['skips']} AMP skip |",
        '| Initial state và first update hai nhánh | Khớp exact input/loss/gradient/assignment |',
        '| Validation cuối + threshold/gate | Chờ candidate đủ20 epoch |',
        '| B0/serving/báo cáo cũ | Giữ nguyên; không deploy |',
        '', f'Ước tính phần train candidate còn khoảng **{remaining:.0f} phút** theo tốc độ hiện tại; sau đó còn inference40 val/model, chọn ngưỡng cùng V3.1/V4 và kiểm tra/bàn giao. Đây là ước tính, có thể đổi nếu tài nguyên máy thay đổi.',
        '', '## Baseline B0 đã kiểm tra', '', '| Chỉ số | B0 corrected tại ngưỡng lịch sử |','|---|---:|',
        f"| Recall | {point['recall']:.6f} |",f"| Small recall | {point['small_recall']:.6f} |",f"| Precision | {point['precision']:.6f} |",f"| FP/ảnh gốc | {point['FP_per_image']:.6f} |",f"| AP50 | {b['AP50']:.6f} |",f"| AP50:95, cap500 | {b['AP500']:.6f} |",
        '', 'Các chỉ số trên không phải kết quả của control/candidate. B0_new refit được lưu riêng; không thay số lịch sử bằng số chọn lại ngưỡng.',
        '', '## Điểm cần ghi rõ', '',
        '- A phủ toàn bộ143 nodule/6.228 atrophic/520 hypertrophic; B detail chỉ phủ12/998/80 GT tương ứng. Hai nhánh dùng cùng manifest/exposure dự kiến; không giả là supervision A/B cân bằng.',
        '- Control có1 AMP overflow đã retry theo native policy, không đổi LR hoặc thêm successful update. Input/GT attempts thực tế được báo riêng gồm retry; dừng kỹ thuật nếu5 overflow liên tiếp.',
        '- Checkpoint live cuối ngân sách là kết quả chính; không chọn best theo validation hoặc tự tăng epoch. Development val40 ảnh đã dùng nhiều lần, không là xác nhận bệnh nhân độc lập.',
        '', '## Tài liệu và đầu ra', '',
        '- Kế hoạch thực thi đã khóa: `EXECUTION_PLAN.md`.',
        '- Coverage/exposure lớp: `class_exposure.csv`; manifest/order/protocol tại `configs/full_train_lr_pilot_v1/`.',
        '- Checkpoints/traces: `runs/full_train_lr_pilot_v1/{control,candidate}/`.',
        '- Báo cáo kết quả cuối sẽ là `FINAL_REPORT.md`, kèm `comparison.csv`, `per_class.csv`, `per_class_AP.csv`, gates full/held-group và kiểm tra hash. Chỉ tạo/kết luận sau khi toàn bộ chuỗi đánh giá hoàn tất.',
        '', 'Pipeline vẫn đang chạy tiếp; báo cáo tiến độ này không thay thế báo cáo kết quả cuối.']
    (RD/'PROGRESS_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8');print('PROGRESS REPORT EXPORTED',candidate['step'],'remaining_min',remaining)

if __name__=='__main__':main()
