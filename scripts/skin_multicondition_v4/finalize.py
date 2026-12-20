"""Honest final artifact and preserved-source verification."""
from .common import *

def main():
    selection=read_json(REPORT/'selection.json');protected=protected_check();stats=storage(0);pilot=read_json(REPORT/'pilot.json')
    rows=[]
    for p in sorted(RUNS.glob('*/run_manifest.json')):
        m=read_json(p);rows.append({k:m.get(k) for k in ['arm','seed','mode','status','epochs','optimizer_steps','microbatch','session_seconds','peak_reserved_GiB']})
    write_csv(REPORT/'runs.csv',rows,list(rows[0]))
    board=list(csv.DictReader((REPORT/'task_board.csv').open(encoding='utf8')))
    assert all(r['status'] in ['DONE','SKIPPED_WITH_REASON'] for r in board[:15]),'Cannot declare complete with outstanding tasks'
    compare=list(csv.DictReader((REPORT/'comparison.csv').open(encoding='utf8')))
    lines=['# Kết quả V4','',f"Kết luận: **{selection['quality_outcome']}**. Model được giữ/đề xuất: **{selection['selected_arm']}**. Active serving chưa thay đổi.",'',
        'R0/R1 khởi tạo toàn bộ B0 tám lớp, cùng190 ảnh train và lịch190full+190tile/epoch,30 epoch cố định,1.425 optimizer step. R1 chỉ thêm ROI feature KD tại GT nodule/sẹo được B0 nhận đúng. Teacher frozen không nằm trong model triển khai.','',
        '| Nhánh | Recall | Small recall | Precision | FP/ảnh | AP500 | Epoch chọn | Đạt gate |','|---|---:|---:|---:|---:|---:|---:|---|']
    for r in compare:lines.append(f"| {r['model']} | {float(r['recall']):.5f} | {float(r['small_recall']):.5f} | {float(r['precision']):.5f} | {float(r['FP_per_image']):.3f} | {float(r['AP500']):.5f} | {r['epoch']} | {r['eligible']} |")
    lines+=['',f"Seed xác nhận: {selection['confirmation_seeds']}. Lợi ích KD ổn định: {selection['stable_KD_benefit']}. Crossfit: {selection['crossfit_status']}.",'',
        'Chi tiết: comparison.csv, per_class.csv, error_analysis.md, seed_confirmation.csv, KD_value.json, paired_bootstrap.json, selection.json. Giữ toàn bộ kết quả R0/R1 và mười mốc đánh giá mỗi full run. Best diagnostic không phải ứng viên cải thiện.',
        '',f"Pilot microbatch{pilot['microbatch']}; teacher+student đã kiểm tra VRAM. Resume thật khớp weights/EMA trong dung sai khóa; lưu optimizer/scheduler/scaler/native criterion/RNG/vị trí mẫu/gradient tích lũy/KD ramp. AMP scale ban đầu1024 dùng chung sau khi chứng minh scale65536 tràn ngay cả R0, trước pilot; xem technical_addendum.json.",
        '',f"Tài nguyên: {budget_used()/3600:.3f}/12 GPU-giờ; artifact mới {stats['new_GiB']:.3f}/12 GiB; ổ trống {stats['free_GiB']:.2f} GiB. Đã kiểm tra hash {protected} file nguồn được bảo vệ.",
        '', 'Giới hạn:40 ảnh validation đã dùng nhiều lần để chọn checkpoint và ngưỡng;8 nhóm suy đoán, không phải bệnh nhân đã xác minh;32 nodule GT. Bootstrap/crossfit chỉ đánh giá độ nhạy có điều kiện, không xóa selection bias. Không dùng test lịch sử để tuning, không có cohort selfie độc lập hoặc kết luận hiệu quả lâm sàng.',
        '', 'C0/A1 chỉ tham khảo vì có warmup một lớp. Kết luận cũ V2/V3/V3.1 được bảo toàn. Không thêm dữ liệu, classifier, sampler ưu tiên, pseudo-label hoặc recipe mới.']
    (REPORT/'FINAL_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    (REPORT/'MODEL_CARD.md').write_text('\n\n'.join(['# V4 model card',f"Research outcome: {selection['quality_outcome']}; selected {selection['selected_arm']}; one YOLO26s detector and eight unchanged labels.",'Training:190 original ACNE-DET parents, virtual1920 crops, full initialization from B0. Frozen B0 teacher exists only during R1 training. No classifier or inference teacher. Checkpoints/thresholds selected on development validation; no independent clinical or selfie claim.','Scores are uncalibrated. No detection does not imply healthy skin. Original license/provenance and data limitations remain. Active serving unchanged.','Source hashes, data schedule, exact native loss, seed runs, uncertainty and conditional omissions are in FINAL_REPORT.md, protocol.json, task_board.csv and selection.json.'])+'\n',encoding='utf8')
    (REPORT/'NEXT_STEPS.md').write_text('# Sau V4\n\n'+('Ứng viên chỉ đạt mức nghiên cứu. Xem runtime/API/latency trước quyết định triển khai riêng; active serving chưa thay.\n' if selection['candidate_arm'] else 'Giữ B0. V4 không tự mở thêm recipe hoặc hạ gate. Xem lớp và GT bị mất/thêm trong error_analysis.md để lập kế hoạch tiếp theo.\n')+'\nMuốn kết luận tổng quát cần dữ liệu đánh giá độc lập và xác minh nhãn/nhóm; không diễn giải crossfit ngưỡng như OOF weights độc lập.\n',encoding='utf8')
    task(15,'DONE','FINAL_REPORT.md; MODEL_CARD.md; RUNBOOK.md; NEXT_STEPS.md; handoff.json')
    write_json(REPORT/'handoff.json',dict(at=now(),status='COMPLETE_RESEARCH_ROUND',quality_outcome=selection['quality_outcome'],candidate_arm=selection['candidate_arm'],active_serving_changed=False,protected_files_verified=protected,GPU_hours=budget_used()/3600,storage=stats,protocol_sha256=sha(CONFIG/'protocol.json'),final_report_sha256=sha(REPORT/'FINAL_REPORT.md')))
    print('V4 FINAL',selection['quality_outcome'],flush=True)

if __name__=='__main__':main()
