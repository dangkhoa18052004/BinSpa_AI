from .common import *

def main():
    assert not (RD/'training_lock.json').exists()
    with session('cpu','final_pretraining_plan_and_lock'):
        cfg=read_json(CD/'protocol.json');dry=read_json(RD/'dryrun.json');assert dry['status']=='PASS' and read_json(RD/'B0_reproduction.json')['status']=='PASS'
        tensors=read_json(RD/'tensor_manifest.json');assert tensors['status']=='PASS'
        assert read_json(RD/'visual_review.json')['status']=='REVIEWED'
        protected_check()
        paths=list(Path(__file__).parent.glob('*.py'))+[CD/'protocol.json',CD/'manifest.json',CD/'order.jsonl',UD/'tensors/metadata.pt',B0,DATA/'coco/train.json',DATA/'coco/val.json',ROOT/'reports/skin_multicondition_v3_1/fold_manifest.json']
        paths += [ROOT/p for p in ['scripts/optimization_stability_diagnostic/precision_v1/inference.py','scripts/skin_multicondition_v2/inference.py','scripts/skin_multicondition_v1/recall_recovery.py','scripts/skin_multicondition_v1/evaluation/evaluator.py','scripts/skin_multicondition_v4/cache.py','scripts/skin_multicondition_v4/objective.py','scripts/skin_multicondition_v4/gates.py','scripts/skin_multicondition_v4/search.py','scripts/skin_multicondition_v4/data.py','scripts/skin_multicondition_v4/engine.py','configs/skin_multicondition_v3_1/protocol.json','configs/skin_multicondition_v4/protocol.json']]
        hashes={str(p):sha(p) for p in paths};hashes.update(tensors['cache_hashes'])
        for r in read_json(CD/'manifest.json')['views']:hashes[r['source']]=r['source_sha256']
        write_json(RD/'training_lock.json',dict(at=now(),protocol_sha256=sha(CD/'protocol.json'),hashes=hashes,before_training=True,checkpoint_selection='final20 epoch LIVE only',arms=['control','candidate'],LR_only=True,paid_services=False))
        plan=f'''# Kế hoạch thực thi pilot toàn train LR — đã khóa trước training

Một agent xuyên suốt, tài nguyên local, không thuê dịch vụ. User đã giao lập kế hoạch và chạy đến báo cáo kết quả. Giữ mọi báo cáo/model/dữ liệu/serving cũ, không dùng test, không deploy.

1. Dataset: đúng190 train/40 validation, split giữ nguyên; source train20.814 GT. Context A gồm190 full +928 tile1920 từ pool train hiện hành; B là crop768 an toàn cùng source và nằm trong A, không dùng score model. Không bỏ context tile hoặc parent nào. Các candidate detail theo rule manifest đã khóa; giữ tất cả nhãn giao crop, không cho retained_fraction<0,5. Có2.199 view duy nhất và1.118 pair.
2. Hai nhánh cùng B0 SHA `{sha(B0)}`, native8 lớp/E2ELoss; control0,001/candidate0,0001. Không từ L1000; không teacher/KD/BN calibration hoặc augment. AdamW một group, betas0,9/0,999, eps1e-8, WD0; micro/effective batch2, AMP1024/growth1.000.000/clip10. Seed2026; cùng mixed order, một A+một B mỗi update, mỗi view theo pair xuất hiện đúng một lần/epoch.
3. Chính xác1.118 update/epoch ×20 = **22.360 update và44.720 input/nhánh**, tổng44.720 update/89.440 input. Criterion.update sau mỗi1.118 successful update,20 lần. Không warmup/decay/LR thứ ba/tăng epoch. Nodule A phủ143/143 GT trên56 parent; B chỉ12/143 trên10 parent, được ghi như giới hạn view/exposure chứ không giả là cân bằng supervision.
4. Tensor/geometry QA và panel đã xem trực tiếp. Cache mmap RGB uint8, float()/255; không sao ảnh nguồn hoặc giữ toàn bộ tensor trong RAM. Dryrun49 batch/nhánh, gồm worst387 GT, VRAM đỉnh3,055GiB,0 AMP skip, initial B0/native loss parity PASS. Dự toán training hai nhánh{dry['projected_training_seconds']/3600:.3f} giờ; dự phòng1,75×+30phút = {dry['projected_with_reserve_seconds']/3600:.3f} giờ. Giới hạn pilot riêng12 GPUh/8 CPUh/32GiB mới, chừa15GiB; checkpoint dự kiến2GiB ngoài cache10,066GiB. Không xin thêm cloud.
5. Wrapper gắn sau khi predictor setup tạo bản sao backend, trên đúng model forward. Native predictor FP16/fused, rect letterbox/input1280; one-to-one, tile1920 overlap25%, internal head cap2.000; sau merge cap500 trước threshold. Cùng profile cho mọi model. B0 corrected40 val tái lập **exact** historical cap500 predictions, counts và AP. Raw lịch sử có cap2.000 được lưu riêng, không so lẫn với top500 dùng chấm.
6. Checkpoint atomic last mỗi100 update/cuối epoch; giữ epoch5/10/15/20, đầy đủ live/EMA/optimizer/scaler/criterion/RNG/order. Kết quả chính **live cuối epoch20**, EMA chỉ bản phụ lưu; không dùng validation để chọn checkpoint. Dừng nonfinite, mismatch,5 overflow liên tiếp hoặc hết resource; lưu trạng thái, không thay tiêu chí. Resume đúng state/order; giữ trace ngoài checkpoint riêng nếu có.
7. Sau hai nhánh, infer cùng40 ảnh val không nhìn GT chọn crop; cùng frozen evaluator. B0-history, B0-corrected tại ngưỡng lịch sử và B0-new chọn lại ngưỡng tách riêng. Control/candidate chọn ngưỡng bằng cùng V3.1/V4 search: fit-only65 quantile/endpoints/maxF1, ≤70 ngưỡng/lớp,6 starts/6 rounds, ≤21.000 vector/problem, Objective/tie nguyên gốc. Chạy full +8 held-group/model cho3 model,27 problems; không mượn held scores/labels, unsupported class dùng0,25 và báo rõ. Gate sản phẩm dùng source `gates/compare_new_weights` nguyên vẹn, full và held merged; không thay bằng gate D4 trên train.
8. Report recall, small recall<8px theo evaluator source, precision, FP/ảnh gốc sau merge, AP50/AP50:95 cap500, từng lớp và protected groups; parent/group gains/losses, source/exposure/latency/VRAM/cost/limits. Full-val và held-group đều so B0 deployed; thêm comparison B0-new để tách lợi ích chọn lại ngưỡng. Không gọi repeated development val là bệnh nhân độc lập.
9. Bàn giao FINAL_REPORT.md, comparison/per_class/gates, checkpoint/traces/locks, RUNBOOK và handoff. Nếu đạt, chỉ đề xuất xác nhận tiếp theo; không thay model hiện dùng. Không tự mở thêm nhánh/seed/model hoặc deploy.

Lịch, manifest, tensor, B0, evaluator, wrapper và mã training được hash trong training_lock.json. Kế hoạch này do user hiện tại cho phép, thay trạng thái thiết kế chưa thực thi của PILOT_DESIGN cũ mà không sửa file cũ.
'''
        (RD/'EXECUTION_PLAN.md').write_text(plan,encoding='utf8')
        task(3,'DONE','Execution plan, exact resource/exposure/protocol/source locks frozen before both full runs')
    print('TRAINING AUTHORIZED AND LOCKED',flush=True)

if __name__=='__main__':main()
