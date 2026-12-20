"""Close D2 only after both1000-update runs and direct error-panel review."""
from .common import *
def main():
 review=read_json(RD/'visual_review.json');assert review['status']=='REVIEWED'
 decision=read_json(RD/'decision.json');assert all(read_json(UD/a/'run_manifest.json')['actual_optimizer_updates']==1000 for a in ['A','B'])
 if review.get('clear_FP_tradeoff') and decision['outcome']=='CROP_SIGNAL_IN_SELECTED_TRAIN_SET':
  decision.update(outcome='CONTEXT_TRADEOFF',evidence_quality='TRADEOFF_REQUIRES_FULL_CONTEXT_PILOT')
 decision.update(manual_error_review='REVIEWED',visual_review_sha256=sha(RD/'visual_review.json'));write_json(RD/'decision.json',decision)
 lines=['','Các phép đo bổ sung trên toàn nhãn của từng view (threshold0,10):','','| Arm | Step | View | GT | TP | FP | FN | Precision | Recall | FP/crop | AP50 | AP50–95 |','|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
 for step in [0,400,1000]:
  for arm in ['A','B']:
   for view in ['live','EMA']:
    r=read_json(UD/arm/f'step_{step:04}'/view/'metrics.json');m=r['points']['0.1'];lines.append(f"| {arm} | {step} | {view} | {m['GT']} | {m['TP']} | {m['FP']} | {m['FN']} | {m['precision']:.4f} | {m['recall']:.4f} | {m['FP_per_crop']:.3f} | {r['AP50']:.4f} | {r['AP500']:.4f} |")
 lines+=['','Đã xem trực tiếp panel lỗi/transition cố định. Nhận xét và giới hạn trong visual_review.json. GT đỏ, prediction xanh ở threshold0,10; không tự sửa loại tổn thương hoặc nhãn thiếu từ quan sát này.','',f"Tổng chi phí D2 sau verification: GPU {used('gpu')/3600:.4f}/3 giờ; CPU {used('cpu')/3600:.4f}/2 giờ; artifact{storage()['total_D2_GiB']:.3f}/5GiB. Overflow skip A/B: {read_json(UD/'A/run_manifest.json')['skipped_steps']}/{read_json(UD/'B/run_manifest.json')['skipped_steps']}. Native loss parity đã khớp; BN buffers khôi phục sau phép kiểm; native criterion update20 lần mỗi run. Không dừng sớm theo điểm, không chọn mốc riêng cho mỗi nhánh."]
 p=RD/'FINAL_REPORT.md';text=p.read_text(encoding='utf8').replace('review trực tiếp còn chờ trước chốt handoff','đã review trực tiếp trước chốt handoff');p.write_text(text+'\n'.join(lines)+'\n',encoding='utf8')
 protected=protected_check();task(8,'DONE','paired_results/class_results/error_breakdown/curves/bootstrap; fixed error panel directly reviewed');task(9,'DONE','FINAL_REPORT; NEXT_ACTION; RUNBOOK; handoff COMPLETE_DIAGNOSTIC_ROUND')
 hashes={str(p):sha(p) for p in [CD/'protocol.json',CD/'pair_order.json',RD/'paired_manifest.json',UD/'paired_tensors_uint8.pt',RD/'training_lock.json']}
 write_json(RD/'handoff.json',dict(at=now(),status='COMPLETE_DIAGNOSTIC_ROUND',evidence_quality=decision['evidence_quality'],decision=decision,paired_training_complete=True,actual_optimizer_updates=dict(A=1000,B=1000),hashes=hashes,protected_files_verified=protected,final_report_sha256=sha(RD/'FINAL_REPORT.md'),GPU_hours=used('gpu')/3600,CPU_hours=used('cpu')/3600,storage=storage(),active_serving_changed=False,V5_started=False))
 write_json(RD/'continuation_state.json',dict(at=now(),status='COMPLETE',outcome=decision['outcome']));write_json(RD/'queue_state.json',dict(at=now(),status='COMPLETE',outcome=decision['outcome']))
 print('D2 COMPLETE',decision['outcome'],flush=True)
if __name__=='__main__':main()
