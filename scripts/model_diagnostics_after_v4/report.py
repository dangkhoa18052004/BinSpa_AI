from .common import *

def compare():
 rows=[];flags=[]
 for name in ['B0','R0']:
  train=read_json(RD/'train_eval'/name/'metrics.json');val=read_json(RD/'val_reproduction.json')[name];tm=train['operating'];vm=val['metrics']
  for split,m,ap in [('train',tm,train['AP500']),('val',vm,val['AP500'])]:
   rows.append(dict(model=name,split=split,scope='all',GT=m['GT'],TP=m['TP'],FP=m['FP'],FN=m['FN'],recall=m['recall'],precision=m['precision'],FP_per_image=m['FP_per_image'],AP500=ap,small_recall=m['small_recall'],macro_F1=m['macro_F1'],macro_acne_recall=m['macro_acne_recall']))
   for p in m['per_class']:rows.append(dict(model=name,split=split,scope=p['label'],GT=p['GT'],TP=p['TP'],FP=p['FP'],FN=p['FN'],recall=p['recall'],precision=p['precision'],FP_per_image=None,AP500=None,small_recall=None,macro_F1=None,macro_acne_recall=None))
   for k,p in m['per_size'].items():rows.append(dict(model=name,split=split,scope=k,GT=p['GT'],TP=p['TP'],FP=None,FN=p['GT']-p['TP'],recall=p['recall'],precision=None,FP_per_image=None,AP500=None,small_recall=None,macro_F1=None,macro_acne_recall=None))
  for t,v in zip(tm['per_class'],vm['per_class']):
   for metric in ['recall','precision']:
    if t[metric] is not None and v[metric] is not None and abs(t[metric]-v[metric])>=.1:flags.append(dict(model=name,label=t['label'],metric=metric,train=t[metric],val=v[metric],delta=t[metric]-v[metric],GT_train=t['GT'],GT_val=v['GT']))
 write_csv(RD/'train_val_comparison.csv',rows,list(rows[0]));write_json(RD/'train_val_gap_flags.json',flags)
 lines=['# Train–val diagnostic comparison','','Each model uses its own frozen V4 threshold vector for both splits. Different B0/R0 score scales preclude treating thresholds as a matched absolute score. Raw AP and proposal statistics accompany operating metrics.']
 for name in ['B0','R0']:
  r=read_json(RD/'train_eval'/name/'metrics.json');m=r['operating'];v=read_json(RD/'val_reproduction.json')[name]['metrics']
  lines+=['',f"{name}: train recall {m['recall']:.4f}, val {v['recall']:.4f}; train precision {m['precision']:.4f}, val {v['precision']:.4f}. Raw same-class one-to-one recall {r['raw_correct_class']['recall']:.4f}; class-agnostic one-to-one recall {r['raw_localization_one_to_one_recall']:.4f}; any-box GT coverage {r['raw_any_box_IoU05_coverage']:.4f}."]
 lines+=['',f'{len(flags)} class/metric gaps reach the10 percentage-point review flag. This is descriptive, not a significance test. Train has20814 GT versus4491 validation GT; see per-class and size counts. Neither split is fresh independent evaluation.','Raw floor/cap bound these caches only. 1−correct-class recall is not complete absence of a proposal.']
 (RD/'train_val_diagnosis.md').write_text('\n'.join(lines)+'\n',encoding='utf8');task(6,'DONE','train_val_comparison.csv; train_val_diagnosis.md; raw versus final metrics')

def final():
 protected=protected_check();audit=read_json(RD/'data_audit.json');m2=read_json(UD/'M2/result.json');m16p=UD/'M16/result.json';m16=read_json(m16p) if m16p.exists() else None
 flags=read_json(RD/'train_val_gap_flags.json');state='MIXED_OR_INCONCLUSIVE'
 if m2['status']=='FIT':state='OPTIMIZATION_OR_REPRESENTATION_LIMIT_SUSPECTED'
 if any(f['metric']=='recall' and f['delta']>=.1 and f['GT_val']>=30 for f in flags):state='GENERALIZATION_GAP_OBSERVED'
 if audit['technical_errors'] or audit['crop_lineage_issues']:state='TECHNICAL_DEFECT_IDENTIFIED'
 lines=['# D1 — chẩn đoán sau V4','',f'Kết luận: **{state}**.','','Đã dùng đúng B0 và R0 best_diagnostic của V4, ngưỡng và profile khóa trước chấm190 ảnh train. Tái lập40 ảnh val từ cache khớp counts và metric.','','| Model | Split | Recall | Precision | FP/ảnh | AP500 | Small recall |','|---|---|---:|---:|---:|---:|---:|']
 for name in ['B0','R0']:
  tr=read_json(RD/'train_eval'/name/'metrics.json');v=read_json(RD/'val_reproduction.json')[name]
  for split,m,ap in [('train',tr['operating'],tr['AP500']),('val',v['metrics'],v['AP500'])]:lines.append(f"| {name} | {split} | {m['recall']:.4f} | {m['precision']:.4f} | {m['FP_per_image']:.2f} | {ap:.4f} | {m['small_recall']:.4f} |")
 lines+=['',f"Audit:190 ảnh /20814 GT; max{audit['max_GT_per_image']} GT/ảnh. Lỗi kỹ thuật xác định {len(audit['technical_errors'])}; nghi vấn trùng/gần trùng {len(audit['near_duplicate_or_conflicting_boxes'])}; mất target sau augmentation ở380 mẫu epoch1: {audit['replay_dropped']}. Xem data_audit.json, augmentation_removed_targets.jsonl và visual_review.md. Không tự xác nhận nhãn chuyên môn.",'',f"M2: {m2['status']}, {m2['actual_optimizer_updates']} update thật, {m2['skipped_steps']} overflow skip. M16: {m16['status'] if m16 else 'SKIPPED — xem task board'}. Toàn bộ ba ngưỡng, từng lớp/size và mốc0→cuối trong UD/M2/checks.json và UD/M16/checks.json nếu có. Live weights và EMA báo riêng.",'','Đường gọi loss chuẩn so với criterion dùng cùng batch/raw predictions: native_call_parity.json. Reference training chỉ được mở khi có yếu tố nghi ngờ cụ thể; không tìm thêm LR hoặc recipe.', '',f"Chi phí GPU {used('gpu')/3600:.3f}/3 giờ; CPU {used('cpu')/3600:.3f}/2 giờ; {storage()['new_GiB']:.3f} GiB mới. Kiểm tra hash {protected} file bảo vệ.",'','Giới hạn: ảnh train đã được học; val đã dùng chọn checkpoint. Memorization chỉ chẩn đoán tập cố định, không là chất lượng demo hoặc kiểm định độc lập. Các nhóm suy đoán không phải bệnh nhân xác minh. Không có xác nhận chuyên môn mới.']
 (RD/'FINAL_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
 table=['# Bảng nguyên nhân','', '| Quan sát | Giả thuyết | Bằng chứng / phản chứng | Mức chắc chắn / còn thiếu |','|---|---|---|---|',f"| M2 {m2['status']} | Khả năng fit hoặc representation của probe | M2/checks.json, native_call_parity.json; phép thử một LR không cô lập mọi nguyên nhân | Có điều kiện; không kết luận capacity chỉ từ thất bại |",f'| {len(flags)} gap flags | Khó tổng quát hóa hoặc khác phân bố | train_val_comparison.csv; số GT/lớp khác nhau | Mô tả; chưa có cohort độc lập |',f"| {len(audit['near_duplicate_or_conflicting_boxes'])} cặp gần trùng | Nghi vấn annotation | data_audit.json, panel; chưa xác minh chuyên môn | Flag kỹ thuật, chưa có nhãn sửa |",'| Native loss parity | Không thấy khác biệt wrapper tại batch đối chiếu | M2/native_call_parity.json | Chỉ phạm vi tensor/batch được kiểm |']
 (RD/'ROOT_CAUSE_TABLE.md').write_text('\n'.join(table)+'\n',encoding='utf8')
 action='Ưu tiên điều tra loss/assignment và lỗi còn lại của target≥8px trên đúng tensor M2 đã khóa; xác định một thành phần có bằng chứng trước khi mở training mới.' if m2['status']!='FIT' else 'Ưu tiên kiểm tra recipe và exposure của toàn train bằng đối chứng tối ưu duy nhất dựa trên phân bố loss/size đã đo, vì pipeline đã fit được tập nhỏ.'
 (RD/'NEXT_ACTION.md').write_text('# Hướng tiếp theo\n\n'+action+'\n\nDự phòng có điều kiện: nếu sai khác tập trung ở nhãn chồng lặp hoặc loại tổn thương chưa rõ, review danh sách ID trên ảnh hiện có với người có chuyên môn trước khi sửa nhãn. Chưa tự mở V5.\n',encoding='utf8')
 task(11,'DONE','FINAL_REPORT.md; ROOT_CAUSE_TABLE.md; NEXT_ACTION.md; RUNBOOK.md')
 write_json(RD/'handoff.json',dict(at=now(),status='COMPLETE_DIAGNOSTIC_ROUND',conclusion=state,protected_files=protected,GPU_hours=used('gpu')/3600,CPU_hours=used('cpu')/3600,active_serving_changed=False,report_sha256=sha(RD/'FINAL_REPORT.md')))
if __name__=='__main__':
 import sys
 globals()[sys.argv[1]]()
