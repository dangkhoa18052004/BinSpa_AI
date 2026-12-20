"""Render the locked C3 analysis and verify immutable source evidence."""
from .common import *
import csv
import subprocess

def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+['| '+' | '.join(str(v) for v in r)+' |' for r in rows])

def read_csv(name):return list(csv.DictReader((RF/name).open(encoding='utf8')))

def write_md(name,s):(RF/name).write_text(s.strip()+'\n',encoding='utf8')

def failure_report(status):
    write_md('FINAL_REPORT.md',f'''# {VERSION}: {status}

Vòng chưa có kết quả chất lượng hợp lệ. Không train, không inference mới, không nạp checkpoint hoặc dùng GPU. Không thay kết luận TRADEOFF của NB2. Xem decision.json và technical_failure.json (nếu có) cho nguyên nhân. Giữ B0 serving và C2 nghiên cứu; không deploy hoặc mở routing khác.
''')
    write_md('NEXT_ACTION.md',f'# {status}\n\nDừng vòng tại nguyên nhân đã ghi, không tự chạy GPU hoặc thay routing/tiêu chí để cứu kết quả.')
    for name in ['metrics.json','reference_reproduction.json','thresholds_by_fold.json']:
        if not (RF/name).exists():write_json(RF/name,dict(status='NOT_EVALUATED',reason=status,values=None))
    for name,fields in [('per_class_metrics.csv',['model','scope','class_id','TP','FP','FN','AP50_95']),('GT_transitions.csv',['reference','image_id','annotation_id','transition']),('nodule_cap_audit.csv',['model','image_id','TP_before_cap','TP_after_cap'])]:
        if not (RF/name).exists():write_csv(RF/name,[],fields)

def final_report():
    data=read_json(RF/'metrics.json');decision=read_json(RF/'decision.json');m=data['metrics'];ap=data['AP'];status=decision['status']
    a,b,c=m['C2_control']['S0'],m['NB2_control']['S0'],m['C3']['S0'];h=m['C2_historical']['S0']
    summary_rows=[]
    for model in ['C2_historical','NB2_system_historical','NB2_detector_historical','C2_control','NB2_control','C3']:
        mm=m[model]['S0'];aa=ap[model]['S0']
        summary_rows.append([model,mm['TP'],mm['FP'],f"{mm['recall']:.4f}",f"{mm['small_recall']:.4f}",f"{mm['precision']:.4f}",f"{mm['FP_per_image']:.3f}",f"{aa['AP50']:.4f}",f"{aa['AP50_95']:.4f}",f"{mm['macro_F1']:.4f}"])
    summary_table=table(['Hệ thống','TP','FP','Recall','Tiny recall','Precision','FP/ảnh','AP50','AP50–95','Macro-F1'],summary_rows)
    per=[]
    for k,lab in enumerate(LABELS):
        cc,aa,bb=c['per_class'][k],a['per_class'][k],b['per_class'][k]
        per.append([lab,f"{aa['TP']}/{aa['FP']}",f"{bb['TP']}/{bb['FP']}",f"{cc['TP']}/{cc['FP']}",f"{cc['recall']-aa['recall']:+.6f}",f"{cc['recall']-h['per_class'][k]['recall']:+.6f}",
            f"{ap['C2_control']['S0']['per_class'][lab]['AP50_95']:.4f} / {ap['NB2_control']['S0']['per_class'][lab]['AP50_95']:.4f} / {ap['C3']['S0']['per_class'][lab]['AP50_95']:.4f}"])
    per_table=table(['Lớp','A TP/FP','B TP/FP','C3 TP/FP','ΔRecall vs A','ΔRecall vs historical','AP50–95 A / B / C3'],per)
    q1=decision['Q1'];q2=decision['Q2'];conditions=[]
    for k,v in q2['comparisons']['C2_control']['conditions'].items():
        conditions.append([k,'PASS' if v else 'FAIL','PASS' if q2['comparisons']['C2_historical']['conditions'][k] else 'FAIL'])
    cond_table=table(['Điều kiện Q2','So C2_control','So C2 historical'],conditions)
    tiny_rows=read_csv('tiny_metrics.csv');tin=[]
    for model in ['C2_control','NB2_control','C3','C2_historical']:
        z=next(r for r in tiny_rows if r['model']==model and r['scope']=='S0')
        tin.append([model,z['TP'],z['FP_predicted_tiny'],z['GT'],f"{float(z['recall']):.6f}",f"{float(z['precision']):.6f}",f"{float(z['AP50_95']):.6f}"])
    tiny_table=table(['Hệ thống','TP tiny','FP predicted-tiny','GT tiny','Recall tiny','Precision tiny (diagnostic)','AP tiny (diagnostic)'],tin)
    nod=read_json(RF/'nodule_summary.json');cap=read_csv('nodule_cap_audit.csv')
    caplost=sum(int(r['cap_removed_above_threshold']) for r in cap if r['model']=='C3')
    transitions=read_csv('GT_transitions.csv');six=read_csv('six_threshold_prediction_decomposition.csv');ident=read_csv('six_box_merge_changes.csv')
    def changes(ref,kind):
        z=[r for r in transitions if r['reference']==ref and (r['size']=='lt8px' if kind=='tiny' else int(r['class_id'])==2 if kind=='papule' else int(r['class_id'])==7)]
        return sum(r['transition']=='gain' for r in z),sum(r['transition']=='loss' for r in z)
    mech=[]
    for k in SIX:
        z=next(r for r in six if r['scope']=='S0' and r['metric']=='TP' and int(r['class_id'])==k)
        mech.append([LABELS[k],z['prediction_at_T0'],z['threshold_at_P1'],z['total'],z['interaction']])
    mech_table=table(['Sáu lớp NB2 cũ','Prediction/merge @ T_B','Threshold @ P_C3','Tổng ΔTP','Tương tác'],mech)
    s3_table=table(['Hệ thống','Recall S3','Tiny S3','Precision S3','FP/ảnh S3','AP50–95 S3'],[
        [model,*[f"{m[model]['S3'][k]:.6f}" for k in ['recall','small_recall','precision','FP_per_image']],f"{ap[model]['S3']['AP50_95']:.6f}"] for model in ['C2_control','NB2_control','C3','C2_historical']])
    hy=c['per_class'][7];hn=b['per_class'][7];ha=a['per_class'][7];pap=c['per_class'][2]
    reasons=q2['comparisons']['C2_control']['failed'];historic_reasons=q2['comparisons']['C2_historical']['failed']
    next_action=('Chỉ đề xuất một vòng xác nhận riêng; không tự train thêm seed và chưa thay serving.' if status=='PROMISING_FOR_CONFIRMATION' else
        'Giữ kết quả và đóng cấu hình C3 đã thử trong vòng này. Không chạy routing thứ hai, thêm seed hay threshold sweep để cứu. Không đề xuất thay C2 khi Q2 chưa đạt.')
    legacy=table(['Legacy C3','Trạng thái','Điều kiện trượt'],[[k,'PASS' if v['passes'] else 'FAIL',', '.join(v['failed']) or '—'] for k,v in data['legacy_gates']['C3'].items()])
    sources=read_json(CF/'protocol.json')['checkpoints_by_metadata']
    write_md('FINAL_REPORT.md',f'''# {VERSION}: {status}

Ngày 22/11/2026 (Asia/Saigon). **Q1 routing gain: {q1['passes']}; Q2 đủ điều kiện xác nhận: {q2['passes']}.**

Đây là giả thuyết phát triển hình thành **sau khi xem val NB2**. Val40 đã được dùng nhiều vòng; không phải kiểm định độc lập, xác nhận trên test, đánh giá lâm sàng hoặc chất lượng selfie. Kết luận **TRADEOFF của NB2 được giữ nguyên**; các control refit mới không thay số historical.

Vòng này chỉ dùng CPU và cache: **GPU 0 giờ, train 0, inference mới 0, checkpoint load 0**. Chỉ thử một routing C3 mới: NB2 cho 0/1/2/3/5/6/7; B0 chỉ cho nodule class4. A và B là hai control đã định trước; không thêm FT2 vào C3 hoặc gộp hai nguồn trong một lớp.

## 1. Trả lời năm câu hỏi

**1. Chuyển hypertrophic sang NB2 có cải thiện TP/FP/AP?**

S0: C3 **{hy['TP']} TP / {hy['FP']} FP**, so NB2_control **{hn['TP']} / {hn['FP']}**, C2_control **{ha['TP']} / {ha['FP']}**. C3 − NB2_control: ΔTP **{hy['TP']-hn['TP']:+d}**, ΔFP **{hy['FP']-hn['FP']:+d}**, Δprecision **{hy['precision']-hn['precision']:+.6f}**, ΔAP50–95 **{ap['C3']['S0']['per_class']['hypertrophic_scar']['AP50_95']-ap['NB2_control']['S0']['per_class']['hypertrophic_scar']['AP50_95']:+.6f}**. GT hypertrophic thêm/mất so B: **{changes('NB2_control','hyp')[0]}/{changes('NB2_control','hyp')[1]}**. Không mặc định hoặc ép C3 giữ 46 TP của detector đơn; ngưỡng và top500 đã khác.

Q1 đã khóa trước metric: tăng ít nhất 3 TP hypertrophic trên S0, AP tăng, precision giảm không quá 0,02; S3 cũng phải tăng TP và AP. Đây là tiêu chí thực dụng, không phải ý nghĩa thống kê. Kết quả từng điều kiện: `{json.dumps(q1['conditions'],ensure_ascii=False)}`. FP thêm được báo riêng; routing gain không đồng nghĩa cải thiện không có chi phí.

**2. Nodule B0 có giữ được sau merge/top500?**

C3 **{c['per_class'][4]['TP']} TP / {c['per_class'][4]['FP']} FP**; A **{a['per_class'][4]['TP']}/{a['per_class'][4]['FP']}**; B **{b['per_class'][4]['TP']}/{b['per_class'][4]['FP']}**. Tập identity B0 sau NMS giống nhau toàn bộ A/B/C: **{nod['NMS_B0_identity_sets_equal_all']}**. Top500 C3 loại **{caplost}** proposal nodule trên threshold cố định so trước cap; đây là số box, không phải số GT. GT nodule thêm/mất theo từng baseline: `{json.dumps(nod['GT_changes'],ensure_ascii=False)}`. `nodule_cap_audit.csv` có từng ảnh, raw/NMS/cap/top500, TP trước/sau cap và annotation ID; không suy luận bảo toàn chỉ từ checkpoint.

**3. Papule và tiny còn trượt điều kiện nào?**

Papule C3: recall **{pap['recall']:.6f}**, precision **{pap['precision']:.6f}**, AP50–95 **{ap['C3']['S0']['per_class']['papule']['AP50_95']:.6f}**. Δrecall so A **{pap['recall']-a['per_class'][2]['recall']:+.6f}**, so historical **{pap['recall']-h['per_class'][2]['recall']:+.6f}**, guard không giảm quá 0,02. GT papule thêm/mất so A **{changes('C2_control','papule')[0]}/{changes('C2_control','papule')[1]}**, so B **{changes('NB2_control','papule')[0]}/{changes('NB2_control','papule')[1]}**.

Tiny recall C3 **{c['small_recall']:.6f}**; Δ so A **{c['small_recall']-a['small_recall']:+.6f}**, so historical **{c['small_recall']-h['small_recall']:+.6f}**, yêu cầu ít nhất **+0,020000**. GT tiny thêm/mất so A **{changes('C2_control','tiny')[0]}/{changes('C2_control','tiny')[1]}**, so B **{changes('NB2_control','tiny')[0]}/{changes('NB2_control','tiny')[1]}**. Không làm tròn kết quả dưới ngưỡng thành PASS.

{tiny_table}

Tiny dùng `sqrt(bbox area) × 1280/long_side < 8` như lịch sử. Precision tiny là TP matched tiny-GT / (TP matched tiny-GT + FP unmatched có kích thước dự đoán tiny). AP tiny dùng COCOeval trên tọa độ chuẩn hóa long-side1280 với area [0,64), bỏ qua GT không tiny theo quy tắc area của COCO; đây **không phải COCOsmall tiêu chuẩn**. Hai cột diagnostic được định nghĩa trước metric, không tham gia fit hoặc đổi gate tiny recall. `tiny_metrics.json/csv` ghi định nghĩa và kết quả S0/S3.

**4. C3 hơn C2 ở đâu, kém ở đâu?**

{summary_table}

{per_table}

A=C2_control và B=NB2_control đều refit **bảy** threshold với nodule cố định. Hai historical dùng threshold lịch sử, báo riêng. AP lấy từ global top500 **trước** operating threshold; không đổi theo threshold refit nếu tập prediction không đổi. Các delta số học đầy đủ nằm trong decision.json và CSV, không dùng số đã làm tròn để xét gate.

**5. Có đủ cơ sở đề xuất xác nhận riêng?**

**{status}.** {next_action}

Q2 yêu cầu đồng thời đủ mọi điều kiện với C2_control và C2 historical. Điều kiện còn trượt so A: **{', '.join(reasons) or 'không có'}**; so historical: **{', '.join(historic_reasons) or 'không có'}**.

{cond_table}

## 2. Tái lập nguồn và protocol

`reference_reproduction.json`: PASS cho C2 historical, NB2_detector và NB2_system historical; prediction core fields/thứ tự khớp 40/40 mỗi cấu hình, TP/FP/FN từng lớp và AP50/AP50–95 S0/S3 khớp lịch sử (AP tolerance 1e-9). Anchor riêng: NB2_detector hyp 46/118; NB2_system hyp 22 TP; C2 historical nodule 17/18.

Hash raw120 file khớp inventory/additional_protection của NB2 đã hoàn tất; không chỉ ghi hash hiện tại rồi coi là provenance. Hash checkpoint chỉ đọc từ metadata đã khóa: NB2 `{sources['NB2']['sha256']}`, B0 `{sources['B0']['sha256']}`. Không mở hoặc nạp trọng số. FT2 chỉ là source của control A, không thuộc C3.

Protocol và code hash khóa **trước mọi metric C3**. Những kết quả NB2 đã biết trước thiết kế được ghi trong `configs/{VERSION}/protocol.json`; không che giấu việc chọn giả thuyết sau val. AGENTS.md không tìm thấy ở workspace/ancestors. Các file người dùng đang sửa được snapshot và kiểm lại; không sửa báo cáo hay kết luận cũ.

Raw proposal dùng trước global NMS/cap/top500 cũ. B0 lấy P0 subset `n0_pred`, không lấy detail768; NB2/FT2 lấy P0 đã lưu. View full +1920 overlap25%, floor .001, decoder/native cap/remap/clipping giữ nguyên. RF-DETR 300 queries/native500 query-class pairs không được gọi là tương đương YOLO cap2000. Routing không dùng GT. Union primary trước B0; class-aware NMS .70, cap2000 và top500 chung, giữ quy tắc ties lịch sử; không quota/calibration/NMS mới.

Fit35/held5 ×8 fold. Cả A/B/C cố định theta4 của C2 historical đúng fold; chỉ bảy lớp còn lại được fit. Dùng nguyên search đã kiểm chứng: tối đa70 giá trị/lớp,65 quantile từ score fit,5 uniform starts +fitF1,6 coordinate rounds,≤21000 vector mỗi fit; Objective và ties feasible/violation/J/macro-recall/tiny/FP/lower-thresholds giữ nguyên. Không fit trên held, không thay ngưỡng thủ công. Một full40 fit/cấu hình chỉ cho bốn phần legacy gate, không vào Q1/Q2 hoặc chọn ứng viên.

## 3. S3 và cơ chế sáu lớp giữ nguyên nguồn NB2

{s3_table}

S3 chỉ lọc155/86 khỏi held, không refit; không phải test độc lập. Sáu lớp 0/1/2/3/5/6 giữ nguyên raw NB2. Tập identity sau NMS không đổi ở tất cả ảnh/lớp: **{all(r['NMS_sets_equal']=='True' for r in ident)}**. Phần prediction dưới đây là ảnh hưởng merge/cap khi giữ threshold B; phần threshold là refit khi giữ prediction C3. Các ô 2×2 chỉ để giải thích, không phải routing ứng viên mới.

{mech_table}

Hai thứ tự phân rã và tương tác có trong `six_threshold_prediction_decomposition.csv`; identity box ở `six_box_merge_changes.csv`. GT transitions có từng annotation ID và bảng theo ảnh/nhóm suy luận/kích thước. Không mở audit rộng, bootstrap hoặc sweep khác ngoài câu hỏi routing.

## 4. Legacy gate, latency và phạm vi

{legacy}

Hàm gate giữ nguyên; mốc B0 deployed vẫn là full40 ở threshold lịch sử (nodule18/32); mốc held-refit vẫn là cùng scope (nodule17/32). Không sửa mốc để làm C3 đạt. Full40 chỉ là legacy diagnostic; các historical giữ nguyên trạng thái gốc.

Latency toàn hệ thống C3: **NOT_MEASURED**. NB2_system historical median khoảng **2,31 s/ảnh**; C3 vẫn cần hai detector NB2/B0, nhưng con số đó không được gán thành phép đo C3. `latency.json` chỉ đo CPU route+merge, loại trừ decode/GPU detector passes. Không chạy GPU hoặc chuyển RF-DETR sang FP16/ONNX/TensorRT trong vòng này.

Ngân sách CPU2 giờ, artifact1GiB; CPU wall và process-seconds cùng được ghi trong cpu_sessions/resource_summary. GPU0, không train/inference/checkpoint load. Inventory cuối ghi bảo toàn nguồn, hash protocol/code/raw và dung lượng. Không test45, sửa nhãn/split, deploy, commit/push hoặc thay serving/API/demo. B0 serving và C2 nghiên cứu giữ nguyên.
''')
    write_md('NEXT_ACTION.md',f'''# {status}

Q1 routing gain: {q1['passes']}. Q2 đủ điều kiện xác nhận: {q2['passes']}.

{next_action}

Nút thắt Q2 so C2_control: {', '.join(reasons) or 'không còn theo tiêu chí thực dụng đã khóa'}.
So C2 historical: {', '.join(historic_reasons) or 'không còn theo tiêu chí thực dụng đã khóa'}.

Đây là phát triển sau khi xem val, không phải xác nhận độc lập. Giữ B0 serving và C2 nghiên cứu. Latency C3 chưa đo; không tự tối ưu tốc độ, train seed khác, thử routing khác hoặc deploy.
''')

def main():
    assert_locked();status=read_json(RF/'decision.json')['status']
    assert not (RF/'FINAL_REPORT.md').exists(),'report exists, preserve prior evidence'
    with session('report_and_integrity_checks') as check:
        if status in ['INSUFFICIENT_CACHE','TECHNICAL_FAILURE']:failure_report(status)
        else:
            assert read_json(RF/'execution_summary.json')['status']=='COMPLETE'
            assert read_json(RF/'reference_reproduction.json')['status']=='PASS'
            final_report()
        write_md('RUNBOOK.md',f'''# {VERSION} — CPU raw-cache runbook

Workspace `E:\\Project\\BinSpa_AI`. Dùng interpreter đã có `.cache/skin_multicondition_v1/envs/rfdetr/Scripts/python.exe`; không cài/nâng cấp package.

Các lệnh thực thi:

```powershell
& '.cache/skin_multicondition_v1/envs/rfdetr/Scripts/python.exe' -m scripts.{VERSION}.prepare
& '.cache/skin_multicondition_v1/envs/rfdetr/Scripts/python.exe' -m scripts.{VERSION}.run
& '.cache/skin_multicondition_v1/envs/rfdetr/Scripts/python.exe' -m scripts.{VERSION}.report
```

Không chạy lại một vòng đã có metric để cứu kết quả. prepare khóa config/code/raw/source trước metric; run tái lập lịch sử trước C3, refit cùng bảy threshold, giữ nodule, tính AP từ top500 rồi diagnostic; report chỉ đọc kết quả và kiểm kê. Không có mã train/inference trong round này. `CUDA_VISIBLE_DEVICES=''`, torch default device CPU, torch.load bị chặn; kiểm CUDA chưa initialized. Raw `.npz` dùng numpy allow_pickle=False; checkpoint chỉ đọc hash qua metadata.

Source hash và known-before-design: configs/protocol.json +reports/protocol_lock.json. Source order/ties/NMS/cap dùng unmodified merge_trace. Raw B0 lấy P0 n0_pred. Merge trace npz lưu source codes [NB2,FT2,B0],raw indices,NMS,cap2000,top500; truy ngược qua raw cache đã hash. Predictions lưu source/raw_index,không threshold trước top500.

Inherited search được bind OUT trong process sang thư mục report mới để provenance đúng round, không sửa file lịch sử. Fixed={{4:theta4}} cho cả A/B/C;7 free classes,fit35/held5×8. Full fit chỉ cho legacy. Thresholds_by_fold có fit/held IDs,đủ8 threshold,budget từng fit. S3 lọc155/86 khỏi held mà không refit. Objective và tiny recall gate giữ nguyên; tiny precision/AP custom chỉ là diagnostic đã khóa trước metric.

Ma trận được xét đúng thứ tự trong protocol; Q1 và Q2 tách riêng. Nếu cache thiếu: INSUFFICIENT_CACHE, không GPU fallback. Nếu reference/hash/numerical lỗi: TECHNICAL_FAILURE, không suy luận chất lượng. Không đổi routing/criterion sau metric. cpu_sessions ghi wall và process seconds; toàn vòng không quá2 giờ mỗi loại,artifact không quá1GiB. Evidence inventory không tự hash chính nó.

B0 serving/C2 nghiên cứu/NB2 TRADEOFF và mọi report cũ giữ nguyên. Không test45,commit/push,deploy hoặc thêm seed.
''')
        protection=protected_check();check()
        lock=read_json(RF/'protocol_lock.json')
        assert all(sha(ROOT/p)==h for p,h in lock['hashes'].items())
        write_json(RF/'protected_check_final.json',dict(at=now(),**protection,protocol_code_raw_source_hashes='UNCHANGED',old_NB2_decision=read_json(NB/'decision.json')['status'],
            checkpoints_not_opened=True,git_status=subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True)))
    sessions=read_json(RF/'cpu_sessions.json');wall=sum(r['wall_seconds'] for r in sessions);cpu=sum(r['CPU_process_seconds'] for r in sessions)
    assert wall+60<=7200 and cpu+60<=7200
    write_json(RF/'resource_summary.json',dict(at=now(),status='WITHIN_BUDGET',GPU_seconds=0,CPU_measured_wall_seconds=wall,CPU_measured_process_seconds=cpu,
        final_inventory_and_small_shell_checks_conservative_reserve_seconds=60,CPU_wall_upper_bound_seconds=wall+60,CPU_process_upper_bound_seconds=cpu+60,
        limits=LIMITS,storage=storage(),checkpoints_loaded=False,inference_runs=0,train_runs=0))
    files={}
    for base in [CF,RF,CODE]:
        for p in sorted(base.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts and p!=RF/'evidence_inventory.json':files[p.relative_to(ROOT).as_posix()]=dict(bytes=p.stat().st_size,sha256=sha(p))
    write_json(RF/'evidence_inventory.json',dict(at=now(),status=status,artifacts=files,protocol_lock_sha256=sha(RF/'protocol_lock.json'),
        source_manifest='protected_files.json +protocol_lock.json (includes all raw120 hashes)',checkpoint_provenance='metadata only,content never loaded',
        old_NB2_TRADEOFF_unchanged=True,GPU_seconds=0,new_routings=1,storage=storage()))
    print('REPORT_COMPLETE',status,wall,cpu,storage(),flush=True)

if __name__=='__main__':main()
