"""Report primaryS1T1 without promoting a better auxiliary cell or hiding infeasibility."""
from .common import *
import csv
import subprocess

def read_csv(name):return list(csv.DictReader((RF/name).open(encoding='utf8')))
def md(name,s):(RF/name).write_text(s.strip()+'\n',encoding='utf8')
def table(header,rows):return '\n'.join(['| '+' | '.join(header)+' |','|'+'|'.join(['---']*len(header))+'|']+['| '+' | '.join(str(x) for x in r)+' |' for r in rows])

def render():
    data=read_json(RF/'metrics.json');decision=read_json(RF/'decision.json');m=data['metrics'];ap=data['AP'];hist=data['historical'];status=decision['status']
    main='S1T1';a=m['C3'][main]['VAL40'];b=m['C2'][main]['VAL40'];h=hist['C2_historical']['VAL40'];old=hist['C3_historical']['VAL40']
    rows=[]
    for sys in SYSTEMS:
        for p in POLICIES:
            v=m[sys][p]['VAL40'];aa=ap[sys][p[:2]]['VAL40']
            fit=[r for r in read_csv('fit_feasibility_by_fold.csv') if r['system']==sys and r['policy']==p and r['is_held_fold']=='True']
            n=sum(r['feasible']=='True' for r in fit)
            rows.append([sys,p,'CHÍNH' if p==main else 'giải thích',f'{n}/8',v['TP'],v['FP'],f"{v['recall']:.6f}",f"{v['small_recall']:.6f}",f"{v['precision']:.6f}",f"{v['FP_per_image']:.3f}",f"{aa['AP50_95']:.6f}",f"{v['macro_F1']:.6f}"])
    grid=table(['Hệ thống','Ô','Vai trò','Fit feasible union','TP','FP','Recall','Tiny','Precision','FP/ảnh','AP50–95','Macro-F1'],rows)
    cond=decision['tests'][main];conditions=table(['Gate chính','So C2 S1T1','So C2 historical'],[[k,'PASS' if v else 'FAIL','PASS' if cond['C2_historical']['conditions'][k] else 'FAIL'] for k,v in cond['C2_same_policy']['conditions'].items()])
    feasibility=read_csv('fit_feasibility_by_fold.csv');failed=[r for r in feasibility if r['policy'].endswith('T1') and r['is_held_fold']=='True' and r['feasible']=='False']
    infeasible=table(['Hệ thống','Ô','Fold','Vi phạm tổng','Nodule cố định dưới mốc','Papule floor dưới mốc'],[[r['system'],r['policy'],r['fold'],f"{float(r['normalized_violation']):.6f}",r['fixed_nodule_below_anchor'],r['papule_floor_below_target']] for r in failed]) if failed else 'Không có fold T1 nào thiếu điểm feasible trong ngân sách search đã khóa.'
    effect_rows=read_csv('factor_effects.csv');effects=table(['Đại lượng C3 VAL40','Selector @T0','Threshold @S0','Tương tác','Tổng'],[[r['metric'],*[f"{float(r[k]):+.6f}" for k in ['selector_at_T0','threshold_at_S0','interaction','joint']]] for r in effect_rows if r['system']=='C3' and r['scope']=='VAL40' and r['metric'] in ['TP','FP','recall','small_recall','precision','FP_per_image','papule_TP','papule_FP','nodule_TP']])
    papule=table(['C3','Papule TP','Papule FP','Recall','Precision','AP50–95'],[[p,m['C3'][p]['VAL40']['per_class'][2]['TP'],m['C3'][p]['VAL40']['per_class'][2]['FP'],f"{m['C3'][p]['VAL40']['per_class'][2]['recall']:.6f}",f"{m['C3'][p]['VAL40']['per_class'][2]['precision']:.6f}",f"{ap['C3'][p[:2]]['VAL40']['per_class']['papule']['AP50_95']:.6f}"] for p in POLICIES])
    comparisons=table(['Mốc','Nodule TP/FP','Papule TP/FP','Recall','Tiny','Precision','FP/ảnh','AP50–95'],[
        [name,f"{v['per_class'][4]['TP']}/{v['per_class'][4]['FP']}",f"{v['per_class'][2]['TP']}/{v['per_class'][2]['FP']}",f"{v['recall']:.6f}",f"{v['small_recall']:.6f}",f"{v['precision']:.6f}",f"{v['FP_per_image']:.3f}",f"{aa:.6f}"] for name,v,aa in [
            ('C3 historical',old,hist['AP_C3_historical']['VAL40']['AP50_95']),('NB2_control historical',hist['NB2_control_historical']['VAL40'],hist['AP_NB2_control_historical']['VAL40']['AP50_95']),
            ('C2 historical',h,hist['AP_C2_historical']['VAL40']['AP50_95']),('C2 S1T1',b,ap['C2']['S1']['VAL40']['AP50_95']),('C3 S1T1',a,ap['C3']['S1']['VAL40']['AP50_95'])]])
    per=table(['Lớp','C3 chính TP/FP/FN','C2 cùng chính sách TP/FP','ΔRecall cùng chính sách','ΔRecall historical','Precision C3','AP C3 / C2'],[
        [lab,f"{a['per_class'][k]['TP']}/{a['per_class'][k]['FP']}/{a['per_class'][k]['FN']}",f"{b['per_class'][k]['TP']}/{b['per_class'][k]['FP']}",
            f"{a['per_class'][k]['recall']-b['per_class'][k]['recall']:+.6f}",f"{a['per_class'][k]['recall']-h['per_class'][k]['recall']:+.6f}",f"{a['per_class'][k]['precision']:.6f}",
            f"{ap['C3']['S1']['VAL40']['per_class'][lab]['AP50_95']:.6f} / {ap['C2']['S1']['VAL40']['per_class'][lab]['AP50_95']:.6f}"] for k,lab in enumerate(LABELS)])
    costs=read_csv('papule_FP_cost.csv');costtable=table(['C3 VAL40','ΔPapule TP','ΔPapule FP','FP/thêm TP','ΔTP tổng','ΔFP tổng'],[[r['effect'],r['papule_TP_delta'],r['papule_FP_delta'],f"{float(r['FP_per_added_TP']):.3f}" if r['FP_per_added_TP'] else 'không xác định',r['total_TP_delta'],r['total_FP_delta']] for r in costs if r['system']=='C3' and r['scope']=='VAL40'])
    bound=read_csv('proposal_prefix_bounds.csv');boundtable=table(['Hệ thống/stage VAL40','Papule TP floor','Max recall papule','Mốc historical −0,02','Tiny TP floor'],[[r['system']+'/'+r['stage'],r['max_papule_TP'],f"{float(r['max_papule_recall']):.6f}",f"{float(r['historical_papule_guard_target']):.6f}",r['max_tiny_TP']] for r in bound if r['scope']=='VAL40'])
    nodule_table=table(['C3 ô','TP nodule','FP nodule','TP hypertrophic','FP hypertrophic'],[[p,m['C3'][p]['VAL40']['per_class'][4]['TP'],m['C3'][p]['VAL40']['per_class'][4]['FP'],m['C3'][p]['VAL40']['per_class'][7]['TP'],m['C3'][p]['VAL40']['per_class'][7]['FP']] for p in POLICIES])
    no_feasible_main=decision['main_fit_status'];selector_counts=read_csv('selector_counts_by_image.csv')
    beyond=sum(int(r['S1_beyond_historical_cap2000']) for r in selector_counts)
    next_action='Chỉ đề xuất vòng xác nhận riêng; không tự train hoặc mở thí nghiệm mới, chưa thay serving.' if status=='PROMISING_FOR_CONFIRMATION' else 'Đóng nhánh inference đã thử trong vòng này; giữ bằng chứng và các nút thắt. Không thay quota, thêm starts/grid/budget, chọn ô phụ làm chính hoặc thử routing khác để cứu kết quả.'
    legacy=table(['Legacy C3 S1T1','Trạng thái','Điều kiện trượt'],[[name,'PASS' if v['passes'] else 'FAIL',', '.join(v['failed']) or '—'] for name,v in data['legacy_gates']['C3'][main].items()])
    md('FINAL_REPORT.md',f'''# {VERSION}: {status}

Ngày 22/11/2026 (Asia/Saigon). **S1T1 là cấu hình chính đã chọn trước.** Kết luận C3 cũ **ROUTING_GAIN_BUT_SYSTEM_TRADEOFF** và NB2 cũ **TRADEOFF** giữ nguyên.

Đây là thí nghiệm inference phát triển được đề xuất sau khi xem C3 trên val. Không phải xác nhận độc lập hoặc đánh giá trên test. Chỉ dùng raw cache và CPU; GPU0, train0, inference mới0, checkpoint load0. Không thay routing/model/checkpoint/nhãn/split/serving và không thử quota khác.

**Điều kiện xác nhận:** goals trên held đạt = **{decision['primary_goals_pass']}**; cả hai hệ thống chính tìm được điểm feasible ở đủ8 fold = **{decision['primary_all_fit_feasible']}**. Fold chính chưa feasible: C3 **{no_feasible_main['C3']['no_feasible_folds']}**, C2 **{no_feasible_main['C2']['no_feasible_folds']}**. Mọi số của fold T1 chưa feasible dưới đây chỉ là lời giải ít vi phạm để mô tả, không phải một cấu hình đã đạt ràng buộc.

## 1. Ngân sách theo nguồn có giữ nodule mà không hại lớp chính?

{nodule_table}

S1 lấy từ **toàn bộ tập sau NMS**, thay block cap2000/top500 chung. C3 chia B0/NB2 ban đầu **63/437**; C2 B0/FT2 **125/375**, theo ceil(500×số lớp B0/8). Chọn theo score trong nguồn, chuyển phần suất chưa dùng sang nguồn còn lại; tổng≤500, identity không trùng. Score không đổi; ties giữ thứ tự NMS lịch sử. Không có GT, annotation ID, operating threshold hoặc trường hợp ảnh riêng trong selector. S1 đã chọn tổng cộng {beyond} box nằm ngoài cap2000 lịch sử trong dữ liệu hai hệ thống; đây là kiểm tra block cap2000 không bị áp trước quota, không phải calibration.

`selector_tests.json` kiểm quota, thứ tự/ties, identity, score bất biến, redistribution cả hai chiều, under500, duplicate rejection và trường hợp synthetic B0 nằm ngoài cap2000. `selector_box_transitions.csv` ghi từng identity ở union S0/S1; `selector_counts_by_image.csv` và `nodule_selector_audit.csv` có số box/TP/FP trước/sau theo ảnh. GT được thêm/mất nằm trong `GT_transitions.csv`; không dùng một annotation nodule cụ thể làm mục tiêu thiết kế. Quota không bảo đảm mọi TP được giữ trên dữ liệu khác.

Tác động tới các lớp chính không được suy từ việc nodule tăng: xem metric tổng, từng lớp và tương tác ở dưới. Không gọi việc chuyển FP giữa lớp là cải thiện toàn hệ thống khi gates tổng chưa đạt.

## 2. Constraints có giữ papule với chi phí FP chấp nhận được?

{papule}

{costtable}

Mốc papule trước vòng này: C2 historical **{h['per_class'][2]['TP']} TP / {h['per_class'][2]['FP']} FP**, NB2_control historical **{hist['NB2_control_historical']['VAL40']['per_class'][2]['TP']} / {hist['NB2_control_historical']['VAL40']['per_class'][2]['FP']}**, C3 historical **{old['per_class'][2]['TP']} / {old['per_class'][2]['FP']}**. Khác biệt với C2 không được quy toàn bộ cho threshold: model/native decoder và ranking papule của FT2/NB2 khác nhau; AP và prefix coverage được báo riêng. Chi phí FP luôn kèm ΔTP/ΔFP tổng, không che việc tái phân bổ FP.

T1 giữ Objective/J, grid,6 starts,6 rounds,budget≤21000 và ties nền; thêm constraint recall class4/7≥C2 historical fit, các lớp khác≥mốc−0,02, precision tổng≥mốc vàFP/ảnh≤mốc. Mốc dùng **threshold của chính fold đang fit áp lên35 ảnh fit**, không dùng threshold riêng held-fold của từng ảnh fit. Ràng buộc nền cũ cũng được giữ. Feasible là đủ cả nền và bổ sung; trong các lời giải feasible dùng J/ties cũ. Nếu chưa feasible, chọn tổng vi phạm chuẩn hóa nhỏ nhất để mô tả. Không tăng search sau held.

{infeasible}

Status các fold trên là **NO_FEASIBLE_POINT_FOUND_WITH_LOCKED_SEARCH**. Đây là heuristic có ngân sách khóa, không chứng minh “không tồn tại lời giải”. Bảng đầy đủ, violation từng constraint, support và mốcfit nằm trong `fit_feasibility_by_fold.csv`, `thresholds_by_fold.json` và result/fit_diagnostics từng fit. Không có GT của lớp trong fit: bỏ constraint recall đó và ghi unsupported; free grid.25 theo lịch sử, nodule vẫn fixed. Không prediction: recall/precision0 cho lớp cóGT và totalprecision0. Fit tổngGT0 là lỗi kỹ thuật.

## 3. Cấu hình chính đạt đủ recall/tiny/precision/FP?

{grid}

Cột fit feasible của T0 chỉ là chẩn đoán thêm, không nói T0 đã ưu tiên T1 constraints. T1 có fold thiếu feasible thì operating metric gộp tương ứng là **descriptive**. VAL40 là merged-held fit35/held5×8; VAL38 bỏ155/86 khỏi held, giữ threshold, không refit và không phải test độc lập. Hai selector dùng cùng8-class raw, routing vàNMS; class4 threshold cố định C2 historical từng fold, chỉ fit bảy lớp khác.

{conditions}

{comparisons}

{per}

Gates giữ nguyên: recall+0,01,tiny+0,02,precision không giảm,FP/ảnh không tăng,AP50–95 không giảm,TP nodule/hypertrophic không giảm,precision hai lớp giảm≤0,02,recall các lớp khác giảm≤0,02 và hướng recall/tiny dương trênVAL38. Đánh giá đầy đủ so C2 cùng chính sách và C2 historical. Không làm tròn kết quả dưới ngưỡng thành PASS. S1T1 là chính dù ô phụ đẹp hơn; ô phụ qua goals (nếu có): **{decision['auxiliary_goal_passing_cells']}**, chỉ là phát hiện thăm dò.

AP tính trên≤500 box sau selector **trước operating threshold**. S0T0/S0T1 có AP giống nhau; S1T0/S1T1 cũng vậy. `metrics_2x2.csv` và `per_class_metrics.csv` giữ đủVAL40/VAL38,TP/FP/FN/recall/precision/AP50/AP50–95. Các historical vẫn giữ số cũ, không bị thay bằng control refit mới.

## 4. Còn thiếu do proposal/model hay do điểm vận hành chưa tìm được?

{boundtable}

Floor.001 là upper bound TP của **threshold-prefix dưới đúng proposal/NMS/selector/greedy matcher cố định**, không phải upper bound của mọi model hay mọi inference. Nếu floor thấp hơn một guard thì thay threshold đơn thuần không thể vượt bound đó với chính output hiện tại. Nếu floor đủ, cũng không chứng minh có điểm cùng lúc đạt precision/FP. Nodule fixed dưới mốcfit được ghi riêng: các threshold lớp khác không thể sửa số nodule ở selector cố định. Không suy luận kiến trúc thất bại từ việc heuristic chưa tìm được feasible.

{effects}

Hiệu ứng joint =selector@T0 +threshold@S0 +interaction; tương tác không mặc định bằng0. File `factor_effects.csv` có cả C2/C3 vàVAL40/VAL38, gồm TP/FP toàn hệ thống,papule,nodule,hypertrophic,tiny. `papule_FP_cost.csv` báo chi phí lấy thêmTP; `tiny_GT_changes_by_class.csv` báo thêm/mất GT tiny từng lớp. Tiny giữ nguyên `sqrt(area)×1280/long_side<8`; không crop768,tăng resolution hoặc đổi size bin.

## 5. Có đủ căn cứ xác nhận riêng hay đóng nhánh này?

**{status}.** {next_action}

Điều kiện còn trượt so C2 cùng chính sách: **{', '.join(cond['C2_same_policy']['failed']) or 'không có goal held trượt'}**. So C2 historical: **{', '.join(cond['C2_historical']['failed']) or 'không có goal held trượt'}**. Feasibility8fold được xét thêm, không bị che bởi các goal held.

Đây là kết quả phát triển trên val đã tái dùng nhiều vòng, không phải xác nhận khách quan trên test. Duy trì B0 serving và C2 nghiên cứu; không triển khai hoặc tự mở thí nghiệm kế tiếp.

## 6. Tái lập, legacy, tài nguyên và bằng chứng

`reference_reproduction.json`: C3,C2_control,C2 historical khớp prediction core fields/thứ tự,TP/FP từng lớp vàAPVAL40/VAL38; T0S0 tái lập threshold/grid/evaluation counts của từng fold vàfull legacy. Hash raw120 file so với protocol C3 cũ; checkpoint provenance chỉ đọc metadata, không nạp weights. Protocol và source hash khóa trước metric mới; thông tin đã biết khi thiết kế được khai báo, không che lựa chọn sau val.

{legacy}

Legacy giữ nguyên hàm vàB0deployed/full-refit/held-refit anchors; nodule deployed18/32 không đổi thành17/32. Full40fit chỉ phục vụ bốn phần legacy,không dùng chọn ô chính hoặc quyết định. Nguồn cũ và thay đổi người dùng được kiểm hash cuối; không sửa kết luận cũ.

GPU0, không inference hoặc nạp checkpoint. Latency toàn hệ thống mới **NOT_MEASURED**; median2,31s/ảnh củaNB2system là phép đo historical, không gán thành latency selector mới. Chỉ có timing CPUselector trong latency.json. Tổng CPU/artifact nằm trong resource_summary.json (giới hạn2giờ và1GiB); inventory ghi từng file. Không test45,đổi checkpoint/nhãn/split/serving,train,deploy,commit/push,xóa dữ liệu hoặc sweep quota/search.
''')
    md('NEXT_ACTION.md',f'''# {status}

Cấu hình chính luôn là S1T1. Goals held: {decision['primary_goals_pass']}; đủfeasible8fold cho cảC3/C2: {decision['primary_all_fit_feasible']}.

{next_action}

C3 chưa tìmfeasible ở: {decision['main_fit_status']['C3']['no_feasible_folds']}.
C2 chưa tìmfeasible ở: {decision['main_fit_status']['C2']['no_feasible_folds']}.

Không gọi việc chưa tìmđược điểmfeasible là chứngminh không tồn tại. Các ô phụ chỉ để giải thích,không thay cấu hình chính sauval. Giữ B0serving/C2nghiêncứu vàkếtluận C3 cũ; không train hoặc tự mở vòng kế tiếp.
''')

def main():
    assert_locked();assert not (RF/'FINAL_REPORT.md').exists()
    with session('report_and_integrity') as check:
        if (RF/'technical_failure.json').exists():raise RuntimeError('technical failure unresolved; do not publish quality verdict')
        decision=read_json(RF/'decision.json')
        if decision['status']=='INSUFFICIENT_CACHE':
            md('FINAL_REPORT.md','# INSUFFICIENT_CACHE\n\nThiếu raw cache đã ghi trong decision.json. Dừng,không GPUfallback hoặc kết luận chất lượng.');md('NEXT_ACTION.md','# INSUFFICIENT_CACHE\n\nKhông mở thêm thí nghiệm. Giữ nguồn/serving nguyên trạng.')
        else:
            assert read_json(RF/'execution_summary.json')['status']=='COMPLETE';render()
        md('RUNBOOK.md',f'''# {VERSION} CPU-only runbook

Workspace E:\\Project\\BinSpa_AI; interpreter `.cache/skin_multicondition_v1/envs/rfdetr/Scripts/python.exe` hiện có,không nâng cấp.

```powershell
& '.cache/skin_multicondition_v1/envs/rfdetr/Scripts/python.exe' -m scripts.{VERSION}.prepare
& '.cache/skin_multicondition_v1/envs/rfdetr/Scripts/python.exe' -m scripts.{VERSION}.qa
& '.cache/skin_multicondition_v1/envs/rfdetr/Scripts/python.exe' -m scripts.{VERSION}.run
& '.cache/skin_multicondition_v1/envs/rfdetr/Scripts/python.exe' -m scripts.{VERSION}.report
```

Các lệnh mô tả vòng đã thực hiện,không phải yêu cầu rerun để cứu metric. prepare khóa design/code/raw/source trước metric. qa chỉ synthetic:quota,ties,identity,score,unused budget,bypasscap2000,fitconstraints. run tái lập lịch sử trước output mới,thử đúng2x2 choC3/C2 vàgiữS1T1chính. Không train,modelinference hoặc checkpointload; CUDA_VISIBLE_DEVICES rỗng,defaulttorchCPU,torch.load bị chặn.

S0=historical NMS→cap2000→top500. S1=chọn theo nguồn trên FULLNMS,bỏ blockcap2000chung. B0quotaC3=63/C2=125;primarynhậnphầncòn,vàunusedquotađượcchuyển. Không operatingthreshold trướcselector. TraceNPZ cóidentitysource/rawindex,NMS,cap2000,S0/S1selectedindices; rawcachehash trongprotocol. Predictionssource giữ score vàgeometry.

T0 gọi nguyênsearch lịch sử;T1 đọc đúnggrid và6initialindices củaT0fit đó,không thêmT0winner làmstart. T1rank ưu tiênfeasible củaunion base+added constraints,leastviolation rồiJ/ties cũ. C2historical referencefit dùngθcủa chínhfold ápchỉfitIDs. Tất cảpolicyfixedclass4,còn7thresholdfree. Nếu chưafeasible,pointítviphạmchỉmôtả;không đổi grid/start/budget. fit_feasibility_by_fold cófulllegacyrows được đánhdấu khôngphảifoldchính.

VAL40 merged-held;VAL38 lọc155/86,norefitting. APsharedtheoselector,trướcθ. Historicalmetrics vàthresholds giữriêng. Full40fits chỉ cholegacy4phần,gates vàB0anchors giữnguyên. Mọi metric/decision dùng doubleprecision,khôngroundPASS.

Phân tích gồmGTstatuswide2x2,nodulebefore/after,papuleFPcost,tinyGTbyclass,interaction vàprefixfloorbound. Prefixbound chỉ cóýnghĩa vớioutput/matcher hiện tại,không chứngminh nănglựctốiđacủamọi model. Không dùngtargetannotation trongselector.

resource_summary ghiCPUwall/processseconds vànewbytes;GPU0. Finalinventory khôngtựhashchínhnó. Không sửaoldC3ROUTING_GAIN_BUT_SYSTEM_TRADEOFF hoặcNB2TRADEOFF,serving,test45,nhãn/split/checkpoint;khôngcommit/push,deploy,xóa hoặc chạy routing khác.
''')
        protection=protected_check();check()
        lock=read_json(RF/'protocol_lock.json');assert all(sha(ROOT/p)==h for p,h in lock['hashes'].items())
        assert read_json(OLD/'decision.json')['status']=='ROUTING_GAIN_BUT_SYSTEM_TRADEOFF'
        assert read_json(NB/'decision.json')['status']=='TRADEOFF'
        write_json(RF/'protected_check_final.json',dict(at=now(),**protection,protocol_code_raw_hashes='UNCHANGED',old_C3_and_NB2_conclusions='UNCHANGED',
            git_status=subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True)))
    sessions=read_json(RF/'cpu_sessions.json');wall=sum(r['wall_seconds'] for r in sessions);cpu=sum(r['CPU_process_seconds'] for r in sessions)
    assert wall+60<7200 and cpu+60<7200
    write_json(RF/'resource_summary.json',dict(at=now(),status='WITHIN_BUDGET',GPU_seconds=0,CPU_measured_wall_seconds=wall,CPU_measured_process_seconds=cpu,
        final_inventory_shell_checks_reserve_seconds=60,CPU_wall_upper_bound_seconds=wall+60,CPU_process_upper_bound_seconds=cpu+60,limits=LIMITS,storage=storage()))
    inventory={}
    for folder in [CF,RF,CODE]:
        for p in sorted(folder.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts and p!=RF/'evidence_inventory.json':inventory[p.relative_to(ROOT).as_posix()]=dict(bytes=p.stat().st_size,sha256=sha(p))
    write_json(RF/'evidence_inventory.json',dict(at=now(),status=read_json(RF/'decision.json')['status'],primary_policy='S1T1',artifacts=inventory,
        protocol_lock_sha256=sha(RF/'protocol_lock.json'),old_C3_conclusion_unchanged=True,old_NB2_conclusion_unchanged=True,GPU_seconds=0,checkpoint_loads=0,new_routings=0,storage=storage()))
    print('REPORT_COMPLETE',read_json(RF/'decision.json')['status'],storage(),flush=True)

if __name__=='__main__':main()
