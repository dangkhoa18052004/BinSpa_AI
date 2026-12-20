"""D4's explicitly required technical-stop handoff; never launches BN or L."""
from .common import *


def native_path(name,view):
    if name=='M1000':return D3U/'M/step_1000'/view/'live'
    if name[0]==view:return D2U/view/'step_1000/live'
    return D3R/'native'/f'{name}_{view}'


def row(name,variant,view,m,kind,status='OBSERVED_HISTORICAL_CACHE'):
    p=m['points']['0.1'];c=m['cohorts' if kind=='canvas' else 'canonical_cohorts']
    return dict(model=name,variant=variant,view=view,status=status,
        tiny_TP=c['tiny']['TP'],nodule_TP=c['nodule']['TP'],atrophic_scar_TP=c['atrophic_scar']['TP'],hypertrophic_scar_TP=c['hypertrophic_scar']['TP'],
        precision=p['precision'],FP_per_unit=p['FP_per_canvas' if kind=='canvas' else 'FP_per_crop'],AP50=m['AP50'],AP500=m['AP500'])


def main():
    with session('cpu','technical_stop_reports_and_preservation_verification'):
        issue=read_json(RD/'runtime_cache_issue.json');state=read_json(RD/'state_audit.json');scope=read_json(RD/'cross_view_issue_scope.json')
        assert issue['status']==state['status']=='FOUND_IMPLEMENTATION_ISSUE'
        assert len(state['models'])==3 and read_json(RD/'reproduction.json')['checked']==58
        assert read_json(RD/'reproduction_AP50_supplement.json')['status']=='PASS'
        checks=read_json(RD/'state_roundtrip_checks.json')['checks']
        assert checks['M_first8_pairs_forward_reverse_rebuilt_cache']['status']=='PASS'
        assert all(checks[n]['persistent_state_unchanged'] and checks[n]['actual_forward_all_eval'] for n in ['A1000','B1000','M1000'])
        for arm in ['A','B']:assert issue['models']['rebuild_cache']['results'][arm]['strict_output_parity']['bbox_max_abs']==0
        assert not (UD/'L').exists() and not list(UD.glob('*BN*'))
        assert read_json(RD/'visual_review.json')['status']=='REVIEWED'
        for path,digest in read_json(CD/'protocol.json')['input_hashes'].items():assert sha(path)==digest
        lock=read_json(RD/'protocol_lock.json');assert sha(CD/'protocol.json')==lock['sha256'] and sha(CD/'bn_order.json')==lock['bn_order_sha256']
        protected=protected_check()
        write_json(RD/'run_verification.json',dict(at=now(),status='PASS_PRESERVATION_AND_EVIDENCE',strict_unmodified_reload_gate='FAIL',
            protected_files=protected,protocol_unchanged=True,learned_parameters_and_BN_buffers_unchanged=True,BN_passes=0,L_runs=0,L_updates=0,
            native_M_rebuilt_cache_exact_tensors=98,forward_reverse_pairs=8,actual_forward_flags='all eval, all BN eval',
            original_sources_untouched=True,serving_changed=False,V5_started=False))
        reason='STOP_TECHNICAL: confirmed dtype-dependent decode cache; strict checkpoint reload parity fails and protected TP count changes. D4 plan sections 4.2 and 8 require stopping before BN/L.'
        write_json(RD/'pre_L_decision.json',dict(at=now(),decision='STOP_TECHNICAL',reason=reason,BN_useful_gate='NOT_EVALUATED',L_authorized_by_gate=False,BN_passes=0,L_runs=0,evidence=['runtime_cache_issue.json','cross_view_issue_scope.json','matching_boundary_example.json']))
        for f in ['bn_manifest.json','bn_state_diff.json']:
            write_json(RD/f,dict(at=now(),status='SKIPPED_WITH_REASON',reason=reason,calibrations_performed=0,models_modified=[]))
        rows=[]
        for name in ['A1000','B1000','M1000']:
            for view in ['A','B']:
                rows.append(row(name,'original',f'native_{view}',read_json(native_path(name,view)/'metrics.json'),'native'))
            for policy in ['A-only','AplusB']:
                rows.append(row(name,'original',f'canvas_{policy}',read_json(D3R/'canvas'/f'{name}_{policy}'/'metrics.json'),'canvas'))
        original=list(rows)
        for r in original:
            rows.append(dict.fromkeys(r,None)|dict(model=r['model'],variant='BN',view=r['view'],status='NOT_RUN_STOP_TECHNICAL'))
        for view in ['native_A','native_B','canvas_A-only','canvas_AplusB']:
            rows.append(dict.fromkeys(original[0],None)|dict(model='L1000',variant='original',view=view,status='NOT_RUN_STOP_TECHNICAL'))
        for mode in ['loaded_cache','rebuild_cache']:
            for arm in ['A','B']:
                p=RD/'runtime_cache_reproduction'/mode/arm/'metrics.json';rows.append(row('M1000',mode,f'native_{arm}',read_json(p),'native','RUNTIME_DIAGNOSTIC_ONLY'))
            for policy in ['A-only','AplusB']:
                p=RD/'runtime_cache_reproduction/canvas'/f'M1000_{mode}_{policy}'/'metrics.json';rows.append(row('M1000',mode,f'canvas_{policy}',read_json(p),'canvas','RUNTIME_DIAGNOSTIC_ONLY'))
        write_csv(RD/'comparison.csv',rows,list(rows[0]));write_csv(RD/'bn_results.csv',[r for r in rows if r['variant']=='BN'],list(rows[0]))
        stability=read_json(RD/'M_stability.json')
        write_json(RD/'M_L_comparison.json',dict(M=stability,L=None,LR_stability_signal='NOT_EVALUATED',LR_quality_signal='NOT_EVALUATED',reason=reason))
        decision=dict(at=now(),status='TECHNICAL_FAILURE',outcome='FOUND_IMPLEMENTATION_ISSUE',reason=reason,
            BN_SIGNAL='NOT_EVALUATED',LR_SIGNAL='NOT_EVALUATED',gate7_3=dict(evaluated=False,passed=None),pilot_eligible=False,
            primary_variant=None,active_serving_changed=False,V5_started=False,next_action='FIX_AND_REPRODUCE_AFFECTED_INFERENCE_ONLY')
        write_json(RD/'decision.json',decision)
        task(2,'BLOCKED','Audit completed: unmodified reload numerical parity FAIL; concrete runtime-cache issue reproduced and scoped')
        task(4,'SKIPPED_WITH_REASON',reason);task(5,'DONE','pre_L_decision STOP_TECHNICAL')
        task(6,'SKIPPED_WITH_REASON','STOP_TECHNICAL; no L trainer/control or step0 run opened')
        task(7,'SKIPPED_WITH_REASON','STOP_TECHNICAL; zero training updates')
        task(8,'DONE','Technical-only comparison and fixed panels reviewed; BN/L and quality gates explicitly NOT_EVALUATED')
        task(9,'DONE','Technical stop handoff with preserved D3, FINAL_REPORT, one NEXT_ACTION and real CLI runbook')
        history=dict(at=now(),initial_audit=dict(module='audit_state',expected_failure='assert strict bbox parity: (0.5, 0.0)',outputs_invalidated='No final PASS state_audit was written; frozen outputs retained by subsequent minimal reproduction'),
            D4_followup_modules=['diagnose_runtime_cache','audit_completion','evidence_cpu','issue_detail','finalize_technical'],
            algorithm_changes='Only head.shape=None on fresh D4 diagnostic clones; no D2/D3 helper/package/checkpoint/report changes',
            thresholds_unchanged=True,tolerance_unchanged=True,retraining=False)
        write_json(RD/'technical_history.json',history)
        write_json(RD/'gpu_wait.json',dict(status='RESOLVED_USER_CLOSED_CLIENT',external_process='LeagueClientUxRender.exe',pid=18956,
            attempted_job='audit_completion',reason='Shared GPU lock rejected competing process; no external process killed',
            duration_seconds=None,duration_note='Wait interval was not timed; kept separate from measured compute sessions',
            GPU_free_confirmed_at='2026-11-15T09:38:37+07:00'))
        lines=['# D4 — kết thúc theo điều kiện dừng kỹ thuật','',
            '**TECHNICAL_FAILURE / FOUND_IMPLEMENTATION_ISSUE.** Có lỗi tái sử dụng runtime decode cache khi reload checkpoint. BN chưa được hiệu chỉnh; L chưa chạy vì gate **STOP_TECHNICAL**. Chưa có kết luận về tác dụng của BN hoặc LR thấp; chưa đủ điều kiện đề xuất pilot hay train V5.',
            '', '## Bằng chứng và cơ chế', '',
            'Kiểm tra lại 58 bộ metric D3 từ predictions/GT có hash: counts, cohort, target matching khớp chính xác; AP50 và AP500 sai khác ≤1e-6. Phép tính trên cache được tái lập. Tuy nhiên đường reload checkpoint không cho cùng bbox với inference in-memory đã sinh cache đó.',
            '', 'M1000 trên đủ 98 tensor: reload nguyên trạng làm lệch tối đa 0,5 pixel, score lệch 0. A có 11.164/11.173 bbox thay đổi; B có 4.537/4.550; số prediction mỗi ảnh và thứ tự lớp giữ nguyên. Chỉ đặt `model.model[-1].shape=None` trên bản sao D4 trước inference để buộc tái tạo cache: bbox và score khớp **chính xác 0** so D3 ở cả 98 tensor. Không nới tolerance.',
            '', 'Code local `pure_model(...).cpu().float()` chuyển anchors/strides đang cached sang FP32. `BaseModel._apply` cũng chuyển các tensor này, còn `Detect._get_decode_boxes` kiểm tra hiệu lực cache bằng shape. Shape 1280 còn khớp, nên AMP tái dùng FP32 decode cache. In-memory lần đầu từ B0 có shape khác, sinh cache từ feature FP16. Đây là khác biệt runtime state/dtype, không phải weights hoặc BN stats. Source thực tế và hash ở `local_runtime_source.txt`, `source_manifest.json`.',
            '', 'Ví dụ ID **1790092**, parent179, class hypertrophic_scar: cùng prediction nguồn A/index41, cùng score0,388671875; IoU từ **0,50398562** xuống **0,48910037**, vượt qua biên matching0,50 theo chiều ngược lại. TP thành FN. Panel `panel_runtime_issue/issue_zoom.jpg` và `matching_boundary_example.json` giữ cả hai tọa độ.',
            '', '## Phạm vi ảnh hưởng', '',
            '- A1000→A và B1000→B: cache gốc khớp lại chính xác khi tái tạo runtime cache FP16; reload nguyên trạng lệch bbox đến0,5px.',
            '- A1000→B và B1000→A của D3 khớp chính xác với reload dùng cache FP32. Khi tái tạo FP16, AP50 lần lượt 0,01672823→0,01685824 và 0,00920824→0,00934668. Đây là xác nhận hai ô cross-view đã dùng precision decode khác ô native. Collapse cross-view vẫn tồn tại trong phép tái kiểm này; lỗi không đủ để giải thích toàn bộ chất lượng kém.',
            '- Canvas A1000/B1000 D3 ghép native/cross từ hai precision decode khác nhau; cần tái lập thống nhất trước khi dùng làm comparator cơ chế. M canvas gốc dùng cache in-memory FP16 nhất quán, nhưng reload nguyên trạng không tái lập được và làm TP nhóm bảo vệ thay đổi.',
            '- Không có bằng chứng weights, optimizer hoặc 1.000 update trước đây bị hỏng. Log exposure/gradient và phép chấm trên predictions đã lưu vẫn là các quan sát hợp lệ với precision thực tế của chúng. Không tuyên bố toàn bộ D3 vô hiệu; phần so sánh reload/cross-view cần sửa và tái lập.',
            '- Không khảo sát lại val/test hay thay serving. Không sửa báo cáo/helper/checkpoint D3. Các kết quả runtime D4 là bằng chứng kỹ thuật, không được chọn làm candidate thắng.',
            '', '## Số liệu gốc được bảo toàn', '',
            'Threshold0,10; tiny/100, nodule/20, atrophic/152, hypertrophic/29. FP/unit là native crop hoặc canvas tương ứng; chưa phải ảnh gốc triển khai.',
            '', '| Model | View | Tiny | Nodule | Atrophic | Hypertrophic | P | FP/unit | AP50 | AP500 |',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for r in original:
            lines.append(f"| {r['model']} | {r['view']} | {r['tiny_TP']} | {r['nodule_TP']} | {r['atrophic_scar_TP']} | {r['hypertrophic_scar_TP']} | {r['precision']:.6f} | {r['FP_per_unit']:.6f} | {r['AP50']:.8f} | {r['AP500']:.8f} |")
        lines+=['','| Biến thể BN | Native A/B | Canvas A-only/A+B | Lý do |','|---|---|---|---|',
            '| A1000_BN | N/A | N/A | STOP_TECHNICAL trước calibration |',
            '| B1000_BN | N/A | N/A | STOP_TECHNICAL trước calibration |',
            '| M1000_BN | N/A | N/A | STOP_TECHNICAL trước calibration |',
            '| L1000 | N/A | N/A | Không mở run; không có 1.000 update mới |',
            '', 'N/A không phải0 TP. `comparison.csv` có đủ các ô gốc/calibrated và L với trạng thái thiếu do dừng kỹ thuật. BN usefulness, LR stability/quality và gate7.3 **NOT_EVALUATED**, không ghi FAIL chất lượng cho thí nghiệm chưa chạy.',
            '', '## M: chỉ đổi runtime decode cache', '',
            '| Cache | View | Tiny | Nodule | Atrophic | Hypertrophic | P | FP/unit | AP50 | AP500 |',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for r in rows:
            if r['model']=='M1000' and r['variant'] in ['loaded_cache','rebuild_cache']:
                lines.append(f"| {r['variant']} | {r['view']} | {r['tiny_TP']} | {r['nodule_TP']} | {r['atrophic_scar_TP']} | {r['hypertrophic_scar_TP']} | {r['precision']:.6f} | {r['FP_per_unit']:.6f} | {r['AP50']:.8f} | {r['AP500']:.8f} |")
        lines+=['', 'Trên canonical A+B có đúng1 target đổi TP: ID1790092 thuộc parent179, hypertrophic. Theo hướng rebuilt→loaded: 0 gain,1 loss; tiny/nodule/atrophic không đổi. `paired_transitions.csv` giữ đủ663 target và `parent_distribution.csv` giữ mẫu số38 parent; đây không phải gain/loss của BN hoặc L.',
            '', '## State và tối ưu', '',
            'A/B/M mỗi model có114 BN với running stats, không có Conv đã mất BN do fusion trong kiểm kê. Live được chọn bằng key `model`; EMA khác live ở cả3 checkpoint và không dùng thay cho kết quả chính. Roundtrip serialization khớp từng tensor learned parameters và registered buffers. Tại424 forward quan sát được (196A+196B+32M), model/head đều eval và số BN train=0. Helper trở về train là hành vi đã biết, không làm thay đổi persistent buffers. M8 pair đầu thuận/đảo khớp chính xác khi cache runtime được tái tạo. `state_roundtrip_checks.json` vẫn ghi **FAIL_UNMODIFIED_RELOAD_PARITY**, không che lỗi bằng các check state đã PASS.',
            '', '49 pair/38 parent và 100 tiny/20 nodule/152 atrophic/29 hypertrophic giữ nguyên; input uint8 RGB1280 chia255, AMP FP16, one-to-one/end2end, cap/floor/clipping/merge/NMS/matching dùng nguyên helper D3 có hash. Chưa thực hiện BN calibration nên không có thay đổi running statistics để diễn giải.',
            '', '| Run | Inputs | GT-exposures | Positive nodule one-to-one | AMP skips |','|---|---:|---:|---:|---:|',
            '| A | 2.000 A | 87.159 | 1.466 | 0 |','| B | 2.000 B | 28.469 | 853 | 0 |','| M | 1.000 A + 1.000 B | 57.717 | 1.159 | 0 |',
            '', 'Đây là tổng lượt, không phải số tổn thương độc lập. M gradient trước clip trung bình27,646 ởupdate1–100 (100%>10),13,642 ở301–500 (83%>10),8,059 ở901–1000 (11%>10). Clipping đang hoạt động; không chứng minh overflow, gradient nổ hay LR là nguyên nhân. D2 component losses MISSING. M native one-to-one box/cls/l1 và assignment từng head/lớp được tổng hợp trong `loss_components_summary.json`/`assignment_windows.csv`, không cộng components để suy ra weighted E2E total.',
            '', f"Từ cache lịch sử M: collapse sớm tại{stability['early_collapse_steps']}; V={stability['V']:.10f}; a1000={stability['a1000']:.10f}. L chưa chạy nên không có V_L hoặc tỷ lệ cải thiện. `M_stability.json` giữ đủ21 mốc; `score_distributions.csv` báo phân vị score theo8 lớp/view tại0/400/1000. Không suy ra một quan hệ nhân quả từ đường học một seed.",
            '', '## Review và giới hạn', '',
            'Đã xem trực tiếp đủ8 nodule M mất soA1000 trong2 contact sheets và panel target runtime đổi trạng thái. 6 ca có match đúng lớp dưới0,10,2 ca không có match raw theo frozen matching; không tự relabel hoặc xác nhận chẩn đoán chuyên môn. Panel runtime bổ sung chỉ có1 target đổi TP nên không tạo đủ12 ca giả. Zoom cùng prediction cho thấy biên IoU bị vượt qua; không phải score đổi. `visual_review.json` ghi các file/ID đã xem.',
            '', 'Đây là49 window chọn có chủ đích từ train, một seed,38 parent nguồn suy ra; không phải kiểm định bệnh nhân độc lập hoặc chất lượng deployment. Không bootstrap để biến chênh lệch rounding thành bằng chứng học tốt hơn.',
            '', '## Quyết định và bàn giao', '',
            'Kết thúc D4 theo mục4.2/8: phát hiện bug cụ thể thì giữ minimal reproduction, dừng trước BN/L và đề xuất sửa/tái lập phần bị ảnh hưởng. D4-02 bị chặn ở gate strict parity; D4-04/06/07 bỏ có lý do, các phần báo cáo đã hoàn thành. Không gọi đây là một vòng thử BN/L đã hoàn tất hoặc một thất bại về khả năng học của model.',
            '', '**Đúng một NEXT_ACTION:** sửa quản lý runtime decode cache trong wrapper riêng có version, rồi tái lập các ô inference/canvas bị ảnh hưởng với cùng precision và tolerance. Không retrain và không mở search LR. Phạm vi/tiêu chí trong `NEXT_ACTION.md`.',
            '', f'Đã kiểm tra hash{protected} file bảo vệ cùng input/protocol locks. B0 giữ SHA256 `fcf6a55130ff32db9ec92594f87f5eba4e6ced9725d7619e9b749add7c00709d`. Không xóa dữ liệu, nâng package, đổi serving, commit/push hoặc train V5.',
            '', 'Chi phí cuối nằm trong `cost.json` và handoff; tính cả phép audit thất bại/retry. Thời gian chờ Riot Client được ghi riêng, chưa đo chính xác; không tính như GPU compute.']
        (RD/'FINAL_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
        (RD/'NEXT_ACTION.md').write_text('''# Một hướng tiếp theo: sửa và tái lập inference bị ảnh hưởng

Tạo wrapper inference có version riêng, không ghi đè helper/report D2/D3. Vô hiệu hóa decode cache khi load hoặc đổi precision/device; kiểm chứng cache anchors/strides khớp feature dtype/device/shape. `head.shape=None` trước inference trên clone D4 đã là minimal reproduction khả thi, chưa phải thay serving.

Khóa một precision decode thống nhất trước tái chấm: dùng AMP feature FP16 như đường in-memory gốc đã tái lập được. Load live nguyên weights; learned parameters/BN buffers phải bất biến, không calibration, optimizer hoặc train. Giữ nguyên49 pair, tensor, all8 classes, floor/cap/merge/NMS/threshold/matching.

Tái lập native A/B của A1000, B1000, M1000; các ô D3 cross A1000→B/B1000→A cần predictions chuẩn mới. Chấm lại A-only/A+B của A1000/B1000 với cùng precision và kiểm tra M canvas giữ kết quả cache gốc. Đối chiếu B0 làm mốc; giữ mọi kết quả cũ và ghi lineage rõ từng ô. Không nâng package.

Acceptance: counts/GT/matching exact, float ≤1e-6; M98 tensor và own-view A/B khớp cache FP16 lịch sử; thuận/đảo8 pair exact; roundtrip reload cho cùng output; hash persistent state giữ nguyên. Ghi đủ tiny/nodule/sẹo/P/FP/AP và giải thích các TP đổi do IoU. Chỉ sau khi baseline hợp lệ mới lập lại quyết định cho thí nghiệm BN/L được kiểm soát. Không coi D4 hiện tại đã xác nhận BN hay LR; không tự mở retrain/V5/pilot hoặc hyperparameter loop.
''',encoding='utf8')
        (RD/'RUNBOOK.md').write_text('''# D4: các module thực tế và trạng thái dừng

Chạy tại `E:\\Project\\BinSpa_AI` bằng Python local. Không gọi queue D2/D3. Không chạy lại `prepare` khi protocol đã tồn tại; nó cố ý chặn ghi đè lock. Không chạy `bn` vì state gate hiện không PASS. Không có module train L được mở trong vòng này.

Đã chạy một lần lúc thiết lập:
```powershell
.\\venv\\Scripts\\python.exe -m scripts.optimization_stability_diagnostic.prepare
.\\venv\\Scripts\\python.exe -m scripts.optimization_stability_diagnostic.audit_state
```
`audit_state` đã dừng đúng tại strict bbox parity `(0.5,0.0)`. Sự cố không bị sửa thành PASS.

Các phép tái lập kỹ thuật đã thực hiện sau đó, tuần tự GPU rảnh, output chỉ thuộc D4:
```powershell
.\\venv\\Scripts\\python.exe -m scripts.optimization_stability_diagnostic.diagnose_runtime_cache
.\\venv\\Scripts\\python.exe -m scripts.optimization_stability_diagnostic.audit_completion
.\\venv\\Scripts\\python.exe -m scripts.optimization_stability_diagnostic.evidence_cpu
.\\venv\\Scripts\\python.exe -m scripts.optimization_stability_diagnostic.issue_detail
```
Chúng không train. `audit_completion` cần các bản roundtrip đã tạo từ audit ban đầu; `issue_detail` cần panel manifest của `evidence_cpu`. Không tự rerun vì các lệnh dùng lại đường output D4 và tốn budget. Khi tái lập mới, tạo output/version riêng trước để bảo toàn bằng chứng hiện tại.

Sau khi xem trực tiếp panel và ghi `visual_review.json`:
```powershell
.\\venv\\Scripts\\python.exe -m scripts.optimization_stability_diagnostic.finalize_technical
```
Module kiểm tra all hashes/protocol/state evidence và xuất handoff TECHNICAL_FAILURE/FOUND_IMPLEMENTATION_ISSUE. Xem `technical_history.json`, `gpu_sessions.json`, `cpu_sessions.json`, `source_manifest.json`, `NEXT_ACTION.md` để truy nguyên. Không có tiến trình D4 nền cần resume; BN=0 pass, L=0 run/0 update.
''',encoding='utf8')
        audit_path=RD/'optimization_audit.md'
        content=audit_path.read_text(encoding='utf8').replace('D4 will inspect full inference flags/buffers and reinfer M before calibration.','D4 inspected actual eval flags/buffers and re-inferred M; confirmed runtime decode-cache dtype mismatch. Calibration and LR control stopped under the technical gate. See FINAL_REPORT.md and state_audit.json.')
        audit_path.write_text(content,encoding='utf8')
    cost=dict(at=now(),GPU_hours=used('gpu')/3600,CPU_compute_session_hours=used('cpu')/3600,
        CPU_accounting='Elapsed duration of CPU compute sessions, not summed per-core thread CPU time; GPU sessions include their scoring overhead',
        storage=storage(),budgets=dict(GPU_hours=3,CPU_hours=2,artifact_GiB=5,reserve_GiB=10),BN_passes=0,L_runs=0,L_updates=0)
    write_json(RD/'cost.json',cost)
    with (RD/'FINAL_REPORT.md').open('a',encoding='utf8') as f:
        f.write(f"\n| Ngân sách | Đã dùng | Giới hạn |\n|---|---:|---:|\n| GPU compute session | {cost['GPU_hours']:.6f} giờ | 3 giờ |\n| CPU compute session | {cost['CPU_compute_session_hours']:.6f} giờ | 2 giờ |\n| Artifact mới | {cost['storage']['new_GiB']:.6f} GiB | 5 GiB |\n| Dung lượng E còn trống | {cost['storage']['free_GiB']:.3f} GiB | Giữ ≥10 GiB |\n| BN calibration | 0 | Tối đa3 |\n| L train | 0 run / 0 update | Tối đa1 run |\n\nCPU/GPU giờ là elapsed compute-session theo ledger; không phải tổng CPU time từng core. Không có job D4 đang chạy.\n")
    hashes={str(p):sha(p) for root in [Path(__file__).parent,CD] for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    local=Path(__import__('ultralytics').__file__).parent
    for path in [local/'nn/tasks.py',local/'nn/modules/head.py',RD/'local_runtime_source.txt']:
        hashes[str(path)]=sha(path)
    write_json(RD/'source_manifest.json',dict(at=now(),hashes=hashes))
    write_json(RD/'handoff.json',dict(at=now(),status='TECHNICAL_FAILURE',outcome='FOUND_IMPLEMENTATION_ISSUE',technical_stop_completed=True,
        pre_L_decision='STOP_TECHNICAL',BN_signal='NOT_EVALUATED',LR_signal='NOT_EVALUATED',gate7_3=dict(evaluated=False,passed=None),pilot_eligible=False,
        BN_passes=0,L_runs=0,L_updates=0,protected_files_verified=protected,protocol_sha256=sha(CD/'protocol.json'),
        final_report_sha256=sha(RD/'FINAL_REPORT.md'),next_action_sha256=sha(RD/'NEXT_ACTION.md'),source_manifest_sha256=sha(RD/'source_manifest.json'),
        cost=cost,active_serving_changed=False,V5_started=False,next_action='FIX_AND_REPRODUCE_AFFECTED_INFERENCE_ONLY',active_D4_job=False))
    print('D4 TECHNICAL STOP HANDOFF COMPLETE',flush=True)


if __name__=='__main__':main()
