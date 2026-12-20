"""Post-evaluation reporting and deterministic error-panel construction only.

This file is added after the execution lock; it cannot train or change metrics,
thresholds, inference, checkpoints or the decision policy.
"""
import csv
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from .common import *
from scripts.skin_multicondition_v4.cache import Cache

OUT=RF/'continuation_01';RUN=UF/'continuation_01'

def B0_cap_comparison():
    from scripts.c2_ft2_b0_routing_v1.route import b0_raw,ft2_raw,routed
    payload=read_json(OUT/'metrics.json')
    hm={int(k):v for k,v in payload['thresholds']['C2_historical'].items()}
    rows=[]
    def key(p):return (p['class_id'],p['tile_id'],p['detector_score'],*p['bbox_xyxy'])
    for tr in read_jsonl(OUT/'merge_trace.jsonl'):
        iid=tr['image_id'];sel,keep,cap,top=routed(ft2_raw(iid),b0_raw(iid))
        for k in B0_CLASSES:
            before={key(sel[i]):sel[i] for i in keep if sel[i]['class_id']==k}
            new_before={key(tr['selected'][i]):tr['selected'][i] for i in tr['NMS'] if tr['selected'][i]['class_id']==k}
            old={key(sel[i]):sel[i] for i in top if sel[i]['class_id']==k}
            new={key(tr['selected'][i]):tr['selected'][i] for i in tr['top500'] if tr['selected'][i]['class_id']==k}
            lost=set(old)-set(new);gained=set(new)-set(old);th=hm[iid][k]
            rows.append(dict(image_id=iid,class_id=k,label=LABELS[k],threshold=th,NMS_B0_sets_equal=set(before)==set(new_before),
                historical_top500=len(old),NB2_top500=len(new),common=len(set(old)&set(new)),lost=len(lost),gained=len(gained),
                lost_above_threshold=sum(old[x]['detector_score']>=th for x in lost),
                gained_above_threshold=sum(new[x]['detector_score']>=th for x in gained)))
    write_csv(OUT/'B0_cap_comparison.csv',rows,list(rows[0]))
    write_json(OUT/'B0_cap_comparison_summary.json',dict(at=now(),status='COMPLETE',NMS_B0_sets_equal_all=all(r['NMS_B0_sets_equal'] for r in rows),
        lost_above_threshold=sum(r['lost_above_threshold'] for r in rows),gained_above_threshold=sum(r['gained_above_threshold'] for r in rows),
        lost_raw_top500=sum(r['lost'] for r in rows),gained_raw_top500=sum(r['gained'] for r in rows),
        note='same raw B0 and same held thresholds; actual proposal identities compared with historical C2, before/after merge cap'))

def font(n):
    try:return ImageFont.truetype('C:/Windows/Fonts/arial.ttf',n)
    except OSError:return ImageFont.load_default()

def panels():
    coco=read_json(DATA/'coco/val.json');images={im['id']:im for im in coco['images']}
    payload=read_json(OUT/'metrics.json');hm={int(k):v for k,v in payload['thresholds']['NB2_system'].items()}
    recs=read_jsonl(OUT/'predictions/NB2-system.jsonl');recmap={r['image_id']:r for r in recs};cache=Cache(coco,recs)
    trans=list(csv.DictReader((OUT/'GT_transitions.csv').open(encoding='utf8')))
    choices=[];used=set();used_groups=set();used_images=set()
    selectors=[('lost_tiny',lambda x:x['transition']=='loss' and x['size']=='lt8px'),
        ('lost_primary',lambda x:x['transition']=='loss' and int(x['class_id']) in PRIMARY),
        ('gained_tiny',lambda x:x['transition']=='gain' and x['size']=='lt8px'),
        ('gained_primary',lambda x:x['transition']=='gain' and int(x['class_id']) in PRIMARY),
        ('nodule_example',lambda x:int(x['class_id'])==4),('lost_hypertrophic',lambda x:int(x['class_id'])==7 and x['transition']=='loss')]
    for name,pred in selectors:
        candidates=[r for r in trans if pred(r) and r['annotation_id'] not in used]
        if not candidates:continue
        r=min(candidates,key=lambda r:(r['group'] in used_groups,int(r['image_id']) in used_images,int(r['image_id']),int(r['annotation_id'])))
        used.add(r['annotation_id']);used_groups.add(r['group']);used_images.add(int(r['image_id']))
        choices.append(dict(reason=name,**r))
    if not choices:return
    out=OUT/'panels_diverse';out.mkdir(exist_ok=True);cards=[]
    event={(e['image_id'],e['prediction_index']):e for e in cache.events}
    for j,ch in enumerate(choices):
        iid=int(ch['image_id']);aid=int(ch['annotation_id']);g=cache.ann[aid];im=images[iid]
        original=Image.open(DATA/im['file_name']).convert('RGB');w,h=original.size
        bx=g['box'];cx,cy=(bx[0]+bx[2])/2,(bx[1]+bx[3])/2
        side=min(max(960,int(3*max(bx[2]-bx[0],bx[3]-bx[1]))),1920,w,h)
        x0=int(max(0,min(w-side,cx-side/2)));y0=int(max(0,min(h-side,cy-side/2)))
        crop=original.crop((x0,y0,x0+side,y0+side)).resize((600,600),Image.Resampling.LANCZOS)
        card=Image.new('RGB',(640,740),'#151a22');card.paste(crop,(20,100));draw=ImageDraw.Draw(card)
        draw.text((20,12),f'{ch["reason"]}: image{iid}, ann{aid}',font=font(19),fill='white')
        draw.text((20,40),f'{ch["label"]} / {ch["size"]}',font=font(17),fill='white')
        draw.text((20,66),f'C2 refit TP={ch["C2_refit_TP"]}; NB2 TP={ch["NB2_TP"]}',font=font(17),fill='white')
        def box(bb,color,width):
            a=[(bb[0]-x0)*600/side+20,(bb[1]-y0)*600/side+100,(bb[2]-x0)*600/side+20,(bb[3]-y0)*600/side+100]
            if a[2]<20 or a[0]>620 or a[3]<100 or a[1]>700:return
            a=[max(20,min(620,a[0])),max(100,min(700,a[1])),max(20,min(620,a[2])),max(100,min(700,a[3]))]
            if a[2]>a[0] and a[3]>a[1]:draw.rectangle(a,outline=color,width=width)
        for gt in cache.gts[iid]:box(gt['box'],'#eeeeee',1)
        for index,p in enumerate(recmap[iid]['predictions']):
            if p['detector_score']>=hm[iid][p['class_id']]:
                e=event[(iid,index)];box(p['bbox_xyxy'],'#36e68b' if e['TP'] else '#ff647a',2)
        box(g['box'],'#ffe14a',4)
        draw.text((20,711),'Yellow: focus GT | white: GT | green: TP | red: FP',font=font(15),fill='white')
        path=out/f'{j+1:02}_{ch["reason"]}_{iid}_{aid}.png';card.save(path);cards.append(card)
        ch.update(crop=[x0,y0,x0+side,y0+side],panel_path=str(path.relative_to(ROOT)))
    grid=Image.new('RGB',(640*3,740*2),'#151a22')
    for j,card in enumerate(cards):grid.paste(card,((j%3)*640,(j//3)*740))
    grid.save(out/'representative_errors.png')
    write_json(OUT/'visual_review.json',dict(at=now(),status='GENERATED_NOT_YET_VIEWED',directly_viewed=False,
        selection='deterministic eligible gain/loss/tiny/protected examples, prioritizing previously unseen inferred groups and images, then image/annotation ID; illustrative, not prevalence estimate',
        choices=choices,panel=str((out/'representative_errors.png').relative_to(ROOT)),
        caution='TP/FP are against current annotations, class-wise IoU.5 and held-fold threshold; clinical correctness and annotation completeness are not independently established'))

def write_reports():
    payload=read_json(OUT/'metrics.json');m=payload['metrics'];aps=payload['AP'];decision=read_json(OUT/'decision.json');lat=read_json(OUT/'latency.json');train=read_json(OUT/'training_summary.json')
    resource=read_json(RF/'recheck_01/resource_check.json');status=decision['status']
    a,b,h=m['NB2_system']['S0'],m['C2_refit']['S0'],m['C2_historical']['S0']
    subgroup_rows=[]
    for model,scopes in m.items():
        for scope,values in scopes.items():
            for group,classes in [('six_primary',PRIMARY),('B0_two_classes',B0_CLASSES)]:
                mm=values[group]
                subgroup_rows.append(dict(model=model,scope=scope,group=group,
                    **{k:mm[k] for k in ['TP','FP','FN','GT','recall','small_recall','precision','FP_per_image','macro_F1']},
                    AP50=float(np.mean([aps[model][scope]['per_class'][LABELS[k]]['AP50'] for k in classes])),
                    AP50_95=float(np.mean([aps[model][scope]['per_class'][LABELS[k]]['AP50_95'] for k in classes]))))
    write_csv(OUT/'subgroup_metrics.csv',subgroup_rows,list(subgroup_rows[0]))
    table=['| Hệ thống | TP | FP | Recall | Tiny | Precision | FP/ảnh | AP50 | AP50–95 | Macro-F1 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name in ['B0','FT2_2026','NB2_detector','C2_historical','C2_refit','NB2_system']:
        v=m[name]['S0'];ap=aps[name]['S0'];table.append(f"| {name} | {v['TP']} | {v['FP']} | {v['recall']:.4f} | {v['small_recall']:.4f} | {v['precision']:.4f} | {v['FP_per_image']:.2f} | {ap['AP50']:.4f} | {ap['AP50_95']:.4f} | {v['macro_F1']:.4f} |")
    classes=['| Lớp | C2 refit TP/GT | NB2 TP/GT | ΔRecall | ΔPrecision | AP C2 / NB2 |','|---|---:|---:|---:|---:|---:|']
    for k,lab in enumerate(LABELS):
        x,y=a['per_class'][k],b['per_class'][k]
        classes.append(f"| {lab} | {y['TP']}/{y['GT']} | {x['TP']}/{x['GT']} | {x['recall']-y['recall']:+.4f} | {x['precision']-y['precision']:+.4f} | {aps['C2_refit']['S0']['per_class'][lab]['AP50_95']:.4f} / {aps['NB2_system']['S0']['per_class'][lab]['AP50_95']:.4f} |")
    conditions=['| Điều kiện | So C2 refit | So C2 historical |','|---|---|---|']
    for k in decision['tests']['C2_refit']['conditions']:
        conditions.append(f"| {k} | {'PASS' if decision['tests']['C2_refit']['conditions'][k] else 'FAIL'} | {'PASS' if decision['tests']['C2_historical']['conditions'][k] else 'FAIL'} |")
    sixa,sixb=a['six_primary'],b['six_primary'];protected={lab:dict(NB2=a['per_class'][k],C2_refit=b['per_class'][k],C2_historical=h['per_class'][k]) for k,lab in enumerate(LABELS) if k in B0_CLASSES}
    cap=list(csv.DictReader((OUT/'B0_top500_audit.csv').open(encoding='utf8')));lost_above=sum(int(r['above_threshold_removed']) for r in cap)
    cap_comparison=read_json(OUT/'B0_cap_comparison_summary.json')
    latency_ratio=lat['NB2_system_ms']['p50']/lat['C2_system_ms']['p50']
    legacy=payload['legacy_gates']['NB2_system'];failed={k:v['failed'] for k,v in legacy.items()}
    lines=f'''# nb2_rfdetr_context_v1 — {status}

Ngày22/11/2026 (Asia/Saigon). Execution **COMPLETE**, một main seed2026,60 epoch/45.600 input. Chỉ EMA cuối epoch60 được chấm. B0 serving và C2 nghiên cứu giữ nguyên.

Đây là nghiên cứu theo nhãn hiện tại trên val40 đã dùng phát triển nhiều vòng, không phải xác nhận độc lập, lâm sàng hoặc hiệu quả trên selfie. S3 chỉ bỏ155/86 khỏi held, không refit, không phải test độc lập.

## Kết quả chính: merged-held S0

{chr(10).join(table)}

Sáu lớp chính (0/1/2/3/5/6), NB2 so C2 refit: recall {sixa['recall']:.4f} / {sixb['recall']:.4f}, tiny {sixa['small_recall']:.4f} / {sixb['small_recall']:.4f}, precision {sixa['precision']:.4f} / {sixb['precision']:.4f}; TP {sixa['TP']} / {sixb['TP']}, FP {sixa['FP']} / {sixb['FP']}.

{chr(10).join(classes)}

## Tiêu chí trước main

{chr(10).join(conditions)}

Trạng thái: **{status}**. Không chọn checkpoint/epoch/seed sau metric. Ma trận không thay đổi; veto bảo thủ yêu cầu đủ guard cả với C2 historical. Toàn bộ delta/điều kiện: `decision.json`. AP lấy từ top500 trước threshold, TP/FP/FN từ ngưỡng held. Full40 refit chỉ mô tả, không dùng để chọn model.

S3: NB2 recall/tiny {m['NB2_system']['S3']['recall']:.4f}/{m['NB2_system']['S3']['small_recall']:.4f}; C2 refit {m['C2_refit']['S3']['recall']:.4f}/{m['C2_refit']['S3']['small_recall']:.4f}; historical {m['C2_historical']['S3']['recall']:.4f}/{m['C2_historical']['S3']['small_recall']:.4f}.

## Trả lời5 câu hỏi

1. **Sáu lớp chính:** Δrecall {sixa['recall']-sixb['recall']:+.4f}, Δtiny {sixa['small_recall']-sixb['small_recall']:+.4f}, Δprecision {sixa['precision']-sixb['precision']:+.4f}, ΔFP {sixa['FP']-sixb['FP']:+d} so C2 refit. Bảng từng lớp nêu rõ tốt/xấu; không suy rộng sang mọi RF-DETR.
2. **Recall/tiny cùng precision/FP:** Δtoàn hệ thống recall {a['recall']-b['recall']:+.4f}, tiny {a['small_recall']-b['small_recall']:+.4f}, precision {a['precision']-b['precision']:+.4f}, FP/ảnh {a['FP_per_image']-b['FP_per_image']:+.3f}. Đánh giá theo từng điều kiện ở trên, không gọi một chỉ số đơn lẻ là thành công toàn diện.
3. **B0 giữ hai lớp:** nodule TP NB2/C2refit {a['per_class'][4]['TP']}/{b['per_class'][4]['TP']}; hypertrophic {a['per_class'][7]['TP']}/{b['per_class'][7]['TP']}. Có {lost_above} proposal B0 sau NMS nằm trên ngưỡng fold bị top500 mới loại (đếm proposal, không phải GT). So với C2 historical, box B0 trên ngưỡng mất/thêm do thay bộ proposal và merge là {cap_comparison['lost_above_threshold']}/{cap_comparison['gained_above_threshold']}; NMS riêng B0 giữ nguyên toàn bộ ảnh: {cap_comparison['NMS_B0_sets_equal_all']}. `B0_top500_audit.csv`, `B0_cap_comparison.csv`, per-class và GT transitions kiểm tác động thực tế; không thay cap để cứu.
4. **Chi phí hai detector:** median end-to-end NB2 {lat['NB2_system_ms']['p50']:.1f} ms vs C2 {lat['C2_system_ms']['p50']:.1f} ms (×{latency_ratio:.2f}); p95 {lat['NB2_system_ms']['p95']:.1f}/{lat['C2_system_ms']['p95']:.1f} ms. Đo thực tế40 ảnh +5 warmup, decode +cả hai detector +merge,CUDA sync; không dùng latency cũ. Precision RF-DETR FP32, YOLO FP16 fused; đây là so sánh hệ thống/recipe riêng, không cô lập kiến trúc.
5. **Seed xác nhận:** {'chỉ đề xuất một giai đoạn xác nhận riêng; chưa tự chạy thêm seed và chưa deploy' if status=='PROMISING_ONE_SEED' else 'không có tín hiệu đủ theo ma trận để đề xuất thay thế/xác nhận; đóng recipe đã thử trong phạm vi vòng một seed, không mở sweep/seed khác'}.

## Thực thi và giới hạn

Lần trước dừng RESOURCE_NOT_READY, cache2GiB:5,54s/bước, dự toán10,61h. Bằng chứng cũ giữ nguyên. Khi yêu cầu được lặp lại và tài nguyên máy thay đổi, đo lại cùng dữ liệu/order/augmentation/recipe với cache8GiB đầy đủ:50 bước trung vị{resource['median_window_seconds']:.3f}s. Đây chỉ là tối ưu I/O. Protocol thực thi khóa trước main tại `protocol_lock.json` và `configs/nb2_rfdetr_context_v1/execution_addendum_01.json`.

Khởi tạo COCO đúng hash, fresh classification heads canonical0..7, logit8 negative bỏ ở inference; backbone/head box giữ COCO. AdamW/loss/grouping/LR/EMA theo RF-DETR lịch sử, không lấy YOLO. Effective batch2×4=8; loss native microbatch-GT-normalized chia4 một lần; EMA cập nhật sau mọi optimizer call gồm AMP skip.

Main: {train['calls']} optimizer calls, {train['successful_updates']} successful, {train['AMP_skips']} AMP skip, {train['EMA_updates']} EMA updates; main wall{train['total_main_seconds']/3600:.3f}h; VRAM train peak{train['peak_reserved_bytes']/2**30:.3f}GiB. Log có thứ tự thực tế, GT/class/parent,LR từng group,loss/grad/AMP/EMA,time/VRAM. Checkpoint SHA `{train['candidate_sha256']}`.

Resume serialization/RNG/counters/sampler khớp tuyệt đối; continuation GPU floating state có sai số nhỏ, đã giữ thất bại bitwise ban đầu và diagnostic, rồi xác nhận độc lập với atol1e-6/rtol1e-5. Không đổi backend hay recipe để đạt QA; loss next-step khớp. `training_checks_verified.json` và `numerical_QA_contract.json` ghi dung sai. Gradient accumulation/EMA reload/native padding qua QA.

Query300 box/view; training13group×300, giới hạn mỗi group300; native500 query/class pairs không tương đương YOLO cap2000. Full_275345GT/full_276319GT vượt query,300 scheduled views gồm fallback; không tăng query. Inference full +1920 overlap25%, RF-DETR trueFP32 khôngTF32, pad114 dưới/phải lên32,mask false. Raw logits/query boxes/native top-k/pass proposals/merge indices được lưu.

Threshold search clone tái lập lịch sử trong QA. C2refit và NB2system cùng objective/grid/budget/ties;4/7 khóa theo C2historical từng fold; chỉ fit sáu lớp. Prose tóm tắt ties ban đầu được sửa rõ **trước main** để khớp code lịch sử: feasible,violation,J,macro-recall,tiny,FP,lower thresholds. Không tối ưu trên held.

Legacy gate giữ hàm gốc. NB2system các điều kiện trượt: `{json.dumps(failed,ensure_ascii=False)}`. C2 historical FAIL held_vs_deployed do nodule17/32 so18/32 vẫn giữ nguyên, phép same-scope báo riêng.

GT transitions đủ từng annotation, theo ảnh/nhóm suy luận/kích thước; panel minh họa chọn theo quy tắc cố định sau metric, không ảnh hưởng train/threshold. Trạng thái xem trực tiếp có trong `visual_review.json`.

Ngân sách theo ledger dự án: GPU session wall≤6h,CPU-only phase wall≤2h; CPU process-seconds trong pha GPU ghi riêng. Không diễn giải CPU core-time là CPU-only wall. Dung lượng/reserve và kiểm bảo toàn có trong inventory cuối. Không chạy test45, sửa nhãn/split/checkpoint cũ, serving/API/demo, commit/push, deploy hoặc thêm seed.
'''
    (OUT/'FINAL_REPORT.md').write_text(lines.strip()+'\n',encoding='utf8')
    (OUT/'NEXT_ACTION.md').write_text(f'# {status}\n\n'+('Đề xuất xác nhận riêng bằng seed khác khi được yêu cầu; vòng này không tự chạy. Chưa thay serving.' if status=='PROMISING_ONE_SEED' else 'Đóng recipe RF-DETR Small full+shifted-context seed2026 đã thử trong vòng này. Không tự thêm seed/epoch/sweep; không suy rộng thành mọi RF-DETR thất bại.')+'\n\nGiữ B0 serving và C2 nghiên cứu. Không deploy. Xem FINAL_REPORT.md và per_class_metrics.csv cho các lớp tốt/xấu và giới hạn phát triển val40.\n',encoding='utf8')
    (OUT/'MODEL_CARD.md').write_text(f'''# RF-DETR Small full+context NB2

Status: {status}; research only. EMA60 seed2026,checkpoint `{train['candidate_checkpoint']}`,SHA `{train['candidate_sha256']}`.

Train190 parents,FT2 shifted_context_v1 pool1585views,45.600 inputs/60epochs,COCO init with fresh canonical class heads. Canonical8 classes; candidate system takes0/1/2/3/5/6, B0 takes4/7. Resolution1280;300 queries;top500 native query/class pairs. See effective_config and execution_addendum for AdamW/loss/EMA/AMP.

Evaluation val40 fit35/held5×8, reused development set; S3 excludes155/86 without refit. No independent test or selfie/clinical validation. Primary recall{a['recall']:.4f},tiny{a['small_recall']:.4f},precision{a['precision']:.4f},FP/image{a['FP_per_image']:.2f},AP50–95{aps['NB2_system']['S0']['AP50_95']:.4f}. Per-class counts/AP in per_class_metrics.csv.

Do not deploy or use for clinical decisions. Preserve B0/C2. One seed; data completeness/conventions remain uncertain; query cap and global top500 constrain dense scenes. Architecture, initialization/recipe, precision and native decoder differ from FT2: no architecture-only causal claim.
''',encoding='utf8')
    (OUT/'RUNBOOK.md').write_text('''# Executed continuation runbook

Workspace E:\\Project\\BinSpa_AI; use existing `.cache/skin_multicondition_v1/envs/rfdetr/Scripts/python.exe`; no package upgrade.

Sequence: resource_recheck → qa_recheck (bitwise check failure preserved) → resume_diagnostic → qa_verified → search QA → lock_01 → main_01 → infer_01 → evaluate_01 → report_01.

Commands are Python `-m scripts.nb2_rfdetr_context_v1.<module>`. These records describe completed work; do not rerun a completed main or search. The run has exactly one main. main_01 --resume is only for an interrupted same run, verifies protocol/code/input hashes, restores atomic train/last.pt full state. Never initialize main from recheck/QA states. Only train/final_EMA.pt epoch60 is scored.

Original preflight/resource-stop reports and protocol_lock remain untouched. Current execution lock is continuation_01/protocol_lock.json, plus configs/.../execution_addendum_01.json. Reports/panels code was added after lock and has no training/evaluation policy write capability. All added code hashes included in final inventory.

Training steps.jsonl contains actual order,augmentation flags,annotation/class exposures,optimizer/success/skip/EMA/LR/loss/grad/time/VRAM. Raw/NB2 npz stores normalized300-query boxes/logits and native top500 identities for each full/context pass; merge_trace.jsonl stores proposal dictionaries and NMS/cap/top500 indices. Threshold search stores fit/held IDs,grids,trace,singleton B0 grids. S3 is obtained by filtering held outputs, never refitting.

CPU budget follows historical separate CPU-phase wall-time ledger; process CPU-time is additionally recorded for GPU phases. GPU wall budget includes all technical/recheck/QA/main/inference phases. Artifacts≤6GiB,new reserve≥15GiB. No test45 or production writes.
''',encoding='utf8')
    write_json(OUT/'report_summary.json',dict(at=now(),status=status,protected=protected,top500_above_threshold_B0_removed_proposals=lost_above,
        latency_p50_ratio_NB2_vs_C2=latency_ratio,promising=decision['tests']['C2_refit']['all_pass'],historical_guards=decision['tests']['C2_historical']['all_pass']))

def main():
    assert read_json(OUT/'metrics.json')['status']=='COMPLETE'
    assert not (OUT/'report_summary.json').exists()
    B0_cap_comparison();panels();write_reports();print('REPORT_WRITTEN',flush=True)

if __name__=='__main__':main()
