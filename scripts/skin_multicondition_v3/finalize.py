"""Frozen runtime checks, report-only robustness and honest research handoff."""
import io
import shutil
import numpy as np
import cv2
import torch
from PIL import Image,ImageDraw
from .common import *
from .runtime import Engine
from .evaluate import summarize
from scripts.skin_multicondition_v1.recall_recovery import read_bgr,capped,operating

def main():
    protected_check();storage_gate();selection=read_json(REPORT/'selection.json');cfg=read_json(CONFIG/'protocol.json')
    task(16,'IN_PROGRESS','selection.json frozen before runtime, latency and perturbation checks')
    bundle_path=REPORT/'selected_bundle_manifest.json'
    if not bundle_path.exists():
        write_json(bundle_path,dict(at=now(),status='FROZEN_V3_RESEARCH',version='skin_multicondition_v3',quality_outcome=selection['quality_outcome'],weights=selection['weights'],weights_sha256=selection['weights_sha256'],profile=selection['profile'],thresholds=selection['thresholds'],output_cap=500,classifier_run_id=None,selection_sha256=sha(REPORT/'selection.json'),protocol_sha256=sha(CONFIG/'protocol.json'),code_hashes={str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'scripts/skin_multicondition_v3').glob('*.py')},active_serving_changed=False,evidence_scope='Validation development only; no independent test or selfie accuracy'))
    bundle=read_json(bundle_path);assert bundle['selection_sha256']==sha(REPORT/'selection.json')
    for p,d in bundle['code_hashes'].items():assert sha(ROOT/p)==d,'V3 code changed after final freeze'
    images=read_json(DATA/'coco/val.json')['images'];coco=read_json(DATA/'coco/val.json')
    expected={r['image_id']:r for r in capped(read_jsonl(selection['predictions']),500)};parity=[];times=[]
    out=REPORT/'robustness';out.mkdir(exist_ok=True);variants={}
    with gpu_session('skin_multicondition_v3_runtime_final') as deadline:
        def check_time():
            if time.monotonic()>deadline-10:raise TimeoutError('V3 final evaluation GPU budget exhausted')
        engine=Engine(bundle_path);torch.cuda.reset_peak_memory_stats()
        for im in images[:5]:check_time();engine.raw_predict(read_bgr(DATA/im['file_name']),im['id'])
        for repeat in range(3):
            for im in images:
                check_time();img=read_bgr(DATA/im['file_name']);torch.cuda.synchronize();t=time.perf_counter();r=engine.raw_predict(img,im['id']);torch.cuda.synchronize();times.append((time.perf_counter()-t)*1000)
                if repeat==0:
                    ref=expected[im['id']]['predictions'];actual=r['predictions'];assert len(ref)==len(actual)
                    bd=max((float(np.max(np.abs(np.array(a['bbox_xyxy'])-b['bbox_xyxy']))) for a,b in zip(actual,ref)),default=0)
                    sd=max((abs(a['detector_score']-b['detector_score']) for a,b in zip(actual,ref)),default=0)
                    assert bd<.001 and sd<1e-6 and [a['class_id'] for a in actual]==[a['class_id'] for a in ref]
                    parity.append(dict(image_id=im['id'],box_max_abs=bd,score_max_abs=sd))
        write_json(REPORT/'runtime_parity.json',dict(at=now(),status='PASS',images=parity,bundle_sha256=sha(bundle_path)))
        write_json(REPORT/'latency.json',dict(at=now(),measurements=120,warmup=5,latency_ms=dict(p50=float(np.percentile(times,50)),p95=float(np.percentile(times,95))),peak_reserved_GiB=torch.cuda.max_memory_reserved()/1024**3,profile=bundle['profile'],batch=1,precision='FP16',decode_excluded=True))
        from api.candidates.skin_multicondition_v1.server import create_app
        client=create_app(engine=engine,bundle_path=bundle_path).test_client();first=images[0]
        response=client.post('/analyze',data={'image':(io.BytesIO((DATA/first['file_name']).read_bytes()),'sample.jpg')})
        assert response.status_code==200 and response.json['model_version']=='skin_multicondition_v3'
        bad=client.post('/analyze',data={'image':(io.BytesIO(b'not an image'),'bad.jpg')});assert bad.status_code==400
        im=read_bgr(DATA/first['file_name']);h,w=im.shape[:2];crop=im[h//4:3*h//4,w//4:3*w//4]
        close=engine.analyze(crop);assert close['status'] in ['processed','uncertain','no_detection']
        # Explicit response-contract test uses no proposals, not a claim about healthy real-world skin.
        original=engine.raw_predict
        engine.raw_predict=lambda im,image_id=0:dict(image_id=image_id,image_size=[im.shape[1],im.shape[0]],predictions=[])
        none=engine.analyze(np.zeros((64,64,3),dtype=np.uint8));engine.raw_predict=original
        assert none['status']=='no_detection' and 'không có nghĩa là da sạch' in none['message']
        write_json(REPORT/'api_integration.json',dict(at=now(),status='PASS',real_upload=response.json['status'],corrupt_image_status=bad.status_code,readable_closeup_status=close['status'],no_detection_contract=none['message'],no_quality_gate=True,camera_hardware_verified=False))
        transforms={'brightness_065':lambda x:np.clip(x.astype(float)*.65,0,255).astype(np.uint8),'blur_sigma12':lambda x:cv2.GaussianBlur(x,(5,5),1.2),'jpeg_q45':lambda x:cv2.imdecode(cv2.imencode('.jpg',x,[cv2.IMWRITE_JPEG_QUALITY,45])[1],cv2.IMREAD_COLOR)}
        for name,transform in transforms.items():
            cache=out/f'{name}.json'
            if cache.exists():
                v=read_json(cache);assert v['bundle_sha256']==sha(bundle_path);variants[name]=v['metrics'];continue
            records=[]
            for im in images:check_time();records.append(engine.raw_predict(transform(read_bgr(DATA/im['file_name'])),im['id']))
            jsonl(out/f'{name}.jsonl',records);m=summarize(coco,records,operating(coco,records,bundle['thresholds']));variants[name]=m
            write_json(cache,dict(bundle_sha256=sha(bundle_path),thresholds_frozen=True,used_for_tuning=False,metrics=m))
        # Contact sheet on predeclared validation images; qualitative only, no further tuning.
        canvas=Image.new('RGB',(1200,450),'black')
        for j,im in enumerate(images[:3]):
            pic=Image.open(DATA/im['file_name']).convert('RGB');draw=ImageDraw.Draw(pic)
            for p in expected[im['id']]['predictions']:
                if p['detector_score']>=bundle['thresholds'][p['class_id']]:draw.rectangle(p['bbox_xyxy'],outline='lime',width=3)
            pic.thumbnail((400,420));canvas.paste(pic,(400*j,0));ImageDraw.Draw(canvas).text((400*j,425),f"val {im['id']} frozen predictions",fill='white')
        canvas.save(REPORT/'qa/final_predictions.png')
    write_json(out/'summary.json',dict(status='COMPLETE',bundle_sha256=sha(bundle_path),variants={n:dict(AP500=m['dense']['AP50_95'],point=m['point'],size=m['size'],GT_errors=m['GT_errors']) for n,m in variants.items()},used_for_tuning=False,no_new_independent_images=True))
    task(16,'DONE','runtime_parity.json; latency.json; api_integration.json; robustness/summary.json; qa/final_predictions.png (available for review)')
    protected=protected_check();packaged=None
    if selection['stable']:
        dest=ROOT/'models/candidates/skin_multicondition_v3';dest.mkdir(parents=True,exist_ok=True);weight=dest/'detector.pt'
        if weight.exists():assert sha(weight)==bundle['weights_sha256']
        else:shutil.copy2(bundle['weights'],weight)
        write_json(dest/'bundle.json',dict(bundle,weights=str(weight),source_bundle_sha256=sha(bundle_path)));packaged=str(dest/'bundle.json')
    rows=[]
    for p in sorted(RUNS.glob('*/run_manifest.json')):
        m=read_json(p);rows.append({k:m.get(k) for k in ['run_id','arm','stage','seed','mode','status','actual_epochs','best_epoch','optimizer_steps','best_AP500','peak_reserved_GiB']})
    write_csv(REPORT/'runs.csv',rows,list(rows[0]))
    base=read_json(REPORT/'baseline.json');table=[('B0 deployed',base['deployed']),('B0 recalibrated',base['recalibrated'])]
    for arm in ['C0','A1']:table.append((arm+' seed42',read_json(REPORT/'evaluations'/f'skin_multicondition_v3_{arm}_s42_B_full'/'metrics.json')))
    inv=read_json(REPORT/'data_inventory.json');lat=read_json(REPORT/'latency.json')
    lines=['# Skin multicondition V3 — kết quả nghiên cứu','',f"Kết luận: **{selection['quality_outcome']}**. Model giữ lại: **{selection['selected_arm']}**. Active serving không thay đổi.",'',
        f"A1 dùng {inv['acne04_v3_train']}/816 ảnh ACNE04-v2 train cũ sau quarantine; một lớp acne_untyped, không tự gán loại mụn. C0 dùng190 ảnh ACNE-DET train, chỉ gộp5 loại mụn. Cả hai warmup15 epoch ×816 mẫu rồi fine-tune tám lớp trên cùng190full/190tile mỗi epoch, tối đa30 epoch/patience8.",'',
        '| Nhánh | Recall | Precision | Acne macro recall | Small recall | AP500 | Macro F1 | FP/ảnh |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,m in table:
        q=m['point']
        if q:lines.append(f"| {name} | {q['micro_recall']:.5f} | {q['precision']:.5f} | {q['group_recall']['acne']:.5f} | {m['size']['lt8px']['recall']:.5f} | {m['dense']['AP50_95']:.5f} | {q['macro_F1']:.5f} | {q['FP_per_image']:.3f} |")
        else:lines.append(f'| {name} | FAIL_GATE | | | | | | |')
    lines += ['',f"Lợi ích ACNE04 ổn định theo gate: {selection['ACNE04_stable_data_value']}. A1−C0 acne từng seed: {selection['A1_C0_acne_deltas']}; mean={selection['A1_C0_mean']}; std={selection['A1_C0_std']}.",
        '',f"Tài nguyên: {budget_used()/3600:.3f}/24 GPU-giờ; p95={lat['latency_ms']['p95']:.1f} ms trên120 lần +5warmup, batch1 FP16. Chưa có SLA realtime. Dung lượng mới: {storage_gate(0)['new_GiB']:.3f} GiB.",
        '', 'Chi tiết lớp/kích thước/FP/FN và bỏ sót hoàn toàn: evaluations/*/metrics.json. PR/FROC nằm ở grid mỗi nhánh, AP không phụ thuộc ngưỡng vận hành. Proposal coverage chỉ ở floor0.001/cap500, không phải giới hạn tuyệt đối của model.',
        '', 'Nguồn và hạn chế: source_register.csv, split_lineage.json, quarantine.csv, crop_overlap_summary.json. SHA/tên/pHash xoay-lật/crop chỉ là sàng lọc; không xác minh danh tính người. Cặp dữ liệu khác cả ảnh lẫn cách gán nhãn, không chỉ khác số lượng. Epoch B có thể khác do early stopping; optimizer steps thật trong runs.csv.',
        '', 'MEMI: đủ131 cặp, mask/box overlay và nhóm đã chuẩn bị; nhánh train DEFERRED vì chưa có conversion tương đương ontology nhãn từng tổn thương. Kaggle4617 ảnh chỉ có nhãn mức ảnh, có239 cặp gần trùng xuyên split theo pHash; không train classifier. DetectDataSkin-2 giữ vai trò thăm dò, chưa train.',
        '', 'Bootstrap ghép cặp2000 lần seed2026 theo nhóm suy đoán: paired_bootstrap.json. Val đã dùng để chọn checkpoint/ngưỡng nên có selection optimism. Không dùng45ảnh test lịch sử để tuning, không có cohort selfie độc lập mới, không khẳng định hiệu quả lâm sàng.',
        '', 'Robustness JPEG/blur/brightness chỉ báo cáo sau freeze, không chọn lại. Runtime/API kiểm tra ảnh thật, ảnh cận cảnh đọc được, lỗi kỹ thuật và ngữ nghĩa no_detection. Camera phần cứng chưa kiểm tra. Không phát hiện không có nghĩa da sạch; score chưa là xác suất đúng.',
        '',f"Candidate riêng: {packaged or 'Không tạo candidate mới vì chưa đạt điều kiện; giữ nguyên B0.'}",f'Đã đối chiếu {protected} artifact bảo vệ; giữ source, nhãn, split, checkpoints V1/V2 và active serving.', '', 'Theo dõi và chạy tiếp: RUNBOOK.md; task_board.csv; queue_state.json; gpu_sessions.json.']
    (REPORT/'FINAL_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    (REPORT/'MODEL_CARD.md').write_text('\n\n'.join(['# V3 research model card',f"Outcome: {selection['quality_outcome']}; selected {selection['selected_arm']}; YOLO26s, eight original canonical labels; no classifier.", 'Initialization B0; one-class localization warmup transfers only backbone/neck; complete eight-class Detect head restored from B0. Same source train/val and common fixed inference profile. Never treats all ACNE04 lesions as papules.', 'Research validation development only. No fresh independent test or selfie/clinical efficacy claim. Inferred source groups are not verified patients. Licenses/provenance in source_register.csv; no redistribution or public deployment authorized.', 'All readable supported images accepted, including closeups and low quality. Technical errors separate from no_detection/uncertain. No detection does not mean healthy. Scores uncalibrated. No diagnostic severity or area estimate.', 'Frozen runtime bundle and full performance/resource/limits: FINAL_REPORT.md, selected_bundle_manifest.json, selection.json. Active serving unchanged.'])+'\n',encoding='utf8')
    task(17,'DONE','FINAL_REPORT.md; MODEL_CARD.md; RUNBOOK.md; handoff.json; research outcome recorded')
    write_json(REPORT/'handoff.json',dict(at=now(),status='COMPLETE_RESEARCH_ROUND',quality_outcome=selection['quality_outcome'],candidate_bundle=packaged,protected_artifacts_verified=protected,active_serving_changed=False,independent_selfie_validation=False,GPU_hours=budget_used()/3600,storage=storage_gate(0),conditional_MEMI='DEFERRED_ONTOLOGY'))
    print('V3 FINAL',selection['quality_outcome'],flush=True)

if __name__=='__main__':main()
