"""Same-canvas diagnostic gates and fixed qualitative panels, no model selection."""
from collections import Counter
import numpy as np
import torch
from PIL import Image,ImageDraw
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import *

def result(name,policy):return read_json(RD/'canvas'/f"{name}_{policy.replace('+','plus')}"/'metrics.json')

def main():
 pre=read_json(RD/'pre_M_decision.json');hasM=pre['decision']=='RUN_M';names=['B0','A1000','B1000']+(['M1000'] if hasM else [])
 if hasM:assert read_json(UD/'M/run_manifest.json')['status']=='COMPLETE'
 comparison=[];perclass=[];native=[];ref=result('A1000','A+B');refonly=result('A1000','A-only')
 from .inference import native_path
 for name in names:
  for view in ['A','B']:
   r=read_json(native_path(name,view)/'metrics.json');rr=r['targets'];native.append(dict(weights=name,view=view,tiny_TP=r['canonical_cohorts']['tiny']['TP'],nodule_TP=r['canonical_cohorts']['nodule']['TP'],tiny_localization_TP=sum(t['localization_TP'] for t in rr if t['tiny_A']),nodule_localization_TP=sum(t['localization_TP'] for t in rr if t['class_id']==4),precision=r['points']['0.1']['precision'],FP_per_native_crop=r['points']['0.1']['FP_per_crop'],AP50=r['AP50'],AP500=r['AP500']))
  for policy in ['A-only','A+B']:
   r=result(name,policy);m=r['points']['0.1'];row=dict(weights=name,policy=policy,TP=m['TP'],FP=m['FP'],FN=m['FN'],GT=m['GT'],precision=m['precision'],recall=m['recall'],FP_per_canvas=m['FP_per_canvas'],AP50=r['AP50'],AP500=r['AP500'],macro_F1=m['macro_F1'],**{g+'_TP':r['cohorts'][g]['TP'] for g in ['tiny','nodule','atrophic_scar','hypertrophic_scar']},tiny_localization_TP=sum(t['localization_TP'] for t in r['targets'] if t['tiny_A']),input_count=r['input_count'],input_pixels=r['input_pixels'],NMS_suppressed=r['NMS_suppressed'],cap_dropped=r['cap_dropped']);comparison.append(row)
   for threshold,p in r['points'].items():
    for c in p['per_class']:perclass.append(dict(weights=name,policy=policy,threshold=threshold,**c))
 write_csv(RD/'comparison.csv',comparison,list(comparison[0]));write_csv(RD/'per_class.csv',perclass,list(perclass[0]));write_csv(RD/'cross_view_metrics.csv',native,list(native[0]))
 chosen=result('M1000','A+B') if hasM else ref;reference=ref if hasM else refonly;new={t['annotation_id']:t for t in chosen['targets']};transitions=[]
 for t in reference['targets']:
  other=new[t['annotation_id']];transitions.append(dict(annotation_id=t['annotation_id'],pair_id=t['pair_id'],parent_id=t['parent_id'],class_id=t['class_id'],tiny_A=t['tiny_A'],reference_TP=t['TP'],new_TP=other['TP'],reference_score=t['score'],new_score=other['score']))
 write_csv(RD/'paired_transitions.csv',transitions,list(transitions[0]));parents=[]
 for pid in sorted({t['parent_id'] for t in transitions}):
  for cohort in ['tiny','nodule','atrophic_scar','hypertrophic_scar','all']:
   rr=[r for r in transitions if r['parent_id']==pid and (cohort=='all' or (r['tiny_A'] if cohort=='tiny' else r['class_id']==LABELS.index(cohort)))]
   if rr:parents.append(dict(parent_id=pid,cohort=cohort,GT=len(rr),reference_TP=sum(r['reference_TP'] for r in rr),new_TP=sum(r['new_TP'] for r in rr),delta_TP=sum(int(r['new_TP'])-int(r['reference_TP']) for r in rr)))
 write_csv(RD/'parent_distribution.csv',parents,list(parents[0]));ids=sorted({r['parent_id'] for r in parents});rng=np.random.default_rng(2026);draw=rng.integers(0,len(ids),(2000,len(ids)));ci={}
 for cohort in ['tiny','nodule','atrophic_scar','hypertrophic_scar','all']:
  den=np.array([sum(r['GT'] for r in parents if r['cohort']==cohort and r['parent_id']==pid) for pid in ids]);d=np.array([sum(r['delta_TP'] for r in parents if r['cohort']==cohort and r['parent_id']==pid) for pid in ids]);s=den[draw].sum(1);v=d[draw].sum(1)[s>0]/s[s>0];ci[cohort]=dict(CI95=np.quantile(v,[.025,.975]).tolist(),valid_replicates=len(v))
 write_json(RD/'paired_bootstrap.json',dict(repeats=2000,seed=2026,parents=len(ids),unit='inferred source parent from selected training set, not independent patients',reference='A1000 A+B' if hasM else 'A1000 A-only',candidate='M1000 A+B' if hasM else 'A1000 A+B',results=ci))
 gate={};m=chosen['points']['0.1'];b=ref['points']['0.1']
 if hasM:
  gate=dict(tiny_gain=chosen['cohorts']['tiny']['TP']>=ref['cohorts']['tiny']['TP']+5,nodule=chosen['cohorts']['nodule']['TP']==20,atrophic=chosen['cohorts']['atrophic_scar']['TP']>=max(150,ref['cohorts']['atrophic_scar']['TP']),hypertrophic=chosen['cohorts']['hypertrophic_scar']['TP']>=max(28,ref['cohorts']['hypertrophic_scar']['TP']),precision=m['precision']+1e-12>=b['precision']-.01,FP=m['FP_per_canvas']<=b['FP_per_canvas']*1.05+1e-12)
  if all(gate.values()):outcome='MIXED_SIGNAL';action='Thiết kế đúng một pilot fine-tune toàn train từ B0 với phối hợp context/detail và đối chứng cùng inference/compute; chưa chạy pilot trong D3.'
  elif all(gate[k] for k in ['nodule','atrophic','hypertrophic','precision','FP']):
   outcome='CEILING' if ref['cohorts']['tiny']['TP']>95 else 'NO_INCREMENT';action='Chưa mở rộng crop: chưa chứng minh thêm ít nhất5 tiny TP so cùng policy A+B; A1000 A+B chưa đạt toàn bộ điều kiện precision/FP mục6.1.'
  else:outcome='TRADEOFF_UNRESOLVED';action='Giữ B0 và dừng mở rộng crop; điều tra một lỗi score/assignment/exposure có bằng chứng mạnh trong các target chuyển trạng thái, không tự thử thêm tỉ lệ.'
 else:outcome='INFERENCE_SIGNAL';action='Thiết kế một pilot inference trên B0 dùng grid context/detail không nhìn GT, có đối chứng profile B0 hiện tại; không dùng checkpoint học thuộc trong sản phẩm.'
 evidence='INITIAL_SELECTED_TRAIN_SINGLE_SEED';low,high=ci['tiny']['CI95']
 if low<=0<=high:evidence='WEAK_OR_MIXED'
 decision=dict(at=now(),status='RESULTS_READY_PENDING_VISUAL_REVIEW',outcome=outcome,evidence_quality=evidence,pre_M_decision=pre['decision'],gates=gate,failed=[k for k,v in gate.items() if not v],reference='A1000 A+B',candidate='M1000 A+B' if hasM else 'A1000 A+B',next_action=action,reference_counts=ref['cohorts'],candidate_counts=chosen['cohorts'],secondary_Aonly_counts=refonly['cohorts'],paired_parent_bootstrap=ci,tiny_ceiling=ref['cohorts']['tiny']['TP']>95,active_serving_changed=False,V5_started=False)
 write_json(RD/'decision.json',decision)
 # Fixed maximum12 transitions sorted by cohort priority then source annotation ID.
 changed=[r for r in transitions if r['reference_TP']!=r['new_TP']];priority=lambda r:(0 if r['tiny_A'] else 1 if r['class_id']==4 else 2 if r['class_id'] in [6,7] else 3,r['annotation_id']);panel_cases=sorted(changed,key=priority)[:12];panel=RD/'transition_panel';panel.mkdir(exist_ok=True)
 manifest=read_json(D2R/'paired_manifest.json');pairs={p['pair_id']:p for p in manifest['pairs']};records={label:{r['image_id']:r for r in read_jsonl(RD/'canvas'/f"{name}_{policy.replace('+','plus')}"/'predictions.jsonl')} for label,name,policy in [('reference','A1000','A+B' if hasM else 'A-only'),('new','M1000' if hasM else 'A1000','A+B')]}
 from scripts.skin_multicondition_v1.recall_recovery import read_bgr
 for j,t in enumerate(panel_cases):
  pair=pairs[t['pair_id']];assert sha(pair['A']['source'])==pair['A']['source_sha256'];win=pair['A']['window'];original=Image.fromarray(read_bgr(pair['A']['source'])[:,:,::-1].copy()).crop(tuple(win));sheet=Image.new('RGB',(1000,540),'#222222');d=ImageDraw.Draw(sheet)
  for col,label in enumerate(['reference','new']):
   pic=original.copy();drawbox=ImageDraw.Draw(pic)
   for a in pair['A']['annotations']:
    if a['annotation_id']==t['annotation_id']:drawbox.rectangle(a['tile_box'],outline='red',width=7)
   for p in records[label][t['pair_id']]['predictions']:
    if p['detector_score']>=.1:drawbox.rectangle(p['bbox_xyxy'],outline='lime',width=2)
   pic.resize((500,500)).save(panel/f'{j:02}_{label}.jpg');sheet.paste(pic.resize((500,500)),(col*500,0));d.text((col*500,505),f"{label} ID{t['annotation_id']} TP{t[label+'_TP']}",fill='white')
  sheet.save(panel/f'{j:02}.jpg')
 for page in range((len(panel_cases)+5)//6):
  sheet=Image.new('RGB',(1500,840),'#222222')
  for k in range(6):
   j=page*6+k
   if j>=len(panel_cases):break
   p=Image.open(panel/f'{j:02}.jpg');p.thumbnail((500,420));sheet.paste(p,((k%3)*500,(k//3)*420))
  sheet.save(panel/f'contact_{page}.jpg')
 write_json(RD/'transition_panel_manifest.json',dict(rule=read_json(CD/'protocol.json')['panel'],cases=panel_cases,GT='red',predictions='green0.1',manual_review='PENDING'))
 if hasM:
  curves=[]
  for step in range(0,1001,50):
   for view in ['A','B']:
    r=read_json(UD/'M'/f'step_{step:04}/{view}/live/metrics.json');curves.append(dict(step=step,view=view,AP50=r['AP50'],AP500=r['AP500'],tiny_TP=r['canonical_cohorts']['tiny']['TP'],nodule_TP=r['canonical_cohorts']['nodule']['TP'],atrophic_TP=r['canonical_cohorts']['atrophic_scar']['TP'],hypertrophic_TP=r['canonical_cohorts']['hypertrophic_scar']['TP']))
  write_csv(RD/'mixed_learning_curves.csv',curves,list(curves[0]));fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained')
  for view in ['A','B']:
   rr=[r for r in curves if r['view']==view];axs[0].plot([r['step'] for r in rr],[r['tiny_TP'] for r in rr],label=view);axs[1].plot([r['step'] for r in rr],[r['nodule_TP'] for r in rr],label=view)
  for ax in axs:ax.set_xlabel('Successful M updates');ax.legend();ax.grid(alpha=.2)
  axs[0].set_ylabel('Tiny TP/100');axs[1].set_ylabel('Nodule TP/20');fig.savefig(RD/'mixed_learning_curves.png',dpi=160);plt.close(fig)
 lines=['# D3 — context và chi tiết','',f"**{outcome}**. Phân biệt inference và học phối hợp bằng cùng weights/canvas; mức bằng chứng **{evidence}**, trên tập train được chọn. Chưa là kết quả triển khai hoặc kiểm định độc lập.",'', '| Weights | Policy | Tiny/100 | Nodule/20 | Atrophic/152 | Hypertrophic/29 | P canvas | FP/canvas | AP50 | AP500 |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
 for r in comparison:lines.append(f"| {r['weights']} | {r['policy']} | {r['tiny_TP']} | {r['nodule_TP']} | {r['atrophic_scar_TP']} | {r['hypertrophic_scar_TP']} | {r['precision']:.4f} | {r['FP_per_canvas']:.3f} | {r['AP50']:.4f} | {r['AP500']:.4f} |")
 lines+=['',f"Quyết định trước M: {pre['decision']}; gate kết luận M: {gate}. Comparator chính A1000 A+B, bổ sung A1000 A-only đều có trong bảng; không chọn comparator yếu theo kết quả.",'','Native D2 A→A/B→B tại0/400/1000 tái lập chính xác trước NMS bổ sung. A-only trong D3 có NMS0,70 nên khác D2 native là thay policy có chủ đích; cả A-only/A+B đều dùng cùng postprocess, cap500 trước threshold. A+B dùng hai input1280 mỗi pair, gấp đôi pixels; latency và VRAM trong performance.json, CPU merge time ghi riêng. FP/canvas chưa là FP/ảnh gốc.','', '9 nodule lỗi B có6 score thấp,2 định vị,1 thiếu proposal dưới floor/cap. Ngưỡng0,05 chỉ lấy lại3/9 nhưng nodule FP native B tăng6→14, precision giảm0,667→0,517; không chọn lại threshold. Xem nodule_audit.csv/panel. D2 component losses MISSING; log M có component losses, total/gradient/assignment/scaler/criterion và exposure. Chưa chứng minh nguyên nhân B tụt quanh400 chỉ là mất context.', '',f"M {'đã chạy đủ1.000 update,1.000 A+1.000 B,2.000 input từ B0 fresh' if hasM else 'được bỏ đúng điều kiện SKIP_M_REDUNDANT'}. Lịch cân bằng mỗi pair được hash trước train; không tăng batch4 hoặc kéo dài để bù exposure. Exposure nhãn có thể khác D2 vì view chứa số nhãn khác nhau; exposure_audit.csv báo cụ thể.",'',f"Bootstrap2000 theo38 parent: tiny delta CI95 {ci['tiny']['CI95']}; parent_distribution.csv báo gains/losses. Một seed, annotation/crop có chủ đích từ train, nhiều box không phải nhiều bệnh nhân độc lập. Canonical tiny vẫn100 ID D2 dù B lớn hơn8px.",'',f"Chi phí đến lúc lập báo cáo: GPU{used('gpu')/3600:.3f}/3 giờ; CPU{used('cpu')/3600:.3f}/2 giờ; artifact{storage()['new_GiB']:.3f}/5GiB. Dữ liệu cũ/serving được bảo toàn, không val/test và không V5.",'','Panel transition theo thứ tự tiny→nodule→sẹo→ID đã tạo; cần review trực tiếp trước handoff.','', 'Bước tiếp theo: '+action]
 (RD/'FINAL_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8');(RD/'NEXT_ACTION.md').write_text('# Một bước tiếp theo\n\n'+action+'\n\nNếu pilot được phép theo gate: chỉ một detector B0, không dùng checkpoint học thuộc làm initialization/candidate; full context và grid768 không nhìn GT; khóa parent sampling, pixels/VRAM/latency/overlap/NMS/cap trước chấm; FP trên ảnh gốc sau merge. Tách weights cố định/đổi inference khỏi inference cố định/đổi weights. Giữ source gate V3.1/V4: recall+0.02,small+0.02,P+0.01,FP giảm5%, nodule/hypertrophic recall không giảm, atrophic giảm≤0.01, protected P giảm≤0.02, macro acne/F1/AP không giảm; cùng policy ngưỡng. Val đã dùng nhiều vòng và không là kiểm định selfie độc lập.\n',encoding='utf8')
 task(8,'IN_PROGRESS','comparison, transitions, decision, bootstrap and panels ready; visual review pending');write_json(RD/'handoff.json',dict(at=now(),status='RESULTS_READY_PENDING_VISUAL_REVIEW',outcome=outcome,pre_M_decision=pre['decision']))
 print('D3 RESULTS READY',outcome,flush=True)
if __name__=='__main__':main()
