"""Fixed-step paired comparison and selected-source diagnostic handoff."""
from collections import Counter
import numpy as np
import torch
from PIL import Image,ImageDraw
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import *

def load(arm,step,view='live'):return read_json(UD/arm/f'step_{step:04}'/view/'metrics.json')

def main():
 assert all(read_json(UD/a/'run_manifest.json')['status']=='COMPLETE' for a in ['A','B'])
 for a in ['A','B']:
  m=read_json(UD/a/'run_manifest.json');assert m['actual_optimizer_updates']==1000
  for f,h in m['checkpoints'].items():assert sha(UD/a/f)==h
 cfg=read_json(CD/'protocol.json');coverage=read_json(RD/'coverage.json');paired=[];summary=[];classes=[];errors=[];parents=[];cohortrows=[]
 for step in [0,400,1000]:
  aa,bb=load('A',step),load('B',step);bmap={t['annotation_id']:t for t in bb['targets']};assert len(bmap)==len(bb['targets'])
  for a in aa['targets']:
   b=bmap[a['annotation_id']];assert a['parent_id']==b['parent_id'] and a['pair_id']==b['pair_id'] and a['tiny_A']==b['tiny_A']
   paired.append(dict(annotation_id=a['annotation_id'],pair_id=a['pair_id'],parent_id=a['parent_id'],class_id=a['class_id'],tiny_A=a['tiny_A'],full1280_tiny=a['full1280_tiny'],side_A=a['side_A'],side_B=a['side_B'],step=step,A_TP=a['TP'],B_TP=b['TP'],A_raw_TP=a['raw_correct_TP'],B_raw_TP=b['raw_correct_TP'],A_localization_TP=a['localization_TP'],B_localization_TP=b['localization_TP'],A_score=a['matched_score'],B_score=b['matched_score'],A_IoU=a['matched_IoU'],B_IoU=b['matched_IoU'],A_error=a['error'],B_error=b['error']))
  for arm,r in [('A',aa),('B',bb)]:
   for threshold,m in r['points'].items():summary.append(dict(arm=arm,step=step,view='live',threshold=threshold,TP=m['TP'],FP=m['FP'],FN=m['FN'],GT=m['GT'],recall=m['recall'],precision=m['precision'],FP_per_crop=m['FP_per_crop'],AP50=r['AP50'],AP500=r['AP500']))
   for k,p in enumerate(r['points']['0.1']['per_class']):
    target=[t for t in r['targets'] if t['class_id']==k];classes.append(dict(arm=arm,step=step,**p,canonical_GT=len(target),canonical_TP=sum(t['TP'] for t in target)))
   for group,co in r['canonical_cohorts'].items():
    rr=[t for t in r['targets'] if group=='all' or (t['tiny_A'] if group=='tiny' else t['class_id']==LABELS.index(group))]
    ct=Counter(t['error'] for t in rr)
    for kind,n in ct.items():errors.append(dict(arm=arm,step=step,cohort=group,error=kind,GT_count=n))
    cohortrows.append(dict(arm=arm,step=step,cohort=group,**co))
  for pid in sorted({r['parent_id'] for r in paired if r['step']==step}):
   rr=[r for r in paired if r['step']==step and r['parent_id']==pid and r['tiny_A']]
   if rr:parents.append(dict(step=step,parent_id=pid,tiny_GT=len(rr),A_TP=sum(r['A_TP'] for r in rr),B_TP=sum(r['B_TP'] for r in rr),delta_recall=(sum(r['B_TP'] for r in rr)-sum(r['A_TP'] for r in rr))/len(rr)))
 for filename,rows in [('paired_results.csv',paired),('view_metrics.csv',summary),('class_results.csv',classes),('error_breakdown.csv',errors),('parent_results.csv',parents),('cohort_results.csv',cohortrows)]:write_csv(RD/filename,rows,list(rows[0]))
 write_csv(RD/'step0_comparison.csv',[r for r in summary if r['step']==0],list(summary[0]))
 final=[r for r in paired if r['step']==1000];tiny=[r for r in final if r['tiny_A']];assert len(tiny)==100
 transitions={}
 for group,rr in [('tiny',tiny),('all',final)]:transitions[group]=dict(A_wrong_B_right=sum(not r['A_TP'] and r['B_TP'] for r in rr),A_right_B_wrong=sum(r['A_TP'] and not r['B_TP'] for r in rr),both_right=sum(r['A_TP'] and r['B_TP'] for r in rr),both_wrong=sum(not r['A_TP'] and not r['B_TP'] for r in rr))
 A=load('A',1000);B=load('B',1000);delta={g:B['canonical_cohorts'][g]['recall']-A['canonical_cohorts'][g]['recall'] for g in A['canonical_cohorts']};pr=[r for r in parents if r['step']==1000];improved=sum(r['delta_recall']>0 for r in pr);median=float(np.median([r['delta_recall'] for r in pr]));protected=all(delta[g]>=-.05-1e-12 for g in ['nodule','atrophic_scar','hypertrophic_scar'])
 # Paired parent bootstrap. Same draws for all cohorts and both arms.
 ids=sorted({r['parent_id'] for r in final});rng=np.random.default_rng(2026);draws=rng.integers(0,len(ids),(2000,len(ids)));ci={}
 for group in ['tiny','nodule','atrophic_scar','hypertrophic_scar','all']:
  rr=[r for r in final if group=='all' or (r['tiny_A'] if group=='tiny' else r['class_id']==LABELS.index(group))];den=np.array([sum(r['parent_id']==p for r in rr) for p in ids]);diff=np.array([sum(int(r['B_TP'])-int(r['A_TP']) for r in rr if r['parent_id']==p) for p in ids]);dd=den[draws].sum(1);values=diff[draws].sum(1)[dd>0]/dd[dd>0];ci[group]=dict(CI95=np.quantile(values,[.025,.975]).tolist(),valid_replicates=len(values))
 write_json(RD/'paired_bootstrap.json',dict(repeats=2000,seed=2026,unit='38 source parents selected from train; not independent patients',parents=len(ids),results=ci))
 ar=A['canonical_cohorts']['tiny']['recall'];br=B['canonical_cohorts']['tiny']['recall']
 if delta['tiny']>=.1-1e-12 and improved>len(pr)/2 and protected:outcome='CROP_SIGNAL_IN_SELECTED_TRAIN_SET';next_action='Lập một pilot full-context + crop từ cùng detector, với sampling theo parent và inference grid không nhìn GT; chỉ lập protocol, chưa chạy V5.'
 elif ar>=.9 and br>=.9 and abs(delta['tiny'])<.1-1e-12:outcome='BOTH_VIEWS_FIT_NO_PRACTICAL_CROP_GAIN';next_action='Điều tra exposure và mức tối ưu của nhóm nhỏ trên toàn train; không tăng độ phân giải theo mặc định.'
 elif delta['tiny']>0 and not protected:outcome='CONTEXT_TRADEOFF';next_action='Lập một pilot phối hợp full context và crop trong cùng detector, khóa exposure và merge trước khi chạy.'
 elif ar<.9 and br<.9 and delta['tiny']<.1:outcome='UNRESOLVED_SMALL_TARGET_ERRORS';next_action='Review20 target cố định cả hai sai trong error panel và điều tra đúng nguyên nhân có bằng chứng trước khi đề xuất training mới.'
 elif delta['tiny']<0 or (delta['tiny']>0 and improved<=len(pr)/2):outcome='NO_BROAD_SUPPORT_FOR_CROP768';next_action='Giữ cách crop hiện tại; điều tra các parent gây khác biệt được nêu trong parent_results.csv.'
 else:outcome='INCONCLUSIVE';next_action='Chưa chọn hướng crop; review lỗi còn lại và trade-off lớp trong panel cố định trước khi thiết kế thử nghiệm tiếp.'
 weak=ci['tiny']['CI95'][0]<=0<=ci['tiny']['CI95'][1] or improved<=len(pr)/2
 result=dict(at=now(),status='COMPLETE_DIAGNOSTIC_ROUND',outcome=outcome,evidence_quality='WEAK_OR_MIXED' if weak else 'INITIAL_SELECTED_TRAIN_SIGNAL_SINGLE_SEED',delta=delta,transitions=transitions,tiny_parents=len(pr),improved_tiny_parents=improved,median_parent_delta=median,protected_recall_preserved=protected,bootstrap_tiny=ci['tiny'],next_action=next_action,step0_tiny_delta=load('B',0)['canonical_cohorts']['tiny']['recall']-load('A',0)['canonical_cohorts']['tiny']['recall'],learning_interaction_tiny=delta['tiny']-(load('B',0)['canonical_cohorts']['tiny']['recall']-load('A',0)['canonical_cohorts']['tiny']['recall']),manual_error_review='PENDING')
 write_json(RD/'decision.json',result)
 # Predetermined error/transition panel; original image tensor and unchanged GT with predictions.
 selection=[]
 for label,predicate,limit in [('both_wrong',lambda r:not r['A_TP'] and not r['B_TP'],20),('A_wrong_B_right',lambda r:not r['A_TP'] and r['B_TP'],8),('A_right_B_wrong',lambda r:r['A_TP'] and not r['B_TP'],8)]:
  selection.extend([dict(r,selection_group=label) for r in sorted(final,key=lambda r:r['annotation_id']) if predicate(r)][:limit])
 panel=RD/'error_panel';panel.mkdir(exist_ok=True);cache=torch.load(UD/'paired_tensors_uint8.pt',weights_only=False);preds={a:{r['image_id']:r for r in read_jsonl(UD/a/'step_1000/live/predictions.jsonl')} for a in ['A','B']}
 for j,r in enumerate(selection):
  sheet=Image.new('RGB',(1000,540),'#222222');d=ImageDraw.Draw(sheet)
  for col,arm in enumerate(['A','B']):
   item=cache[2*r['pair_id']+col];pic=Image.fromarray(item['img'].permute(1,2,0).numpy());draw=ImageDraw.Draw(pic)
   for b,aid in zip(item['bboxes'].tolist(),item['ann_id'].tolist()):
    if int(aid)==r['annotation_id']:
     x,y,w,h=b;draw.rectangle([(x-w/2)*1280,(y-h/2)*1280,(x+w/2)*1280,(y+h/2)*1280],outline='red',width=5)
   for p in preds[arm][r['pair_id']]['predictions']:
    if p['detector_score']>=.1:draw.rectangle(p['bbox_xyxy'],outline='lime',width=1)
   pic.resize((500,500)).save(panel/f'{j:02}_{arm}.jpg');sheet.paste(pic.resize((500,500)),(col*500,0));d.text((col*500,505),f"{arm} ID{r['annotation_id']} tiny={r['tiny_A']} TP={r[arm+'_TP']}",fill='white')
  sheet.save(panel/f'{j:02}_pair.jpg')
 write_json(RD/'error_panel_manifest.json',dict(rule=cfg['panel_errors'],cases=selection,GT_outline='red',predictions='green fixed0.1',clinical_confirmation=False))
 for page in range((len(selection)+5)//6):
  sheet=Image.new('RGB',(1500,840),'#222222')
  for k in range(6):
   j=page*6+k
   if j>=len(selection):break
   pic=Image.open(panel/f'{j:02}_pair.jpg');pic.thumbnail((500,420));sheet.paste(pic,((k%3)*500,(k//3)*420))
  sheet.save(panel/f'contact_{page}.jpg')
 fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
 for arm in ['A','B']:
  hist=[load(arm,s) for s in range(0,1001,50)];axes[0].plot([r['step'] for r in hist],[r['canonical_cohorts']['tiny']['recall'] for r in hist],label=arm);axes[1].plot([r['step'] for r in hist],[r['AP50'] for r in hist],label=arm)
 for ax in axes:ax.set(xlabel='Successful optimizer updates',ylim=(0,1.02));ax.legend();ax.grid(alpha=.2)
 axes[0].set_ylabel('Canonical tiny recall at0.10');axes[1].set_ylabel('AP50, all labels in each view');fig.savefig(RD/'learning_curves.png',dpi=160);plt.close(fig)
 lines=['# D2 A/B —49 pair','',f"**{outcome}**. Đây là chẩn đoán học thuộc trên tập train được chọn; chưa có kết luận chất lượng triển khai. Mức bằng chứng: {result['evidence_quality']}.",'',f"Đã train đủ1.000 update thành công mỗi nhánh từ cùng B0, seed2026 và cùng thứ tự pair;49 pair/38 parent,100 tiny cố định,20 nodule,152 sẹo lõm và29 sẹo phì đại canonical. Giữ đủ nhãn trong từng view; các lần GT xuất hiện lặp chỉ có một canonical pair. Điều chỉnh49 pair được phê duyệt15/11; kết quả thiếu coverage cũ giữ nguyên.",'', '| Step | A tiny TP/100 | B tiny TP/100 | A nodule | B nodule | A atrophic | B atrophic | A hypertrophic | B hypertrophic |','|---:|---:|---:|---|---|---|---|---|---|']
 for step in [0,400,1000]:
  a,b=load('A',step),load('B',step);vals=[step,a['canonical_cohorts']['tiny']['TP'],b['canonical_cohorts']['tiny']['TP']]
  for group in ['nodule','atrophic_scar','hypertrophic_scar']:
   for rr in [a,b]:q=rr['canonical_cohorts'][group];vals.append(f"{q['TP']}/{q['GT']}")
  lines.append('| '+' | '.join(map(str,vals))+' |')
 lines+=['',f"Tiny B−A tại1.000 update: {delta['tiny']*100:.1f} điểm phần trăm; step0: {result['step0_tiny_delta']*100:.1f}. Chênh lệch mức tăng từ step0: {result['learning_interaction_tiny']*100:.1f} điểm. Cải thiện trên{improved}/{len(pr)} parent tiny; trung vị delta theo parent{median*100:.1f} điểm. Bootstrap paired2000 lần/38 parent: CI95 tiny {ci['tiny']['CI95']}. Chỉ một seed và dữ liệu train chọn có chủ đích.",'',f"Chuyển trạng thái tiny: {transitions['tiny']}. Bảo vệ recall nodule/sẹo trong biên5 điểm: {protected}.",'','P,FP/crop,AP và TP/FP/FN/GT từng lớp ở view_metrics.csv/class_results.csv; các view khác vùng ảnh và số GT, không diễn giải FP/crop như FP/ảnh gốc. EMA được báo riêng tại các mốc0/400/1000 và không dùng chọn nhánh hoặc checkpoint.','',f"Chi phí GPU {used('gpu')/3600:.3f}/3 giờ; CPU {used('cpu')/3600:.3f}/2 giờ; tổngD2 artifact{storage()['total_D2_GiB']:.3f}/5GiB. Không mở val/test, không V5, không đổi B0/serving.",'', 'Panel lỗi theo quy tắc đã khóa: error_panel_manifest.json; review trực tiếp còn chờ trước chốt handoff. Crop thay đổi scale, context và nhãn lân cận; nội suy không sinh thêm chi tiết nguồn. Step0 crop benefit không được quy toàn bộ cho học.','', 'Hướng tiếp theo: '+next_action]
 (RD/'FINAL_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8');(RD/'NEXT_ACTION.md').write_text('# Một hướng tiếp theo\n\n'+next_action+'\n\nChỉ lập nghiên cứu/pilot tiếp theo theo bằng chứng; chưa train V5 và không thay B0. Nếu đề xuất crop pilot: phải giữ full context cho nodule/sẹo, sampling parent; inference grid không nhìn GT, khóa pixels/latency/VRAM/overlap/NMS/cap trước chạy; FP trên ảnh gốc sau merge. Áp dụng cùng policy chọn ngưỡng và gate V4/V3.1: recall+0.02,small+0.02,P+0.01,FP giảm5%, nodule/hypertrophic recall không giảm, atrophic giảm≤0.01 và protected precision giảm≤0.02; macro acne/F1/AP không giảm. Val đã dùng nhiều vòng, chưa là kiểm định selfie độc lập.\n',encoding='utf8')
 task(8,'IN_PROGRESS','paired_results/class_results/error_breakdown/learning_curves complete; fixed error panel requires direct review')
 write_json(RD/'handoff.json',dict(at=now(),status='RESULTS_READY_PENDING_VISUAL_REVIEW',decision=result,paired_training_complete=True,protocol_sha256=sha(CD/'protocol.json'),protected_files_verified=protected_check(),GPU_hours=used('gpu')/3600,CPU_hours=used('cpu')/3600))
 print('RESULTS READY',result['outcome'],flush=True)
if __name__=='__main__':main()
