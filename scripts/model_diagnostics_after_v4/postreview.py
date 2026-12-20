"""Completed-run verification and descriptive figures; no threshold selection."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import *
from scripts.skin_multicondition_v4.cache import Cache
from scripts.skin_multicondition_v1.recall_recovery import capped

def main():
 checks={};fig,axs=plt.subplots(1,2,figsize=(11,4),layout='constrained')
 for name in ['M2','M16']:
  p=UD/name/'result.json'
  if not p.exists():continue
  r=read_json(p);hist=r['checks'];assert r['actual_optimizer_updates']<= (500 if name=='M2' else 1000)
  assert hist[-1]['native_updates']==hist[-1]['step']//50
  assert sha(UD/name/'last.pt')==r['checkpoint_sha256']
  if r['status']=='FIT':assert len(hist)>=2 and hist[-1]['passes'] and hist[-2]['passes']
  for h in hist:
   assert all(m['TP']+m['FN']==m['GT'] for m in h['points'].values())
  axs[0].plot([h['step'] for h in hist],[h['AP50'] for h in hist],marker='o',label=name)
  axs[1].plot([h['step'] for h in hist],[h['points']['0.1']['recall'] for h in hist],marker='o',label=name+' recall')
  axs[1].plot([h['step'] for h in hist],[h['points']['0.1']['precision'] for h in hist],ls='--',label=name+' precision')
  last=hist[-1];checks[name]=dict(status=r['status'],updates=r['actual_optimizer_updates'],skipped=r['skipped_steps'],AP50=last['AP50'],AP500=last['AP500'],points={t:{k:m[k] for k in ['TP','FP','FN','GT','recall','precision']} for t,m in last['points'].items()},per_class=last['points']['0.1']['per_class'],per_size=last['points']['0.1']['per_size'])
 for ax in axs:ax.set(xlabel='Actual optimizer updates',ylim=(0,1.02));ax.grid(alpha=.2);ax.legend()
 axs[0].set_ylabel('AP50 on memorized tensors');axs[1].set_ylabel('Metric at fixed threshold0.10')
 fig.savefig(RD/'memorization_curves.png',dpi=160);plt.close(fig)
 protocol=read_json(CD/'protocol.json');pr={};fig,axes=plt.subplots(2,4,figsize=(13,6),layout='constrained')
 with session('cpu','postreview_PR'):
  for name in ['B0','R0']:
   for split in ['train','val']:
    coco=read_json(DATA/'coco'/f'{split}.json');records=read_jsonl(RD/'train_eval'/name/'predictions.jsonl') if split=='train' else capped(read_jsonl(protocol['models'][name]['val_predictions']),500)
    cache=Cache(coco,records);gt,_=cache.denominators(cache.ids)
    for k in range(8):
     events=sorted([e for e in cache.events if e['cls']==k],key=lambda e:-e['score']);tp=np.cumsum([e['TP'] for e in events]);scores=np.array([e['score'] for e in events]);ends=np.r_[np.flatnonzero(np.diff(scores)!=0),len(events)-1] if events else np.array([],dtype=int)
     recall=tp[ends]/gt[k] if gt[k] else np.zeros(len(ends));precision=tp[ends]/(ends+1)
     # Keep score groups together; uniformly thin plotted curve only, no fitting/selection.
     indices=np.unique(np.linspace(0,max(0,len(ends)-1),min(300,len(ends))).astype(int)) if len(ends) else []
     rr=recall[indices];pp=precision[indices];pr[f'{name}_{split}_{LABELS[k]}']=dict(GT=int(gt[k]),recall=rr.tolist(),precision=pp.tolist(),scope='descriptive score sweep, no thresholds selected')
     axes.flat[k].plot(rr,pp,label=name+' '+split)
  for k,ax in enumerate(axes.flat):ax.set(title=LABELS[k],xlabel='Recall',ylabel='Precision',xlim=(0,1),ylim=(0,1));ax.grid(alpha=.2)
  axes.flat[0].legend(fontsize=7);fig.savefig(RD/'train_val_PR.png',dpi=160);plt.close(fig);write_json(RD/'descriptive_PR_curves.json',pr)
 protected=protected_check();manifest=read_json(RD/'memorization_manifest.json');assert sha(UD/'fixed_tensors.pt')==manifest['tensor_cache_sha256']
 write_json(RD/'postreview_verification.json',dict(at=now(),status='PASS',protected_files_verified=protected,memorization=checks,tensor_cache_immutable=True,PR_used_for_threshold_selection=False))
 report=RD/'FINAL_REPORT.md';text=report.read_text(encoding='utf8');text+='\nĐối chiếu sau hoàn tất: postreview_verification.json; đồ thị memorization_curves.png và train_val_PR.png. PR chỉ mô tả, không chọn lại ngưỡng. Lỗi clip box ban đầu thuộc helper D1, xảy ra trước update M2 đầu tiên; đã sửa để khớp bước clip chuẩn và giữ log cũ. Không có bằng chứng từ lỗi này rằng training V4 bị lỗi.\n';report.write_text(text,encoding='utf8')
 handoff=read_json(RD/'handoff.json');handoff.update(report_sha256=sha(report),postreview_sha256=sha(RD/'postreview_verification.json'));write_json(RD/'handoff.json',handoff)
 print('POSTREVIEW PASS',checks,flush=True)
if __name__=='__main__':main()
