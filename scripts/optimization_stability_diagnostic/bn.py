import copy,gc
import torch
from .common import *
from .state import snapshot,inventory,runtime,eligible
from .metrics import native,save_canvas
from scripts.context_detail_diagnostic.tensor_inference import predictions

def main():
 torch.set_num_threads(4);torch.backends.cudnn.benchmark=False
 assert read_json(RD/'state_audit.json')['status']=='PASS' and read_json(RD/'reproduction.json')['status']=='PASS'
 cfg=read_json(CD/'protocol.json');cache=torch.load(D2U/'paired_tensors_uint8.pt',weights_only=False);targets=read_json(D2R/'paired_manifest.json')['canonical_targets'];order=read_json(CD/'bn_order.json')['batches'];manifests=[];diffs={};summary=[]
 with session('gpu','single_BN_calibration_recipe') as deadline:
  for name,source in cfg['weights'].items():
   assert sha(source['path'])==source['sha256'];original=torch.load(source['path'],map_location='cpu',weights_only=False)['model'].float().cuda();original_snapshot=snapshot(original);clone=copy.deepcopy(original).float();bn=eligible(clone)
   if not bn:manifests.append(dict(model=name,status='SKIPPED_NOT_APPLICABLE',reason='No existing BN with actual tracked running stats'));del original,clone;gc.collect();torch.cuda.empty_cache();continue
   before=snapshot(clone);before_inventory=inventory(clone);runtime_before=runtime(clone);momenta={n:m.momentum for n,m in bn.items()};clone.eval()
   for m in bn.values():m.reset_running_stats();m.momentum=None;m.train()
   observed=[]
   with torch.no_grad(),torch.autocast('cuda',enabled=False):
    for step,indices in enumerate(order):
     assert time.monotonic()<deadline-30,'INCOMPLETE_BUDGET BN pass'
     assert not clone.training and not clone.model[-1].training
     assert all(not m.training for m in clone.modules() if not isinstance(m,torch.nn.modules.batchnorm._BatchNorm))
     x=torch.stack([cache[i]['img'] for i in indices]).cuda().float()/255;clone(x);observed.append(dict(step=step+1,indices=indices,input_dtype=str(x.dtype),head_training=clone.model[-1].training,BN_training=sum(m.training for m in bn.values())))
   assert len(observed)==49 and all(int(m.num_batches_tracked)==49 for m in bn.values())
   for n,m in bn.items():m.momentum=momenta[n]
   clone.eval();after=snapshot(clone);assert before['parameters']==after['parameters'];changed=[n for n,v in before['buffers'].items() if after['buffers'][n]!=v];allowed={f'{n}.{suffix}' for n in bn for suffix in ['running_mean','running_var','num_batches_tracked']};assert all(n in allowed for n in changed);assert snapshot(original)==original_snapshot;assert all(p.grad is None for p in clone.parameters())
   diffs[name]=dict(status='PASS',learned_parameters_equal=True,original_immutable=True,changed_persistent_buffers=changed,before_buffers=before['buffers'],after_buffers=after['buffers'],BN_before=before_inventory,BN_after=inventory(clone),runtime_before=runtime_before,runtime_after=runtime(clone),runtime_cache_is_not_learned_state=True)
   save=copy.deepcopy(clone).cpu().float();torch.save(dict(model=save,source_checkpoint_sha256=source['sha256'],BN_recipe_sha256=sha(CD/'protocol.json')),UD/f'{name}_BN.pt');del save
   manifests.append(dict(model=name,status='DONE',source_sha256=source['sha256'],BN_modules=len(bn),forwards=49,observed=observed,only_running_buffers_changed=True,model_path=str(UD/f'{name}_BN.pt'),model_sha256=sha(UD/f'{name}_BN.pt')))
   native_records={}
   for arm,items in [('A',cache[0::2]),('B',cache[1::2])]:
    out=RD/'native'/f'{name}_BN_{arm}';out.mkdir(parents=True,exist_ok=True);state_before_eval=snapshot(clone);records,trace=predictions(clone,items,deadline);assert snapshot(clone)==state_before_eval
    # Helper returns train(), but calibration never uses that helper and evaluation always starts eval().
    native_records[arm]=records;jsonl(out/'predictions.jsonl',records);write_json(out/'cap_trace.json',trace);m=native(items,records,trace,targets,name+'_BN',arm,1000);write_json(out/'metrics.json',m);summary.append(dict(model=name,variant='BN',domain=arm,AP50=m['AP50'],AP500=m['AP500'],precision=m['points']['0.1']['precision'],FP=m['points']['0.1']['FP_per_crop'],**{g+'_TP':m['canonical_cohorts'][g]['TP'] for g in ['tiny','nodule','atrophic_scar','hypertrophic_scar']}))
   assert snapshot(original)==original_snapshot;del original,clone;gc.collect();torch.cuda.empty_cache()
   results=save_canvas(name+'_BN',native_records['A'],native_records['B'])
   for policy,m in results.items():summary.append(dict(model=name,variant='BN',domain=policy,AP50=m['AP50'],AP500=m['AP500'],precision=m['points']['0.1']['precision'],FP=m['points']['0.1']['FP_per_canvas'],**{g+'_TP':m['cohorts'][g]['TP'] for g in ['tiny','nodule','atrophic_scar','hypertrophic_scar']}))
   print('BN DONE',name,results['A+B']['cohorts'],flush=True)
  write_json(RD/'bn_manifest.json',dict(at=now(),recipe_sha256=sha(CD/'protocol.json'),schedule_sha256=sha(CD/'bn_order.json'),models=manifests,calibration_labels_used=False));write_json(RD/'bn_state_diff.json',dict(at=now(),status='PASS',models=diffs));write_csv(RD/'bn_results.csv',summary,list(summary[0]));task(4,'DONE','Exactly one49-batch FP32 BN pass/model; immutable parameters/original, buffers verified; native and canvas scores')
if __name__=='__main__':main()
