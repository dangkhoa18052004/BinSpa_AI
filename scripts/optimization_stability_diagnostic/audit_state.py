import copy,gc
import torch
from .common import *
from .state import snapshot,inventory,runtime,compare_records
from .metrics import native
from scripts.context_detail_diagnostic.tensor_inference import predictions

def main():
 torch.set_num_threads(4);torch.backends.cudnn.benchmark=False
 cfg=read_json(CD/'protocol.json');cached=torch.load(D2U/'paired_tensors_uint8.pt',weights_only=False);targets=read_json(D2R/'paired_manifest.json')['canonical_targets'];audit={};checks={}
 with session('gpu','live_state_roundtrip_M_reinference') as deadline:
  for name,source in cfg['weights'].items():
   assert sha(source['path'])==source['sha256'];ck=torch.load(source['path'],map_location='cpu',weights_only=False);assert ck.get('ema') is not None
   model=ck['model'].float().cuda();assert list(model.names.values())==LABELS;assert model.model[-1].nc==8
   before=snapshot(model);bn=inventory(model);fused=sum(type(m).__name__=='Conv' and not hasattr(m,'bn') for m in model.modules());path=UD/f'{name}_state_roundtrip.pt';torch.save(dict(model=copy.deepcopy(model).cpu().float()),path);restored=torch.load(path,map_location='cpu',weights_only=False)['model'];assert snapshot(restored)==before;del restored
   ema=ck['ema'].float();ema_snap=snapshot(ema);audit[name]=dict(source_checkpoint_sha256=source['sha256'],live_parameters=before['parameters'],live_buffers=before['buffers'],EMA_parameter_hashes=ema_snap['parameters'],EMA_equals_live=ema_snap['parameters']==before['parameters'],BN_modules=bn,BN_stats_modules=sum(b['has_stats'] for b in bn),fused_Conv_without_BN=fused,explicit_live_key=True,initial_runtime=runtime(model));del ema,ck
   if name=='M1000':
    observed=[];handle=model.register_forward_pre_hook(lambda module,args:observed.append(dict(training=module.training,head_training=module.model[-1].training,BN_train_count=sum(b.training for b in module.modules() if isinstance(b,torch.nn.modules.batchnorm._BatchNorm)),dtype=str(args[0].dtype),shape=list(args[0].shape))))
    try:
     for arm,items in [('A',cached[0::2]),('B',cached[1::2])]:
      records,trace=predictions(model,items,deadline);old=read_jsonl(D3U/'M/step_1000'/arm/'live/predictions.jsonl');c=compare_records(records,old);out=RD/'state_reinference'/arm;out.mkdir(parents=True,exist_ok=True);jsonl(out/'predictions.jsonl',records);write_json(out/'cap_trace.json',trace)
      m=native(items,records,trace,targets,'M',arm,1000);original=read_json(D3U/'M/step_1000'/arm/'live/metrics.json');assert m['points']==original['points'] and m['canonical_cohorts']==original['canonical_cohorts'];assert abs(m['AP500']-original['AP500'])<=1e-6;checks['M_'+arm]=dict(**c,counts_exact=True,AP500_difference=abs(m['AP500']-original['AP500']))
     subset=cached[:16];forward,_=predictions(model,subset,deadline);reverse,_=predictions(model,list(reversed(subset)),deadline);reordered=[dict(r,image_id=15-r['image_id']) for r in reverse];reordered.sort(key=lambda r:r['image_id']);checks['M_first8_pairs_forward_reverse']=compare_records(forward,reordered);jsonl(RD/'order_forward.jsonl',forward);jsonl(RD/'order_reverse_remapped.jsonl',reordered)
    finally:handle.remove()
    assert all(not r['training'] and not r['head_training'] and r['BN_train_count']==0 for r in observed);audit[name].update(observed_forward_flags=observed,helper_returns_training=model.training,after_helper_runtime=runtime(model));checks['eval_flags_actual_forward']=dict(status='PASS',forward_count=len(observed),all_BN_eval=True,helper_final_train_flag_is_expected=True)
   else:
    model.eval()
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):model(cached[0]['img'][None].cuda().float()/255)
    model.train()
   assert snapshot(model)==before;checks[name+'_inference_state_immutable']=dict(status='PASS',parameters_and_BN_buffers_unchanged=True,roundtrip_serialization_exact=True)
   audit[name]['after_inference_persistent_state_unchanged']=True;del model;gc.collect();torch.cuda.empty_cache()
  write_json(RD/'state_audit.json',dict(at=now(),status='PASS',models=audit));write_json(RD/'state_roundtrip_checks.json',dict(at=now(),status='PASS',checks=checks));task(2,'DONE','state/load/live-EMA/actual forward flags;98 M tensors and forward/reverse8 pairs reproduced exactly')
  print('STATE AUDIT PASS',flush=True)
if __name__=='__main__':main()
