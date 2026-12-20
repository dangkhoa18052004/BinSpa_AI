import shutil
from .common import *
def main():
 import torch,ultralytics
 for p in [RD,CD,UD]:p.mkdir(parents=True,exist_ok=True)
 assert not (CD/'protocol.json').exists(),'Already locked'
 with session('cpu','preflight_lock_reproduction'):
  h=read_json(D2R/'protected_files.json')['hashes']
  for root in [ROOT/'reports/small_lesion_scale_diagnostic',ROOT/'configs/small_lesion_scale_diagnostic',ROOT/'runs/small_lesion_scale_diagnostic',ROOT/'scripts/small_lesion_scale_diagnostic',ROOT/'scripts/small_lesion_scale_diagnostic_shifted']:
   for p in root.rglob('*'):
    if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc':h[str(p)]=sha(p)
  write_json(RD/'protected_files.json',dict(at=now(),hashes=h));write_json(RD/'preflight.json',dict(at=now(),GPU=command(['nvidia-smi']),storage=storage(1.2),torch=torch.__version__,ultralytics=ultralytics.__version__,plan_sha256=sha(PLAN),single_agent=True))
  assert sha(WEIGHTS)=='fcf6a55130ff32db9ec92594f87f5eba4e6ced9725d7619e9b749add7c00709d';assert read_json(D2R/'handoff.json')['status']=='COMPLETE_DIAGNOSTIC_ROUND'
  for path,digest in read_json(D2R/'training_lock.json')['hashes'].items():assert sha(path)==digest,path
  files=[D2R/f for f in ['paired_manifest.json','tensor_manifest.json','geometry_checks.json','evaluation_checks.json','training_lock.json','run_verification.json']]+[D2U/'paired_tensors_uint8.pt',D2C/'pair_order.json']
  for arm in ['A','B']:
   m=read_json(D2U/arm/'run_manifest.json');assert m['status']=='COMPLETE' and m['actual_optimizer_updates']==1000
   for step in [400,1000]:p=D2U/arm/f'checkpoint_{step}.pt';assert sha(p)==m['checkpoints'][p.name];files.append(p)
  inputs={str(p):sha(p) for p in files};manifest=read_json(D2R/'paired_manifest.json');assert len(manifest['pairs'])==49;assert sum(t['tiny_A'] for t in manifest['canonical_targets'])==100
  cfg=dict(at=now(),plan_sha256=sha(PLAN),weights=dict(B0=dict(path=str(WEIGHTS),sha256=sha(WEIGHTS),view='frozen B0 bundle'),A1000=dict(path=str(D2U/'A/checkpoint_1000.pt'),sha256=sha(D2U/'A/checkpoint_1000.pt'),view='checkpoint model key LIVE, never EMA'),B1000=dict(path=str(D2U/'B/checkpoint_1000.pt'),sha256=sha(D2U/'B/checkpoint_1000.pt'),view='checkpoint model key LIVE, never EMA')),input_hashes=inputs,classes=LABELS,thresholds=[.05,.1,.25],primary_threshold=.1,floor=.001,native_cap=2000,view_cap=500,canvas_cap=500,NMS=dict(class_aware=True,IoU=.7,stable_tie='score desc, A beforeB, original prediction index'),canvas='source-coordinate window A; invert actual padding/scale metadata; GT onlyA; all valid annotations before canonical subset',native_reproduction='D2 predictions/metrics/traces at0/400/1000, no additional NMS',run_M=dict(enabled='only after fixed pre_M_decision',initializer='B0',updates=1000,inputs=2000,viewA=1000,viewB=1000,seed=2026,LR=.001,weight_decay=0,microbatch=2,effective_batch=2,gradient_clip=10,AMP_init_scale=1024,growth_interval=1000000,native_epochs=20,criterion_update_every=50,quality_early_stop=False),mixed_view_order='choose orientation minimizing sum absolute per-pair cumulative A/B imbalance after batch; tie alternate orientation by update index; seed2026 initial parity0',milestones=list(range(0,1001,50)),EMA_milestones=[0,400,1000],budget=dict(GPU_seconds=10800,CPU_seconds=7200,artifact_GiB=5,reserve_GiB=10),gates_preM=dict(tiny_TP=95,nodule_TP=20,atrophic_TP=150,hypertrophic_TP=28,P_drop=0,FP_increase=0),gates_M=dict(tiny_TP_gain=5,nodule_TP=20,atrophic_TP_floor=150,hypertrophic_TP_floor=28,P_drop=.01,FP_relative_increase=.05),panel='9 D2B nodule errors; then first12 state-changing targets sorted tiny,nodule,scars,others then annotation_id',bootstrap=dict(repeats=2000,seed=2026,unit='source parent'),no_val_test=True,no_serving_change=True,no_V5=True)
  write_json(CD/'protocol.json',cfg);write_json(RD/'input_manifest.json',cfg);write_json(RD/'protocol_lock.json',dict(at=now(),sha256=sha(CD/'protocol.json'),before_cross_inference_and_M=True));task(0,'DONE','preflight/protected_files');task(1,'DONE','input_manifest; protocol locked; live model key explicit')
  cached=torch.load(D2U/'paired_tensors_uint8.pt',weights_only=False)
  from scripts.small_lesion_scale_diagnostic_shifted.evaluation import make_coco,evaluate
  results=[]
  for arm in ['A','B']:
   coco=make_coco(cached[0::2] if arm=='A' else cached[1::2])
   for step in [0,400,1000]:
    root=D2U/arm/f'step_{step:04}/live';original=read_json(root/'metrics.json');assert sha(root/'predictions.jsonl')==original['predictions_sha256'];r=evaluate(coco,read_jsonl(root/'predictions.jsonl'),read_json(root/'cap_trace.json'),manifest['canonical_targets'],arm,step)
    assert r['points']==original['points'] and r['canonical_cohorts']==original['canonical_cohorts'] and r['targets']==original['targets'];assert abs(r['AP500']-original['AP500'])<=1e-6
    results.append(dict(arm=arm,step=step,status='PASS',predictions_sha256=sha(root/'predictions.jsonl'),counts_exact=True,AP500=r['AP500'],metrics_sha256=sha(root/'metrics.json'),trace_sha256=sha(root/'cap_trace.json')))
  write_json(RD/'reproduction.json',dict(at=now(),status='PASS',results=results));task(2,'DONE','Six native D2 cells at0/400/1000 exactly reproduced')
  print('D3 PREPARED REPRODUCTION PASS',flush=True)
if __name__=='__main__':main()
