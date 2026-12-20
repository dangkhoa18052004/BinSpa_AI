import torch
from .common import *
def main():
 assert read_json(RD/'transition_visual_review.json')['status']=='REVIEWED'
 decision=read_json(RD/'decision.json');pre=read_json(RD/'pre_M_decision.json');verification={}
 if pre['decision']=='RUN_M':
  m=read_json(UD/'M/run_manifest.json');trace=read_jsonl(UD/'M/loss_trace.jsonl');order=read_json(CD/'mixed_order.json')['schedule']
  assert m['status']=='COMPLETE' and m['actual_optimizer_updates']==1000 and len(trace)==1000 and [r['step'] for r in trace]==list(range(1,1001))
  assert all(r['pair_indices']==o['pairs'] and r['views']==o['views'] for r,o in zip(trace,order));assert sum(v=='A' for r in trace for v in r['views'])==1000 and sum(v=='B' for r in trace for v in r['views'])==1000
  for f,h in m['checkpoints'].items():assert sha(UD/'M'/f)==h
  ck=torch.load(UD/'M/checkpoint_1000.pt',map_location='cpu',weights_only=False);assert ck['step']==1000 and ck['criterion']['updates']==20 and ck['protocol_sha256']==sha(CD/'protocol.json')
  assert all(g['lr']==.001 and g['weight_decay']==0 for g in ck['optimizer']['param_groups']);verification.update(actual_updates=1000,A_inputs=1000,B_inputs=1000,native_updates=20,skipped_steps=m['skipped_steps'],peak_reserved_GiB=m['peak_reserved_GiB'],mixed_order_exact=True,checkpoints_hash_PASS=True)
 for p,h in read_json(RD/'input_manifest.json')['input_hashes'].items():assert sha(p)==h
 for p,h in read_json(RD/'training_lock.json')['hashes'].items() if pre['decision']=='RUN_M' else []:assert sha(p)==h
 assert read_json(RD/'protocol_lock.json')['sha256']==sha(CD/'protocol.json');protected=protected_check();write_json(RD/'run_verification.json',dict(at=now(),status='PASS',protected_files=protected,verification=verification))
 p=RD/'FINAL_REPORT.md';text=p.read_text(encoding='utf8').replace('cần review trực tiếp trước handoff','đã review trực tiếp trước handoff');text+='\nĐã kiểm tra ảnh thật cho9 nodule và panel chuyển trạng thái đã khóa; review trong transition_visual_review.json/nodule_visual_review.json. Không tự sửa annotation hoặc threshold.\n'
 performance=read_json(RD/'performance.json')['results'];text+='\n| Weights | A-only forward p50/p95 ms | A+B forward p50/p95 ms | Peak reserved GiB |\n|---|---|---|---:|\n'
 for name,r in performance.items():text+=f"| {name} | {r['A_only_forward_ms']['p50']:.2f}/{r['A_only_forward_ms']['p95']:.2f} | {r['AplusB_forward_ms']['p50']:.2f}/{r['AplusB_forward_ms']['p95']:.2f} | {r['peak_reserved_GiB']:.3f} |\n"
 text+='\nLatency chỉ forward trên49 tensor cached sau10 warmup; chưa gồm decode/H2D/CPU NMS/JSON. Không là latency triển khai. A+B dùng98 input so49 A-only. Merge times và NMS/cap losses trong canvas/*/metrics.json và merge_trace.json; target_error_details.csv tách score, NMS, cap và định vị.\n'
 text+=f"\nTài nguyên cuối: GPU{used('gpu')/3600:.4f}/3 giờ, CPU{used('cpu')/3600:.4f}/2 giờ, artifact{storage()['new_GiB']:.3f}/5GiB. Đã verify{protected} file bảo vệ; không infer val/test, không thêm dataset, không thay serving hoặc chạy V5.\n";p.write_text(text,encoding='utf8')
 task(8,'DONE','comparison, transitions, decision, panels directly reviewed; error details and bootstrap verified');task(9,'DONE','FINAL_REPORT; NEXT_ACTION; RUNBOOK; handoff')
 decision.update(status='COMPLETE_DIAGNOSTIC_ROUND',visual_review_sha256=sha(RD/'transition_visual_review.json'));write_json(RD/'decision.json',decision)
 write_json(RD/'handoff.json',dict(at=now(),status='COMPLETE_DIAGNOSTIC_ROUND',outcome=decision['outcome'],evidence_quality=decision['evidence_quality'],pre_M_decision=pre['decision'],M_verification=verification,protected_files_verified=protected,final_report_sha256=sha(p),protocol_sha256=sha(CD/'protocol.json'),GPU_hours=used('gpu')/3600,CPU_hours=used('cpu')/3600,storage=storage(),active_serving_changed=False,V5_started=False))
 write_json(RD/'queue_state.json',dict(at=now(),status='COMPLETE',outcome=decision['outcome']));print('D3 COMPLETE',decision['outcome'],flush=True)
if __name__=='__main__':main()
