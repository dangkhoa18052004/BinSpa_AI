"""Check exact exposure/order/state plus live/EMA checkpoint inference roundtrip."""
import gc
import torch
from ultralytics import YOLO
from .common import *
from .inference import predictions
from scripts.optimization_stability_diagnostic.state import snapshot,compare_records

def main():
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False
    assert read_json(RD/'pre_L_decision.json')['decision']=='RUN_L'
    manifest=read_json(UD/'L/run_manifest.json');assert manifest['status']=='COMPLETE'
    trace=read_jsonl(UD/'L/loss_trace.jsonl');oldtrace=read_jsonl(D3U/'M/loss_trace.jsonl');order=read_json(D3C/'mixed_order.json')['schedule']
    assert len(trace)==1000 and [r['step'] for r in trace]==list(range(1,1001))
    assert all(r['pair_indices']==o['pairs'] and r['views']==o['views'] and r['cache_indices']==[2*p+(0 if v=='A' else 1) for p,v in zip(o['pairs'],o['views'])] for r,o in zip(trace,order))
    assert sum(v=='A' for r in trace for v in r['views'])==sum(v=='B' for r in trace for v in r['views'])==1000
    assert all(a['GT_batch']==b['GT_batch'] for a,b in zip(trace,oldtrace));assert sum(r['GT_batch'] for r in trace)==57717
    assert max(r['skips'] for r in trace)==manifest['skipped_steps']==0
    for k in ['loss','gradient_norm','GT_batch','assignments','scale','native_updates','native_o2m','loss_components']:assert trace[0][k]==oldtrace[0][k],k
    assert len(list((UD/'L').glob('step_*/A/live/metrics.json')))==len(list((UD/'L').glob('step_*/B/live/metrics.json')))==21
    for arm in ['A','B']:assert len(list((UD/'L').glob(f'step_*/{arm}/EMA/metrics.json')))==3
    lock=read_json(RD/'training_lock.json')
    for p,h in lock['hashes'].items():assert sha(p)==h
    for p,h in read_json(RD/'baseline_manifest.json')['hashes'].items():assert sha(p)==h
    for p,h in manifest['checkpoints'].items():assert sha(UD/'L'/p)==h
    ck=torch.load(UD/'L/checkpoint_1000.pt',map_location='cpu',weights_only=False);last=torch.load(UD/'L/last.pt',map_location='cpu',weights_only=False)
    assert ck['step']==last['step']==1000 and ck['criterion']['updates']==last['criterion']['updates']==20
    assert ck['protocol_sha256']==sha(CD/'protocol.json')
    assert all(g['lr']==.0001 and g['weight_decay']==0 and tuple(g['betas'])==(.9,.999) and g['eps']==1e-8 for g in ck['optimizer']['param_groups'])
    assert snapshot(ck['model'])==snapshot(last['model']) and snapshot(ck['ema'])==snapshot(last['ema'])
    initial=YOLO(str(WEIGHTS)).model.float();initial_buffers=dict(initial.named_buffers());final_buffers=dict(ck['model'].named_buffers())
    counters={n:int(v)-int(initial_buffers[n]) for n,v in final_buffers.items() if n.endswith('num_batches_tracked')}
    assert len(counters)==114 and set(counters.values())=={1000},set(counters.values())
    del last,initial
    cache=torch.load(D2U/'paired_tensors_uint8.pt',weights_only=False);checks={}
    with session('gpu','L_final_live_EMA_roundtrip_certification') as deadline:
        for view,key in [('live','model'),('EMA','ema')]:
            model=ck[key].float().cuda();before=snapshot(model)
            for offset,arm in enumerate(['A','B']):
                records,_=predictions(model,cache[offset::2],deadline)
                checks[view+'_'+arm]=compare_records(records,read_jsonl(UD/'L/step_1000'/arm/view/'predictions.jsonl'))
            assert snapshot(model)==before;del model;gc.collect();torch.cuda.empty_cache()
        count=protected_check()
    write_json(RD/'run_verification.json',dict(at=now(),status='PASS',actual_updates=1000,native_updates=20,A_inputs=1000,B_inputs=1000,
        skipped_steps=0,order_exact=True,GT_exposures=57717,nodule_one2one_positive_assignments=sum(r['assignments']['one2one']['per_class'][4] for r in trace),
        first_update_matches_historical_M_loss_gradient_assignments_exact=True,BN_counter_deltas=counters,BN_calibration_on_L=False,
        final_live_EMA_roundtrip=checks,checkpoint_hashes_PASS=True,optimizer_LR_only_change=True,protected_files=count,
        baseline_immutable=True,source_protocol_immutable=True,old_reports_immutable=True,V5_started=False,serving_changed=False))
    print('L VERIFICATION PASS',flush=True)

if __name__=='__main__':main()
