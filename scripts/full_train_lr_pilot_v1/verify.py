import math
from collections import Counter
import torch
from ultralytics import YOLO
from .common import *
from scripts.optimization_stability_diagnostic.state import snapshot

def main():
    torch.set_num_threads(4)
    with session('cpu','final_run_order_exposure_state_integrity'):
        cfg=read_json(CD/'protocol.json');order=read_jsonl(CD/'order.jsonl');N=cfg['updates_per_branch'];traces={};states={};optimizer_groups={};summary={};actual_exposure=[]
        metadata=torch.load(UD/'tensors/metadata.pt',weights_only=False)
        planned=list(csv.DictReader((RD/'class_exposure.csv').open(encoding='utf8')))
        for p,h in read_json(RD/'training_lock.json')['hashes'].items():assert sha(p)==h,p
        for p,h in read_json(RD/'evaluation_lock.json')['hashes'].items():assert sha(p)==h,p
        for p,h in read_json(RD/'validation_input_lock.json')['hashes'].items():assert sha(p)==h,p
        for n in ['control','candidate']:
            folder=UD/n;m=read_json(folder/'run_manifest.json');assert m['status']=='COMPLETE' and m['actual_updates']==N and m['epochs']==20 and m['criterion_updates']==20
            rows=read_jsonl(folder/'loss_trace.jsonl');assert len(rows)==N and [r['step'] for r in rows]==list(range(1,N+1))
            assert all(r['indices']==o['indices'] and r['views']==o['views'] and r['epoch']==o['epoch'] for r,o in zip(rows,order))
            assert sum(v=='A' for r in rows for v in r['views'])==sum(v=='B' for r in rows for v in r['views'])==N
            assert all(math.isfinite(r['loss']) and math.isfinite(r['gradient_norm']) for r in rows)
            for file,h in m['checkpoints'].items():assert sha(folder/file)==h
            ck=torch.load(folder/'last.pt',map_location='cpu',weights_only=False);assert ck['step']==N and ck['criterion']['updates']==20
            assert ck['protocol_sha256']==sha(CD/'protocol.json')
            assert all(g['lr']==cfg['arms'][n] and g['weight_decay']==0 and tuple(g['betas'])==(.9,.999) and g['eps']==1e-8 for g in ck['optimizer']['param_groups'])
            optimizer_groups[n]=ck['optimizer']['param_groups'];states[n]=read_json(folder/'initial_state.json')['state'];traces[n]=rows
            initial=YOLO(str(B0)).model.float();base=dict(initial.named_buffers());final=dict(ck['model'].named_buffers())
            deltas={key:int(value)-int(base[key]) for key,value in final.items() if key.endswith('num_batches_tracked')}
            # Overflow attempts also forward BN, so successful-update count is a lower bound if skips occurred.
            assert len(deltas)==114 and set(deltas.values())=={N+m['skipped_steps']}
            export=torch.load(folder/'final_live.pt',map_location='cpu',weights_only=False)['model'].float()
            expected=ck['model'].half().float();assert snapshot(export)==snapshot(expected)
            v=read_json(RD/'validation'/n/'metrics.json');assert v['weights_sha256']==sha(folder/'final_live.pt')
            previous_skips=0;retry_events=[]
            for row in rows:
                retries=row['skips']-previous_skips
                if retries:retry_events.append(dict(successful_step=row['step'],retries=retries,indices=row['indices'],views=row['views'],GT_batch=row['GT_batch'],scale=row['scale']))
                previous_skips=row['skips']
            assert previous_skips==m['skipped_steps']
            summary[n]=dict(updates=N,A_inputs=N,B_inputs=N,GT_exposures=sum(r['GT_batch'] for r in rows),
                attempted_A_inputs=N+m['skipped_steps'],attempted_B_inputs=N+m['skipped_steps'],actual_GT_exposures=sum(r['GT_batch'] for r in rows)+sum(e['retries']*e['GT_batch'] for e in retry_events),AMP_retry_events=retry_events,
                positive_assignments_by_class={head:[sum(r['assignments'][head]['per_class'][k] for r in rows) for k in range(8)] for head in ['one2many','one2one']},
                skipped_steps=m['skipped_steps'],BN_counter_deltas=deltas,final_live_export_matches_checkpoint=True,
                peak_reserved_GiB=m['peak_reserved_GiB'],training_seconds=m['session_seconds'])
            extra=Counter()
            for event in retry_events:
                for view,index in zip(event['views'],event['indices']):
                    for cls in metadata[index]['cls'].flatten().tolist():extra[(view,LABELS[int(cls)])]+=event['retries']
            for r in planned:
                successful=int(r['GT_exposures_20epochs']);additional=extra[(r['view'],r['label'])]
                actual_exposure.append(dict(model=n,view=r['view'],label=r['label'],successful_GT_exposures=successful,retry_GT_exposures=additional,actual_GT_exposures=successful+additional))
            del ck,initial,export,expected
        assert states['control']==states['candidate']
        for groups in optimizer_groups.values():
            for g in groups:g.pop('lr')
        assert optimizer_groups['control']==optimizer_groups['candidate']
        for k in ['loss','gradient_norm','GT_batch','assignments','scale','native_updates','native_o2m','loss_components']:
            a,b=traces['control'][0][k],traces['candidate'][0][k]
            if isinstance(a,float):assert abs(a-b)<=1e-6,(k,a,b)
            else:assert a==b,k
        assert summary['control']['GT_exposures']==summary['candidate']['GT_exposures']
        exposure=list(csv.DictReader((RD/'class_exposure.csv').open(encoding='utf8')));assert sum(int(r['GT_exposures_20epochs']) for r in exposure)==summary['control']['GT_exposures']
        assert read_json(RD/'B0_reproduction.json')['status']=='PASS'
        count=protected_check()
        write_csv(RD/'actual_class_exposure.csv',actual_exposure,list(actual_exposure[0]))
        write_json(RD/'run_verification.json',dict(at=now(),status='PASS',runs=summary,initial_states_exact=True,first_update_parity=True,
            only_optimizer_LR_differs=True,full_schedule_and_GT_exposure_identical=True,protocol_and_training_hashes_PASS=True,protected_files=count,
            final_live_primary=True,old_reports_and_B0_serving_unchanged=True,test_used=False,paid_services=False))
        task(7,'DONE','Final20 epoch live40-val per model; exact B0 and cap2000/500 checks; run hashes/order/exposure verified')
    print('PILOT VERIFICATION PASS',flush=True)

if __name__=='__main__':main()
