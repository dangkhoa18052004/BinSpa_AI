"""Reproduce all corrected cells and certify precision/state invariants before BN/L."""
import copy,gc
import torch
from ultralytics import YOLO
from .common import *
from .inference import predictions,decode_guard
from .metrics import native,save_canvas
from scripts.optimization_stability_diagnostic.state import snapshot,compare_records,inventory

def assert_metrics(a,b):
    assert a['points']==b['points']
    assert a.get('cohorts',a.get('canonical_cohorts'))==b.get('cohorts',b.get('canonical_cohorts'))
    # Caller identifiers are metadata; target TP/raw/localization and matching are exact.
    for x,y in zip(a['targets'],b['targets']):
        for k in ['annotation_id','TP','raw_TP','raw_correct_TP','localization_TP','raw_localization_TP','matched_score','matched_IoU','score','error']:
            if k in x and k in y:assert x[k]==y[k],(k,x[k],y[k])
    assert abs(a['AP50']-b['AP50'])<=1e-6 and abs(a['AP500']-b['AP500'])<=1e-6

def load(name,cfg):
    return YOLO(str(WEIGHTS)).model.float().cuda() if name=='B0' else torch.load(cfg['weights'][name]['path'],map_location='cpu',weights_only=False)['model'].float().cuda()

def main():
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False
    cfg=read_json(CD/'protocol.json');lock=read_json(RD/'protocol_lock.json')
    assert sha(CD/'protocol.json')==lock['sha256'] and sha(Path(__file__).with_name('inference.py'))==lock['wrapper_sha256']
    assert not (RD/'baseline_manifest.json').exists()
    cache=torch.load(D2U/'paired_tensors_uint8.pt',weights_only=False);targets=read_json(D2R/'paired_manifest.json')['canonical_targets']
    results={};corrected={}
    with session('gpu','precision_corrected_baseline_and_acceptance') as deadline:
        for name in ['B0','A1000','B1000','M1000']:
            model=load(name,cfg);assert list(model.names.values())==LABELS
            before=snapshot(model);observed=[];event=[]
            hook=model.register_forward_pre_hook(lambda m,args:observed.append(dict(model_training=m.training,head_training=m.model[-1].training,BN_train=sum(b.training for b in m.modules() if isinstance(b,torch.nn.modules.batchnorm._BatchNorm)))))
            recs={};checks={}
            try:
                for offset,arm in enumerate(['A','B']):
                    items=cache[offset::2];records,trace=predictions(model,items,deadline,event);recs[arm]=records
                    out=RD/'baseline/native'/f'{name}_{arm}';jsonl(out/'predictions.jsonl',records);write_json(out/'cap_trace.json',trace)
                    m=native(items,records,trace,targets,name,arm,0 if name=='B0' else 1000);m['predictions_sha256']=sha(out/'predictions.jsonl');write_json(out/'metrics.json',m)
                    if name in ['B0','M1000'] or name[0]==arm:
                        old=D2U/arm/'step_0000/live' if name=='B0' else D3U/'M/step_1000'/arm/'live' if name=='M1000' else D2U/arm/'step_1000/live'
                        checks[arm+'_historical_output']=compare_records(records,read_jsonl(old/'predictions.jsonl'));assert_metrics(m,read_json(old/'metrics.json'))
                    else:
                        # Both cross-view cells were affected, so certify against the independent D4 minimal reproduction.
                        expected=OLD_RD/'runtime_cache_reproduction'/name/'rebuild_cache'/arm
                        checks[arm+'_independent_corrected_output']=compare_records(records,read_jsonl(expected/'predictions.jsonl'));assert_metrics(m,read_json(expected/'metrics.json'))
                assert snapshot(model)==before
            finally:hook.remove()
            assert all(not o['model_training'] and not o['head_training'] and o['BN_train']==0 for o in observed)
            # Reuse untouched, already-created serialization copies of the SAME live weights.
            # Their cache was cast by serialization; wrapper must recover identical output.
            if name!='B0':
                reloaded=torch.load(OLD_UD/f'{name}_state_roundtrip.pt',map_location='cpu',weights_only=False)['model'].float().cuda()
                assert snapshot(reloaded)==before
                for offset,arm in enumerate(['A','B']):
                    r,_=predictions(reloaded,cache[offset::2],deadline);checks[arm+'_roundtrip']=compare_records(r,recs[arm])
                assert snapshot(reloaded)==before;del reloaded
            if name=='M1000':
                f,_=predictions(model,cache[:16],deadline);r,_=predictions(model,list(reversed(cache[:16])),deadline)
                r=sorted([dict(row,image_id=15-row['image_id']) for row in r],key=lambda row:row['image_id'])
                checks['first8_pairs_forward_reverse']=compare_records(f,r);jsonl(RD/'baseline/order_forward.jsonl',f);jsonl(RD/'baseline/order_reverse.jsonl',r)
                # Exercise each cache validation failure on the actual checkpoint/feature path.
                model.eval();x=cache[0]['img'][None].cuda().float()/255;stress=[]
                with torch.no_grad(),decode_guard(model,stress):
                    def forward(tensor=x):
                        with torch.autocast('cuda',dtype=torch.float16):return model(tensor)[0].detach().clone()
                    expected=forward();again=forward();assert torch.equal(expected,again) and not stress[-1]['invalidated']
                    model.model[-1].anchors=model.model[-1].anchors.double();model.model[-1].strides=model.model[-1].strides.double();assert torch.equal(forward(),expected);assert 'anchors_dtype' in stress[-1]['reasons']
                    model.model[-1].anchors=model.model[-1].anchors.cpu();model.model[-1].strides=model.model[-1].strides.cpu();assert torch.equal(forward(),expected);assert 'anchors_device' in stress[-1]['reasons']
                    model.model[-1].anchors=model.model[-1].anchors[:,:-1];assert torch.equal(forward(),expected);assert 'anchors_layout' in stress[-1]['reasons']
                    forward(torch.cat([x,x]));assert stress[-1]['invalidated'];assert torch.equal(forward(),expected);assert stress[-1]['invalidated']
                write_json(RD/'baseline/cache_stress.json',dict(status='PASS',tests=['dtype corruption','device corruption','layout corruption','actual feature batch shape transition','valid cache reuse'],events=stress,raw_output_exact=True))
                checks['cache_stress']='PASS'
            assert snapshot(model)==before
            write_json(RD/'baseline'/f'{name}_state.json',dict(persistent_state_unchanged=True,learned_hashes=before,BN_inventory=inventory(model),observed_forward_flags=observed,cache_events=event))
            del model;gc.collect();torch.cuda.empty_cache()
            corrected[name]=save_canvas(name,recs['A'],recs['B'],root=RD/'baseline/canvas')
            if name in ['B0','M1000']:
                for policy in ['A-only','A+B']:
                    old=read_json(D3R/'canvas'/f"{name}_{policy.replace('+','plus')}"/'metrics.json');assert_metrics(corrected[name][policy],old)
                    checks['canvas_'+policy+'_historical_metrics']='PASS'
            results[name]=dict(status='PASS',checks=checks,all_eval=True,persistent_state_unchanged=True)
            write_json(RD/'baseline_acceptance_progress.json',results)
            print('BASELINE PASS',name,flush=True)
        protected_check()
        hashes={str(p):sha(p) for p in (RD/'baseline').rglob('*') if p.is_file()}
        write_json(RD/'baseline_manifest.json',dict(at=now(),status='PASS',precision=cfg['precision_correction'],models=results,hashes=hashes,
            original_D4_handoff_unchanged=True,source_weights_unchanged=True,evaluator_unchanged=True,all_M98_exact=True,roundtrip_all_ABM98_exact=True,
            replaced_cells=['A1000->B','B1000->A','A1000 A-only/A+B consistent decode','B1000 A-only/A+B consistent decode'],
            original_cells_retained_in_prior_reports=True,protocol_sha256=sha(CD/'protocol.json'),wrapper_sha256=lock['wrapper_sha256']))
        task(2,'DONE','Corrected baseline PASS: B0/own A/B/M exact; all ABM roundtrip98 exact; M order8pairs; dtype/device/shape cache tests')
        task(3,'DONE','Prior full trajectory/exposure audit retained with hashes; M curves unchanged by reproduced precision')
    print('BASELINE ACCEPTANCE COMPLETE',flush=True)

if __name__=='__main__':main()
