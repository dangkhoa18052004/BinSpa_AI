"""Exactly one original D4 BN recipe per live model, under corrected inference."""
import copy,gc
import torch
from .common import *
from .inference import predictions,decode_guard
from .metrics import native,save_canvas
from scripts.optimization_stability_diagnostic.state import snapshot,inventory,runtime,eligible

def main():
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False
    assert read_json(RD/'baseline_manifest.json')['status']=='PASS'
    cfg=read_json(CD/'protocol.json');cache=torch.load(D2U/'paired_tensors_uint8.pt',weights_only=False)
    targets=read_json(D2R/'paired_manifest.json')['canonical_targets'];order=read_json(CD/'bn_order.json')['batches']
    assert order==[[2*i,2*i+1] for i in range(49)]
    manifests=[];diffs={};summary=[];task(4,'IN_PROGRESS','Single FP32 BN recipe; corrected wrapper for all evaluation')
    with session('gpu','single_BN_recipe_three_models') as deadline:
        for name,source in cfg['weights'].items():
            assert sha(source['path'])==source['sha256']
            original=torch.load(source['path'],map_location='cpu',weights_only=False)['model'].float().cuda()
            before=snapshot(original);statusfile=UD/f'{name}_BN_manifest.json';modelpath=UD/f'{name}_BN.pt';difffile=UD/f'{name}_BN_diff.json'
            if statusfile.exists():
                manifest=read_json(statusfile);assert manifest['status'] in ['CALIBRATED','DONE'],'Partial calibration must be inspected; never repeat recipe'
                assert sha(modelpath)==manifest['model_sha256']
                clone=torch.load(modelpath,map_location='cpu',weights_only=False)['model'].float().cuda();diff=read_json(difffile)
            else:
                clone=copy.deepcopy(original).float();bn=eligible(clone)
                assert bn,'All three frozen models have tracked BN; a structural change requires inspection'
                before_inventory=inventory(clone);runtime_before=runtime(clone);momenta={n:m.momentum for n,m in bn.items()}
                write_json(statusfile,dict(status='CALIBRATING',at=now(),source_sha256=source['sha256'],recipe_sha256=sha(CD/'protocol.json'),passes_started=1))
                clone.eval()
                for m in bn.values():m.reset_running_stats();m.momentum=None;m.train()
                observed=[];events=[]
                with torch.no_grad(),torch.autocast('cuda',enabled=False),decode_guard(clone,events,expected_dtype=torch.float32):
                    for step,indices in enumerate(order):
                        assert time.monotonic()<deadline-30
                        assert not clone.training and not clone.model[-1].training
                        assert all(not m.training for m in clone.modules() if not isinstance(m,torch.nn.modules.batchnorm._BatchNorm))
                        x=torch.stack([cache[i]['img'] for i in indices]).cuda().float()/255;clone(x)
                        observed.append(dict(step=step+1,indices=indices,input_dtype=str(x.dtype),BN_training=sum(m.training for m in bn.values()),head_training=clone.model[-1].training))
                assert len(observed)==49 and all(int(m.num_batches_tracked)==49 for m in bn.values())
                for n,m in bn.items():m.momentum=momenta[n]
                clone.eval();after=snapshot(clone)
                assert before['parameters']==after['parameters'] and snapshot(original)==before
                changed=[n for n,v in before['buffers'].items() if after['buffers'][n]!=v]
                allowed={f'{n}.{suffix}' for n in bn for suffix in ['running_mean','running_var','num_batches_tracked']}
                assert all(n in allowed for n in changed) and all(p.grad is None for p in clone.parameters())
                diff=dict(status='PASS',learned_parameters_equal=True,original_immutable=True,changed_persistent_buffers=changed,before_buffers=before['buffers'],after_buffers=after['buffers'],BN_before=before_inventory,BN_after=inventory(clone),runtime_before=runtime_before,runtime_after=runtime(clone),calibration_cache_events=events,runtime_cache_not_learned_state=True)
                saved=copy.deepcopy(clone).cpu().float();torch.save(dict(model=saved,source_checkpoint_sha256=source['sha256'],recipe_sha256=sha(CD/'protocol.json')),modelpath);del saved
                manifest=dict(at=now(),status='CALIBRATED',model=name,source_sha256=source['sha256'],recipe_sha256=sha(CD/'protocol.json'),BN_modules=len(bn),forwards=49,passes_started=1,observed=observed,model_path=str(modelpath),model_sha256=sha(modelpath),only_running_buffers_changed=True)
                write_json(difffile,diff);write_json(statusfile,manifest)
            diffs[name]=diff;native_records={}
            for offset,arm in enumerate(['A','B']):
                out=RD/'native'/f'{name}_BN_{arm}';before_eval=snapshot(clone);events=[]
                records,trace=predictions(clone,cache[offset::2],deadline,events);assert snapshot(clone)==before_eval
                native_records[arm]=records;jsonl(out/'predictions.jsonl',records);write_json(out/'cap_trace.json',trace);write_json(out/'cache_events.json',events)
                m=native(cache[offset::2],records,trace,targets,name+'_BN',arm);m['predictions_sha256']=sha(out/'predictions.jsonl');write_json(out/'metrics.json',m)
                summary.append(dict(model=name,variant='BN',domain=arm,AP50=m['AP50'],AP500=m['AP500'],precision=m['points']['0.1']['precision'],FP=m['points']['0.1']['FP_per_crop'],**{g+'_TP':m['canonical_cohorts'][g]['TP'] for g in ['tiny','nodule','atrophic_scar','hypertrophic_scar']}))
            assert snapshot(original)==before
            del original,clone;gc.collect();torch.cuda.empty_cache()
            results=save_canvas(name+'_BN',native_records['A'],native_records['B'])
            for policy,m in results.items():summary.append(dict(model=name,variant='BN',domain=policy,AP50=m['AP50'],AP500=m['AP500'],precision=m['points']['0.1']['precision'],FP=m['points']['0.1']['FP_per_canvas'],**{g+'_TP':m['cohorts'][g]['TP'] for g in ['tiny','nodule','atrophic_scar','hypertrophic_scar']}))
            manifest['status']='DONE';write_json(statusfile,manifest);manifests.append(manifest)
            write_json(RD/'bn_manifest.json',dict(at=now(),recipe_sha256=sha(CD/'protocol.json'),schedule_sha256=sha(CD/'bn_order.json'),models=manifests,calibration_labels_used=False))
            write_json(RD/'bn_state_diff.json',dict(at=now(),status='PASS',models=diffs));write_csv(RD/'bn_results.csv',summary,list(summary[0]))
            print('BN DONE',name,{k:v['TP'] for k,v in results['A+B']['cohorts'].items()},flush=True)
        assert len(manifests)==3;task(4,'DONE','Exactly49 FP32 batches per A/B/M; learned state immutable; consistent decode AMP scoring')
    print('BN COMPLETE',flush=True)

if __name__=='__main__':main()
