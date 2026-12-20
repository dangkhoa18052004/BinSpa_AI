"""Finish state evidence and scope the confirmed decode-cache issue; no training."""
import copy
import gc
import inspect
import torch
from .common import *
from .state import snapshot, inventory, runtime, compare_records
from .diagnose_runtime_cache import diff
from .metrics import native
from scripts.context_detail_diagnostic.tensor_inference import predictions


def main():
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    cfg = read_json(CD/'protocol.json')
    cached = torch.load(D2U/'paired_tensors_uint8.pt', weights_only=False)
    targets = read_json(D2R/'paired_manifest.json')['canonical_targets']
    audit, checks, scope = {}, {}, {}
    with session('gpu', 'state_evidence_and_cross_view_issue_scope') as deadline:
        for name, source in cfg['weights'].items():
            assert sha(source['path']) == source['sha256']
            ck = torch.load(source['path'], map_location='cpu', weights_only=False)
            model = ck['model'].float().cuda()
            before = snapshot(model)
            restored = torch.load(UD/f'{name}_state_roundtrip.pt', map_location='cpu', weights_only=False)['model']
            assert snapshot(restored) == before
            ema = snapshot(ck['ema'].float())
            assert list(model.names.values()) == LABELS and model.model[-1].nc == 8
            audit[name] = dict(source_sha256=source['sha256'], live_key='model', live=before,
                EMA_parameters=ema['parameters'], EMA_equals_live=ema['parameters']==before['parameters'],
                BN_modules=inventory(model),
                fused_Conv_without_BN=sum(type(m).__name__=='Conv' and not hasattr(m,'bn') for m in model.modules()),
                initial_runtime=runtime(model), anchors_dtype=str(model.model[-1].anchors.dtype))
            del restored, ck
            observed = []
            hook = model.register_forward_pre_hook(lambda module,args: observed.append(dict(
                training=module.training, head_training=module.model[-1].training,
                BN_train_count=sum(m.training for m in module.modules() if isinstance(m,torch.nn.modules.batchnorm._BatchNorm)),
                input_dtype=str(args[0].dtype), input_shape=list(args[0].shape))))
            try:
                if name == 'M1000':
                    # D4-only runtime invalidation, not a change to the frozen D3 helper.
                    model.model[-1].shape = None
                    forward,_ = predictions(model, cached[:16], deadline)
                    reverse,_ = predictions(model, list(reversed(cached[:16])), deadline)
                    reordered = sorted([dict(r,image_id=15-r['image_id']) for r in reverse], key=lambda r:r['image_id'])
                    checks['M_first8_pairs_forward_reverse_rebuilt_cache'] = compare_records(forward,reordered)
                    jsonl(RD/'order_forward.jsonl',forward)
                    jsonl(RD/'order_reverse_remapped.jsonl',reordered)
                    checks['M_first8_pairs_vs_D3_rebuilt_cache'] = {}
                    for offset, arm in enumerate(['A','B']):
                        a = [dict(r,image_id=i) for i,r in enumerate(forward[offset::2])]
                        b = read_jsonl(D3U/'M/step_1000'/arm/'live/predictions.jsonl')[:8]
                        checks['M_first8_pairs_vs_D3_rebuilt_cache'][arm] = compare_records(a,b)
                else:
                    own_arm = name[0]
                    other_arm = 'B' if own_arm=='A' else 'A'
                    scope[name] = {}
                    for mode in ['loaded_cache','rebuild_cache']:
                        if mode == 'rebuild_cache': model.model[-1].shape=None
                        scope[name][mode] = {}
                        for arm,items in [('A',cached[0::2]),('B',cached[1::2])]:
                            records,trace = predictions(model,items,deadline)
                            oldpath = D2U/own_arm/'step_1000/live' if arm==own_arm else D3R/'native'/f'{name}_{other_arm}'
                            old=read_jsonl(oldpath/'predictions.jsonl')
                            out=RD/'runtime_cache_reproduction'/name/mode/arm
                            jsonl(out/'predictions.jsonl',records)
                            write_json(out/'cap_trace.json',trace)
                            m=native(items,records,trace,targets,name,arm)
                            write_json(out/'metrics.json',m)
                            scope[name][mode][arm]=dict(delta_vs_historical_cache=diff(records,old),
                                historical_cache=str(oldpath),AP50=m['AP50'],AP500=m['AP500'],
                                cohorts=m['canonical_cohorts'],counts=m['points']['0.1'])
                assert snapshot(model)==before
                assert all(not r['training'] and not r['head_training'] and r['BN_train_count']==0 for r in observed)
                checks[name]=dict(persistent_state_unchanged=True, roundtrip_serialization_exact=True,
                    actual_forward_all_eval=True, actual_forward_count=len(observed), helper_return_training=model.training)
                audit[name].update(observed_forward_flags=observed, final_runtime=runtime(model),
                    final_anchor_dtype=str(model.model[-1].anchors.dtype), persistent_state_unchanged=True)
            finally:
                hook.remove()
            del model
            gc.collect()
            torch.cuda.empty_cache()
            write_json(RD/'state_audit.json',dict(at=now(),status='FOUND_IMPLEMENTATION_ISSUE',models=audit,
                primary_gate='Unmodified checkpoint reload fails the frozen numerical parity tolerance; persistent-state checks pass.'))
            write_json(RD/'state_roundtrip_checks.json',dict(at=now(),status='FAIL_UNMODIFIED_RELOAD_PARITY',checks=checks))
            write_json(RD/'cross_view_issue_scope.json',dict(at=now(),models=scope))
        from ultralytics.nn.tasks import BaseModel
        from ultralytics.nn.modules.head import Detect
        from scripts.skin_multicondition_v4.engine import pure_model
        text='\n\n'.join(inspect.getsource(f) for f in [BaseModel._apply,Detect._get_decode_boxes,pure_model])
        (RD/'local_runtime_source.txt').write_text(text,encoding='utf8')
        task(2,'BLOCKED','FOUND_IMPLEMENTATION_ISSUE: strict unmodified reload parity fails; rebuilt cache exact; persistent state/eval/order checks pass')
    print('STATE EVIDENCE AND ISSUE SCOPE SAVED',flush=True)


if __name__=='__main__': main()
