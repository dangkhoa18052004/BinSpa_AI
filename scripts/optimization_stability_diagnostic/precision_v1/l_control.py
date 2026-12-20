"""Freeze effective M/L recipe and independent raw/native loss parity before opening L."""
import copy,gc,random
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils.torch_utils import ModelEMA
from scripts.skin_multicondition_v4.data import settings
from scripts.skin_multicondition_v4.engine import rng_state,restore_rng
from scripts.context_detail_diagnostic.mixed_train import batch
from scripts.optimization_stability_diagnostic.state import snapshot,tensor_hash,compare_records
from .common import *
from .inference import predictions

def initialize(lr):
    random.seed(2026);np.random.seed(2026);torch.manual_seed(2026);torch.cuda.manual_seed_all(2026)
    model=YOLO(str(WEIGHTS)).model.float().cuda();args=settings();args.epochs=20;args.lr0=lr;args.weight_decay=0.;model.args=args
    for p in model.parameters():p.requires_grad_(True)
    criterion=model.init_criterion();model.criterion=criterion;ema=ModelEMA(model)
    optimizer=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=0)
    scaler=torch.amp.GradScaler('cuda',init_scale=1024,growth_interval=1000000)
    return model,criterion,ema,optimizer,scaler

def raw_hash(value):
    if isinstance(value,torch.Tensor):return dict(shape=list(value.shape),dtype=str(value.dtype),sha256=tensor_hash(value))
    if isinstance(value,np.ndarray):return dict(shape=list(value.shape),dtype=str(value.dtype),sha256=__import__('hashlib').sha256(value.tobytes()).hexdigest())
    if isinstance(value,dict):return {k:raw_hash(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [raw_hash(v) for v in value]
    return value

def main():
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False
    assert read_json(RD/'pre_L_decision.json')['decision']=='RUN_L'
    assert not (UD/'L').exists() and not (RD/'training_lock.json').exists()
    cached=torch.load(D2U/'paired_tensors_uint8.pt',weights_only=False);schedule=read_json(D3C/'mixed_order.json')['schedule']
    indices=[2*p+(0 if v=='A' else 1) for p,v in zip(schedule[0]['pairs'],schedule[0]['views'])]
    probes={};recipes={}
    with session('gpu','L_effective_recipe_and_initial_parity') as deadline:
        for label,lr in [('M',.001),('L',.0001)]:
            model,criterion,ema,optimizer,scaler=initialize(lr);before=snapshot(model);buffers={n:v.detach().clone() for n,v in model.named_buffers()};state_before=rng_state();b=batch(cached,indices);model.train()
            with torch.autocast('cuda',dtype=torch.float16):
                pred=model(b['img']);a=criterion(pred,b);z=model.loss(b,pred)
            assert torch.equal(a[0],z[0])
            probes[label]=dict(initial_state=before,raw=raw_hash(pred),native_loss=a[0].detach().float().cpu().tolist(),native_components=raw_hash(a[1]),RNG_before=raw_hash(state_before),RNG_after=raw_hash(rng_state()))
            with torch.no_grad():
                for n,v in model.named_buffers():v.copy_(buffers[n])
            del buffers
            assert snapshot(model)==before
            args=vars(model.args).copy()
            group=copy.deepcopy(optimizer.state_dict()['param_groups']);param_names=[n for n,p in model.named_parameters()]
            recipes[label]=dict(model_args=args,optimizer_class=type(optimizer).__name__,optimizer_groups=group,optimizer_defaults=optimizer.defaults,
                parameter_order=param_names,parameter_shapes=[list(p.shape) for p in model.parameters()],seed=2026,
                tensor_sha256=sha(D2U/'paired_tensors_uint8.pt'),order_sha256=sha(D3C/'mixed_order.json'),
                native_criterion=type(criterion).__name__,native_epochs=20,updates=1000,inputs=2000,microbatch=2,effective_batch=2,
                AMP_init_scale=1024,growth_interval=1000000,gradient_clip=10.,weight_decay=0.,warmup=False,decay=False,augmentation=False,
                criterion_update_every=50,BN_calibration=False,precision='FP32 model/input; native training CUDA AMP FP16; evaluation precision_v1 cache guard',
                evaluation='native live0/every50; EMA0/400/1000; same canvas0/400/1000')
            if label=='L':
                # Full step0 verification using corrected wrapper; it must not affect training buffers.
                for offset,arm in enumerate(['A','B']):
                    r,t=predictions(model,cached[offset::2],deadline);old=read_jsonl(RD/'baseline/native'/f'B0_{arm}/predictions.jsonl')
                    probes['L']['step0_'+arm]=compare_records(r,old)
                assert snapshot(model)==before
            del model,criterion,ema,optimizer,scaler,b,pred,a,z;gc.collect();torch.cuda.empty_cache()
        for key in ['initial_state','raw','native_loss','native_components','RNG_before','RNG_after']:assert probes['M'][key]==probes['L'][key],key
        m,l=copy.deepcopy(recipes['M']),copy.deepcopy(recipes['L'])
        assert m['model_args'].pop('lr0')==.001 and l['model_args'].pop('lr0')==.0001
        for groups,lr in [(m['optimizer_groups'],.001),(l['optimizer_groups'],.0001)]:
            for g in groups:assert g.pop('lr')==lr
        assert m['optimizer_defaults'].pop('lr')==.001 and l['optimizer_defaults'].pop('lr')==.0001
        assert m==l,'Unexpected effective recipe change'
        ck=torch.load(D3U/'M/checkpoint_1000.pt',map_location='cpu',weights_only=False)
        historical_args=vars(ck['model'].args).copy();assert historical_args==recipes['M']['model_args']
        assert ck['optimizer']['param_groups']==recipes['M']['optimizer_groups']
        write_json(RD/'LR_control_diff.json',dict(at=now(),status='PASS',M=recipes['M'],L=recipes['L'],
            historical_M_effective_args_and_optimizer_groups_exact=True,
            experimental_differences=['model_args.lr0:0.001->0.0001','AdamW group/default lr:0.001->0.0001'],
            shared_correction='precision_v1 decode-cache guard applies equally to control/candidate evaluation; M1000/B0 and own A/B historical outputs reproduce exactly',
            metadata_differences=['run name M->L','D4 output paths','protocol/hash/log identifiers'],BN_applied_to_L=False))
        write_json(RD/'step0_parity.json',dict(at=now(),status='PASS',native_loss_exact=True,raw_train_predictions_exact=True,
            learned_state_exact=True,BN_buffers_restored=True,RNG_before_after_matches_M=True,first_batch_indices=indices,probes=probes,
            preparation_RNG_note='Parity is a separate process; L training reseeds2026 and repeats the exact original initialization/parity sequence, so this control consumes none of the actual run RNG.'))
        paths=[Path(__file__).parent/f for f in ['l_train.py','inference.py','common.py','metrics.py']]
        paths += [D3C/'mixed_order.json',D2U/'paired_tensors_uint8.pt',WEIGHTS,ROOT/'scripts/context_detail_diagnostic/mixed_train.py',ROOT/'scripts/skin_multicondition_v4/data.py',ROOT/'scripts/skin_multicondition_v4/engine.py']
        paths += [Path(p) for p in read_json(CD/'protocol.json')['evaluator_hashes']]
        write_json(RD/'training_lock.json',dict(at=now(),protocol_sha256=sha(CD/'protocol.json'),hashes={str(p):sha(p) for p in paths},
            LR_control_diff_sha256=sha(RD/'LR_control_diff.json'),step0_parity_sha256=sha(RD/'step0_parity.json'),one_run_max=True))
        task(6,'DONE','Effective configs differ only LR; historical M args/optimizer exact; raw/native loss/BN/RNG and step0 outputs PASS')
    print('L CONTROL LOCKED: ALL PARITY PASS',flush=True)

if __name__=='__main__':main()
