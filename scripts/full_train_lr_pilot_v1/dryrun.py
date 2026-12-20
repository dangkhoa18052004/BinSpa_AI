import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import copy,gc,random
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils.torch_utils import ModelEMA
from scripts.skin_multicondition_v4.data import settings
from scripts.skin_multicondition_v4.engine import rng_state,restore_rng
from scripts.optimization_stability_diagnostic.state import snapshot
from .common import *
from .data import TensorStore,batch

def initialize(lr):
    random.seed(2026);np.random.seed(2026);torch.manual_seed(2026);torch.cuda.manual_seed_all(2026)
    model=YOLO(str(B0)).model.float().cuda();args=settings();args.epochs=20;args.lr0=lr;args.weight_decay=0.;model.args=args
    for p in model.parameters():p.requires_grad_(True)
    criterion=model.init_criterion();model.criterion=criterion;ema=ModelEMA(model)
    optimizer=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=0);scaler=torch.amp.GradScaler('cuda',init_scale=1024,growth_interval=1000000)
    return model,criterion,ema,optimizer,scaler

def main():
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False
    assert read_json(RD/'tensor_manifest.json')['status']=='PASS' and not (CD/'protocol.json').exists()
    store=TensorStore();manifest=read_json(CD/'manifest.json');order=read_jsonl(CD/'order.jsonl');results={};initial={};losses={}
    with session('gpu','two_B0_dryrun_native_parity_and_capacity') as deadline:
        for arm,lr in [('control',.001),('candidate',.0001)]:
            model,criterion,ema,opt,scaler=initialize(lr);initial[arm]=snapshot(model);buffers={k:v.clone() for k,v in model.named_buffers()};b=batch(store,order[0]['indices']);model.train()
            with torch.autocast('cuda',dtype=torch.float16):pred=model(b['img']);a=criterion(pred,b);z=model.loss(b,pred)
            assert torch.equal(a[0],z[0]);losses[arm]=a[0].detach().float().cpu().tolist()
            with torch.no_grad():
                for k,v in model.named_buffers():v.copy_(buffers[k])
            assert snapshot(model)==initial[arm]
            del pred,a,z,b,buffers
            torch.cuda.reset_peak_memory_stats();times=[];skips=0
            # Fixed first48 schedule batches plus maximum-GT A/B capacity stress (no validation).
            selected=[r['indices'] for r in order[:48]]
            ai=max((p['A'] for p in manifest['pairs']),key=lambda i:len(store.meta[i]['cls']));bi=max((p['B'] for p in manifest['pairs']),key=lambda i:len(store.meta[i]['cls']));selected.append([ai,bi])
            for n,indices in enumerate(selected):
                start=time.monotonic();b=batch(store,indices);opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.float16):loss,_=model(b);loss=loss.sum()
                assert torch.isfinite(loss);scaler.scale(loss).backward();scaler.unscale_(opt);norm=torch.nn.utils.clip_grad_norm_(model.parameters(),10.);assert torch.isfinite(norm)
                before=scaler.get_scale();scaler.step(opt);scaler.update();skips+=scaler.get_scale()<before;ema.update(model);torch.cuda.synchronize();times.append(time.monotonic()-start)
            assert skips==0
            results[arm]=dict(lr=lr,batches=len(times),timed_normal_batches=48,mean_seconds=float(np.mean(times[4:48])),p95_seconds=float(np.quantile(times[4:48],.95)),max_GT_stress=sum(len(store.meta[i]['cls']) for i in selected[-1]),stress_seconds=times[-1],peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,AMP_skips=skips,discarded_dryrun_models=True)
            del model,criterion,ema,opt,scaler,b,loss;gc.collect();torch.cuda.empty_cache()
        assert initial['control']==initial['candidate'] and losses['control']==losses['candidate']
        projected=sum(r['mean_seconds']*manifest['updates_per_branch'] for r in results.values())
        reserve=projected*1.75+1800;assert reserve<43200-used('gpu'),'INCOMPLETE_RESOURCE estimated GPU budget'
        cfg=dict(at=now(),version='full_train_lr_pilot_v1',B0=str(B0),B0_sha256=sha(B0),train_images=190,val_images=40,epochs=20,seed=2026,
            updates_per_epoch=manifest['updates_per_epoch'],updates_per_branch=manifest['updates_per_branch'],inputs_per_branch=manifest['inputs_per_branch'],arms=dict(control=.001,candidate=.0001),
            batch=2,effective_batch=2,optimizer=dict(type='AdamW',groups=1,betas=[.9,.999],eps=1e-8,weight_decay=0),AMP=dict(init_scale=1024,growth_interval=1000000),gradient_clip=10,
            criterion_update_every=manifest['updates_per_epoch'],augmentation=False,warmup=False,LR_decay=False,BN_calibration=False,teacher=False,
            result_checkpoint='FINAL_BUDGET_LIVE_ONLY; EMA secondary only, no validation/checkpoint selection during train',
            profile=dict(head='one2one',imgsz=1280,tile=1920,cap=2000),output_cap=500,score_floor=.001,
            evaluation='same V3.1/V4 profile and gate/search for B0/control/candidate; full40 val plus8 inferred-group held fits; historical B0 and refit B0 separate',
            historical_thresholds=THRESHOLDS,limits=LIMITS,projected_GPU_seconds_training=projected,projected_GPU_seconds_with_reserve=reserve,
            projected_final_checkpoint_GiB=2,manifest_sha256=sha(CD/'manifest.json'),order_sha256=sha(CD/'order.jsonl'),tensor_manifest_sha256=sha(RD/'tensor_manifest.json'),
            V31_protocol_sha256=sha(ROOT/'configs/skin_multicondition_v3_1/protocol.json'),V4_protocol_sha256=sha(ROOT/'configs/skin_multicondition_v4/protocol.json'),
            test_used=False,active_serving_change=False,paid_services=False)
        write_json(RD/'dryrun.json',dict(at=now(),status='PASS',models=results,initial_B0_state_and_native_loss_parity=True,projected_training_seconds=projected,projected_with_reserve_seconds=reserve,storage=storage()))
        write_json(CD/'protocol.json',cfg);write_json(RD/'protocol_lock.json',dict(at=now(),sha256=sha(CD/'protocol.json'),before_training=True,after_dryrun=True))
        task(3,'DONE','Dryrun PASS; exact inputs/updates20 epochs; LR-only paired B0; local resource budget locked')
        print('DRYRUN PASS training_hours',projected/3600,'with_reserve',reserve/3600,flush=True)

if __name__=='__main__':main()
