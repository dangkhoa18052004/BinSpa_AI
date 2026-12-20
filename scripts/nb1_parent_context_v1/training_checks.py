"""NB1-04 (GPU part): native loss parity with BN/RNG restore, accumulation gradient semantics, step/EMA counters, LR/criterion schedule,
exact resume at an optimizer boundary, export/reload through the P0 wrapper. Uses throwaway engines; nothing is kept as an initialization."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import copy
import gc
import numpy as np
import torch
from .common import *
from .data import Inputs
from .engine import Engine, lr_factor, export, rng_state, restore_rng


def grads(model):
    return {n: p.grad.detach().float().clone() for n, p in model.named_parameters() if p.grad is not None}


def main():
    from .common import quiet_ultralytics
    quiet_ultralytics()
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    pool = read_jsonl(CN/'pool_manifest.jsonl')
    order = read_jsonl(CN/'sample_order.jsonl')
    inputs = Inputs(pool, order, limit_GiB=1.)
    out = {}
    with session('gpu', 'NB1-04_training_checks'):
        eng = Engine()
        out['init'] = eng.init_report
        out['effective_optimizer'] = eng.effective()
        out['criterion_type'] = type(eng.criterion).__name__
        # 1) native loss parity, BN buffers + RNG restored
        b, _ = inputs.batch(order[:2])
        buffers = {k: v.clone() for k, v in eng.model.named_buffers()}
        rs = rng_state()
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            p = eng.model(b['img'])
            a = eng.criterion(p, b)[0].sum()
            z = eng.model.loss(b, p)[0].sum()
        with torch.no_grad():
            for k, v in eng.model.named_buffers():
                v.copy_(buffers[k])
        restore_rng(rs)
        out['loss_parity'] = dict(criterion=float(a), model_loss=float(z), equal=bool(torch.equal(a, z)), BN_restored=all(torch.equal(v, buffers[k]) for k, v in eng.model.named_buffers()))
        # 2) accumulation gradient: scaler path (no step) vs plain sum of the same 4 microbatch losses, BN momentum 0 (state fixed)
        mbs = [inputs.batch(order[i:i+2])[0] for i in range(0, 8, 2)]
        A = copy.deepcopy(eng.model)
        B = copy.deepcopy(eng.model)
        for m in list(A.modules())+list(B.modules()):
            if isinstance(m, torch.nn.BatchNorm2d):
                m.momentum = 0.
        critA, critB = A.init_criterion(), B.init_criterion()
        scaler = torch.amp.GradScaler('cuda', init_scale=1024, growth_interval=1000000)
        optA = torch.optim.AdamW(A.parameters(), lr=0.)
        totals = []
        for mb in mbs:
            with torch.autocast('cuda', dtype=torch.float16):
                l = critA(A(mb['img']), mb)[0].sum()
            scaler.scale(l).backward()
            totals.append(float(l))
        scaler.unscale_(optA)
        gA = grads(A)
        tot = 0
        for mb in mbs:
            with torch.autocast('cuda', dtype=torch.float16):
                tot = tot+critB(B(mb['img']), mb)[0].sum()
        tot.backward()
        gB = grads(B)
        num = sum(float((gA[k]-gB[k]).norm()**2) for k in gB)**.5
        den = sum(float(gB[k].norm()**2) for k in gB)**.5
        out['accumulation'] = dict(microbatch_losses=totals, relative_grad_difference=num/den, grad_norm=den, loss_is_native_batch_scaled_sum=True, divided_by_4=False,
                                   note='BN uses per-microbatch batch statistics; not claimed equivalent to batch-8 BN')
        del A, B, critA, critB, gA, gB
        gc.collect()
        torch.cuda.empty_cache()
        # 3) counters over 3 windows + 4) resume exactness at optimizer boundary
        w = [[inputs.batch(order[8*k+i:8*k+i+2])[0] for i in range(0, 8, 2)] for k in range(3)]
        t1 = eng.window(w[0])
        t2 = eng.window(w[1])
        assert eng.steps == 2 and eng.ema.updates == 2
        path = UN/'checks/resume_test.pt'
        eng.save(path, position=16)
        t3 = eng.window(w[2])
        ref = {k: v.detach().clone() for k, v in eng.model.state_dict().items()}
        refema = {k: v.detach().clone() for k, v in eng.ema.ema.state_dict().items()}
        eng2 = Engine()
        pos, _ = eng2.restore(path)
        t3b = eng2.window(w[2])
        dm = max(float((eng2.model.state_dict()[k].float()-ref[k].float()).abs().max()) for k in ref if ref[k].is_floating_point())
        de = max(float((eng2.ema.ema.state_dict()[k].float()-refema[k].float()).abs().max()) for k in refema if refema[k].is_floating_point())
        out['counters'] = dict(windows=3, steps=eng.steps, EMA_updates=eng.ema.updates, attempts=[t1['attempts'], t2['attempts'], t3['attempts']], retries=eng.retries)
        out['resume'] = dict(position=pos, loss_before=t3['loss_sum'], loss_after_resume=t3b['loss_sum'], loss_equal=t3['loss_sum'] == t3b['loss_sum'], model_max_abs_diff=dm, EMA_max_abs_diff=de,
                             restored=['model', 'EMA', 'optimizer', 'scheduler', 'scaler', 'criterion', 'RNG', 'steps/epoch/position'], gradients_at_boundary='none (zeroed after step)')
        # 5) schedules
        lrs = [2e-4*lr_factor(e) for e in range(EPOCHS)]
        c = eng2.criterion
        saved = (c.updates, c.o2m, c.o2o)
        o2m = []
        for _ in range(EPOCHS):
            c.update()
            o2m.append(c.o2m)
        c.updates, c.o2m, c.o2o = saved
        out['schedule'] = dict(lr_epoch1=lrs[0], lr_epoch60=lrs[-1], lr_ratio_end=lrs[-1]/lrs[0], criterion_updates=EPOCHS, o2m_after_1=o2m[0], o2m_final=o2m[-1], hyp_epochs=c.one2one.hyp.epochs)
        # 6) export / reload / predictor with decode guard on a train image; EMA vs live differ
        from scripts.post_pilot_inference_audit_v1.engine import PassPredictor, flatten, merge_trace
        from scripts.skin_multicondition_v1.recall_recovery import read_bgr
        ex = {}
        for name, m in [('EMA', eng2.ema.ema), ('live', eng2.model)]:
            pth = UN/f'checks/export_{name}.pt'
            export(m, pth, 0)
            pred = PassPredictor(pth)
            img = read_bgr(DATA/'yolo/images/train/1.jpg')
            ps, ev, _ = pred.predict_image(img, 1, include_detail=False)
            ps2, _, _ = pred.predict_image(img, 1, include_detail=False)
            ex[name] = dict(sha256=sha(pth), passes=len(ps), raw=len(flatten(ps)), repeat_identical=flatten(ps) == flatten(ps2), decode_events=len(ev),
                            cache_dtypes=sorted({e['cache_dtype'] for e in ev}), fp16=bool(pred.model.predictor.model.fp16), one2one=bool(pred.model.predictor.model.end2end if hasattr(pred.model.predictor.model, 'end2end') else True))
            del pred
        ex['EMA_live_differ'] = ex['EMA']['sha256'] != ex['live']['sha256']
        out['export'] = ex
        out['peak_reserved_GiB'] = torch.cuda.max_memory_reserved()/2**30
    ok = (out['loss_parity']['equal'] and out['loss_parity']['BN_restored'] and out['accumulation']['relative_grad_difference'] < 1e-2 and out['counters']['steps'] == 3
          and out['resume']['loss_equal'] and out['resume']['model_max_abs_diff'] == 0 and out['schedule']['o2m_final'] == .1 and abs(out['schedule']['lr_ratio_end']-.01) < 1e-12
          and out['init']['transferred_values_equal'] and out['init']['target_nc'] == 8 and out['init']['has_one2one'] and ex['EMA_live_differ'] and ex['EMA']['repeat_identical'])
    out['status'] = 'PASS' if ok else 'FAIL'
    out['at'] = now()
    write_json(RN/'training_checks.json', out)
    for f in (UN/'checks').glob('*.pt'):
        f.unlink()  # throwaway check artifacts are never an initialization
    print(out['status'], out['accumulation'], out['resume'], out['schedule'], flush=True)
    assert ok


if __name__ == '__main__':
    main()
