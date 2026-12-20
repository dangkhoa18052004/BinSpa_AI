"""F2-04: step0 reproduction of B0 (P0 on val 6,7,8 vs stored B0 raw/cache), geometry (NB1 pure functions on FT2 pool), native loss parity,
accumulation semantics, counters, exact resume, LR/criterion schedule, export/reload. Throwaway engines; nothing kept as initialization."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import copy
import gc
import numpy as np
import torch
from .common import *
from .engine import FT2Engine, b0_payload, export
from scripts.nb1_parent_context_v1.data import Inputs
from scripts.nb1_parent_context_v1.engine import lr_factor, rng_state, restore_rng
from scripts.nb1_parent_context_v1 import checks as nb1checks


def grads(model):
    return {n: p.grad.detach().float().clone() for n, p in model.named_parameters() if p.grad is not None}


def step0(eng):
    from scripts.post_pilot_inference_audit_v1.engine import PassPredictor, flatten, merge_trace, record, unpack, load_image
    pth = UF/'checks/step0_init_export.pt'
    pth.parent.mkdir(parents=True, exist_ok=True)
    export(eng.model, pth, 0)
    ex = torch.load(pth, map_location='cpu', weights_only=False)['model'].state_dict()
    _, _, src = b0_payload()
    ssd = src.state_dict()
    state_eq = len(ex) == len(ssd) and all(torch.equal(ex[k], ssd[k]) for k in ssd)
    coco = read_json(DATA/'coco/val.json')
    ims = sorted(coco['images'], key=lambda i: i['id'])[:3]
    cache = {r['image_id']: r for r in read_jsonl(B0_REC)}
    rows = []
    preds = dict(init=PassPredictor(pth), B0=PassPredictor(B0))
    for im in ims:
        img = load_image(im)
        out = {}
        for k, p in preds.items():
            ps, ev, _ = p.predict_image(img, im['id'], include_detail=False)
            pr = flatten(ps)
            out[k] = (pr, record(im['id'], img.shape[1], img.shape[0], pr, merge_trace(pr)[2]), ev)
        z = np.load(PPU/'P1/B0'/f"{im['id']}.npz")
        ref = unpack(z)[:int(z['n0_pred'])]
        norm = lambda L: [(p['class_id'], p['detector_score'], tuple(p['bbox_xyxy']), p['tile_id']) for p in L]
        ev = out['init'][2]
        rows.append(dict(image_id=im['id'], raw=len(out['init'][0]), raw_equal_B0_live=norm(out['init'][0]) == norm(out['B0'][0]), raw_equal_stored_B0=norm(out['init'][0]) == norm(ref),
                         record_equal_B0_cache=out['init'][1]['predictions'] == cache[im['id']]['predictions'],
                         decode_guard=dict(events=len(ev), cache_dtypes=sorted({str(e.get('cache_dtype')) for e in ev}), invalidations=sum(bool(e.get('invalidated')) for e in ev),
                                           cache_devices=sorted({str(e.get('cache_device')) for e in ev if 'cache_device' in e}))))
    del preds
    pth.unlink()
    gc.collect()
    torch.cuda.empty_cache()
    ok = state_eq and all(r['raw_equal_B0_live'] and r['raw_equal_stored_B0'] and r['record_equal_B0_cache'] for r in rows)
    return dict(at=now(), status='PASS' if ok else 'FAIL', export_state_equal_B0_fp16=state_eq, images=[i['id'] for i in ims], rows=rows,
                note='step0 = FT2 init (fresh B0) before any update; same 3 fixed val images as FT1, exported FP16 through the P0 wrapper; equal to B0 (not a new 8-class model); val used only for this reproduction')


def panel(inputs, order, pool):
    """Representative training inputs exactly as fed to the model (augmented), selected by data_parity.json's fixed rule."""
    from PIL import Image, ImageDraw
    par = read_json(RF/'data_parity.json')['inputs']
    want = ['first_full_slot', 'first_old_tile_context', 'first_shift_context', 'first_shift_clipped_GT', 'first_shift_nodule', 'first_shift_hypertrophic', 'first_shift_tiny',
            'first_old_tile_clipped_GT', 'first_FULL_FALLBACK_NO_SAFE_TILE']
    picks = [next(r for r in par if r['reason'] == w) for w in want if any(r['reason'] == w for r in par)]
    rows = {r['id']: r for r in pool}
    colors = {4: 'red', 5: 'cyan', 6: 'yellow', 7: 'magenta'}
    sheet = Image.new('RGB', (3*430, ((len(picks)+2)//3)*450), '#222')
    d0 = ImageDraw.Draw(sheet)
    cases = []
    for i, p in enumerate(picks):
        o = order[p['index']]
        it = inputs.item(o)
        pic = Image.fromarray(it['img'].permute(1, 2, 0).numpy())
        d = ImageDraw.Draw(pic)
        ann = {a['annotation_id']: a for a in rows[o['view_id']]['annotations']}
        for b, c, aid in zip(it['boxes'], it['cls'], it['ids']):
            d.rectangle(b.tolist(), outline=colors.get(int(c), 'lime'), width=3 if int(c) in colors else 1)
            if ann[int(aid)]['retained_fraction'] < 1-1e-9:
                d.rectangle([b[0]-4, b[1]-4, b[2]+4, b[3]+4], outline='white', width=2)
        sheet.paste(pic.resize((430, 430)), ((i % 3)*430, (i//3)*450))
        d0.text(((i % 3)*430+3, (i//3)*450+432), f"{p['reason'][6:]} {o['view_id']} e{o['epoch']} flip={it['flags']['flip']} aff={it['flags']['affine']} n={len(it['ids'])}", fill='white')
        cases.append(dict(reason=p['reason'], index=p['index'], view_id=o['view_id'], GT=len(it['ids']), flags={k: v for k, v in it['flags'].items()}))
    path = RF/'panel/training_inputs_representative.jpg'
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, quality=90)
    return dict(path=str(path), cases=cases, legend='red nodule, magenta hypertrophic, yellow atrophic, cyan melasma, lime other; white outline = clipped GT (visible >= 0.5)', review='PENDING_DIRECT_REVIEW')


def main():
    quiet_ultralytics()
    protected_check()
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    pool = read_jsonl(CF/'pool_manifest.jsonl')
    order = read_jsonl(CF/'sample_order.jsonl')
    task('F2-04', 'IN_PROGRESS', 'QA')
    out = {}
    with session('cpu', 'F2-04_geometry'):
        rt = nb1checks.roundtrip(pool)
        inputs = Inputs(pool, order, limit_GiB=1.)
        orc = nb1checks.affine_oracle(inputs.cache, pool)
        fb = nb1checks.fallback_rate(pool, order)
        fg = read_json(FT1R/'training_checks.json')['geometry']
        out['geometry'] = dict(roundtrip_max_source_px=rt, affine_oracle=orc, affine_fallback=fb, FT1_affine_fallback=fg['affine_fallback'],
                               equal_FT1=dict(oracle=orc == fg['affine_oracle'], roundtrip_within_0_1px=rt <= .1),
                               note='affine fallback counts differ from FT1 because full inputs sit at other (epoch, position) seeds in the FT2 order; same rule/code; recorded, not tuned')
        out['input_panel'] = panel(inputs, order, pool)
    with session('gpu', 'F2-04_training_checks'):
        eng = FT2Engine()
        s0 = step0(eng)
        write_json(RF/'step0_reproduction.json', s0)
        out['init_exact'] = eng.init_report['exact_equal_after_cast']
        out['effective_optimizer'] = eng.effective()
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
        mbs = [inputs.batch(order[i:i+2])[0] for i in range(0, 8, 2)]
        A, B = copy.deepcopy(eng.model), copy.deepcopy(eng.model)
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
        out['accumulation'] = dict(microbatch_losses=totals, relative_grad_difference=num/den, grad_norm=den, divided_by_4=False, note='BN per microbatch; not claimed equivalent to batch-8 BN')
        del A, B, critA, critB, gA, gB
        gc.collect()
        torch.cuda.empty_cache()
        w = [[inputs.batch(order[8*k+i:8*k+i+2])[0] for i in range(0, 8, 2)] for k in range(3)]
        opt_state_before = len(eng.optimizer.state)
        t1 = eng.window(w[0])
        t2 = eng.window(w[1])
        assert eng.steps == 2 and eng.ema.updates == 2
        path = UF/'checks/resume_test.pt'
        eng.save(path, position=16)
        t3 = eng.window(w[2])
        ref = {k: v.detach().clone() for k, v in eng.model.state_dict().items()}
        refema = {k: v.detach().clone() for k, v in eng.ema.ema.state_dict().items()}
        eng2 = FT2Engine()
        pos, _ = eng2.restore(path)
        t3b = eng2.window(w[2])
        dm = max(float((eng2.model.state_dict()[k].float()-ref[k].float()).abs().max()) for k in ref if ref[k].is_floating_point())
        de = max(float((eng2.ema.ema.state_dict()[k].float()-refema[k].float()).abs().max()) for k in refema if refema[k].is_floating_point())
        bn_eq = all(torch.equal(eng2.model.state_dict()[k], ref[k]) for k in ref if 'running' in k or 'num_batches' in k)
        out['counters'] = dict(windows=3, steps=eng.steps, EMA_updates=eng.ema.updates, attempts=[t1['attempts'], t2['attempts'], t3['attempts']], retries=eng.retries, optimizer_state_before_first_window=opt_state_before,
                               note='optimizer/EMA step only after the 4-microbatch window (Engine.window from NB1)')
        out['resume'] = dict(position=pos, loss_before=t3['loss_sum'], loss_after_resume=t3b['loss_sum'], loss_equal=t3['loss_sum'] == t3b['loss_sum'], model_max_abs_diff=dm, EMA_max_abs_diff=de, BN_equal=bn_eq,
                             restored=['model', 'BN', 'EMA', 'optimizer', 'scheduler', 'scaler', 'criterion', 'RNG', 'steps/epoch/position'])
        lrs = [2e-4*lr_factor(e) for e in range(EPOCHS)]
        c = eng2.criterion
        saved = (c.updates, c.o2m, c.o2o)
        o2m = []
        for _ in range(EPOCHS):
            c.update()
            o2m.append(c.o2m)
        c.updates, c.o2m, c.o2o = saved
        out['schedule'] = dict(lr_epoch1=lrs[0], lr_epoch60=lrs[-1], lr_ratio_end=lrs[-1]/lrs[0], criterion_updates=EPOCHS, o2m_after_1=o2m[0], o2m_final=o2m[-1], hyp_epochs=c.one2one.hyp.epochs)
        from scripts.post_pilot_inference_audit_v1.engine import PassPredictor, flatten
        from scripts.skin_multicondition_v1.recall_recovery import read_bgr
        ex = {}
        for name, m in [('EMA', eng2.ema.ema), ('live', eng2.model)]:
            pth = UF/f'checks/export_{name}.pt'
            export(m, pth, 0)
            st = torch.load(pth, map_location='cpu', weights_only=False)['model'].state_dict()
            src = m.state_dict()
            cast_eq = all(torch.equal(st[k], src[k].detach().cpu().half() if src[k].is_floating_point() else src[k].cpu()) for k in st)
            pred = PassPredictor(pth)
            img = read_bgr(DATA/'yolo/images/train/1.jpg')
            ps, ev, _ = pred.predict_image(img, 1, include_detail=False)
            ps2, _, _ = pred.predict_image(img, 1, include_detail=False)
            pred2 = PassPredictor(pth)
            ps3, _, _ = pred2.predict_image(img, 1, include_detail=False)
            ex[name] = dict(sha256=sha(pth), export_equals_fp16_cast=cast_eq, passes=len(ps), raw=len(flatten(ps)), repeat_identical=flatten(ps) == flatten(ps2), reload_identical=flatten(ps) == flatten(ps3),
                            decode_events=len(ev), cache_dtypes=sorted({str(e.get('cache_dtype')) for e in ev}), fp16=bool(pred.model.predictor.model.fp16))
            del pred, pred2
        ex['EMA_live_differ'] = ex['EMA']['sha256'] != ex['live']['sha256']
        out['export'] = ex
        out['peak_reserved_GiB'] = torch.cuda.max_memory_reserved()/2**30
    g = out['geometry']
    ok = (s0['status'] == 'PASS' and g['roundtrip_max_source_px'] <= .1 and g['equal_FT1']['roundtrip_within_0_1px'] and g['affine_oracle']['max_px_error'] <= 2 and out['loss_parity']['equal'] and out['loss_parity']['BN_restored']
          and out['accumulation']['relative_grad_difference'] < 1e-2 and out['counters']['steps'] == 3 and out['counters']['optimizer_state_before_first_window'] == 0
          and out['resume']['loss_equal'] and out['resume']['model_max_abs_diff'] == 0 and out['resume']['EMA_max_abs_diff'] == 0 and out['resume']['BN_equal']
          and out['schedule']['o2m_final'] == .1 and abs(out['schedule']['lr_ratio_end']-.01) < 1e-12 and ex['EMA_live_differ']
          and all(ex[n]['repeat_identical'] and ex[n]['reload_identical'] and ex[n]['export_equals_fp16_cast'] for n in ['EMA', 'live']))
    out.update(status='PASS' if ok else 'FAIL', at=now())
    write_json(RF/'training_checks.json', out)
    for f in (UF/'checks').glob('*.pt'):
        f.unlink()
    task('F2-04', 'DONE' if ok else 'BLOCKED', f"training_checks.json {out['status']} (accumulation {out['accumulation']['relative_grad_difference']:.4f}, resume exact {out['resume']['loss_equal']}), step0_reproduction.json {s0['status']}")
    print(out['status'], s0['status'], s0['rows'], out['accumulation']['relative_grad_difference'], out['resume'], out['schedule'], g['equal_FT1'], flush=True)
    assert ok


if __name__ == '__main__':
    main()
