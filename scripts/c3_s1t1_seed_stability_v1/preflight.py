"""Seed equivalence, current-machine resource projection and numerical QA.

No validation images or quality metrics are accessed. Cache capacity affects I/O
only; bounded partial residency is measured if current RAM cannot hold all views.
"""
import os
import traceback
import psutil
import numpy as np
import torch
from .common import *
from .engine import Engine,seed,rng,cpu
from .adapter import Adapter
from scripts.nb2_rfdetr_context_v1.adapter import Adapter as HistoricalAdapter
from scripts.nb2_rfdetr_context_v1.qa import same
from scripts.nb2_rfdetr_context_v1.resume_diagnostic import tensor_diffs

def tensor_hash(state):
    h=hashlib.sha256()
    for k,v in sorted(state.items()):
        h.update(k.encode());h.update(str(v.dtype).encode());h.update(str(list(v.shape)).encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def finite_state(value):
    if torch.is_tensor(value):assert torch.isfinite(value).all()
    elif isinstance(value,dict):
        for v in value.values():finite_state(v)
    elif isinstance(value,(tuple,list)):
        for v in value:finite_state(v)

def seed_checks():
    recipe=read_json(CF/'seed2026/effective_config.json')['recipe']
    seed(2026);old=HistoricalAdapter(recipe);model=old.build(True)
    historical=tensor_hash(model.state_dict());oldhead=tensor_hash(model.class_embed.state_dict())
    del model,old;gc.collect();torch.cuda.empty_cache()
    out={}
    for s in [2026,43,44]:
        seed(s);ad=Adapter(recipe,s);m=ad.build(True)
        head=tensor_hash(m.class_embed.state_dict());whole=tensor_hash(m.state_dict())
        assert all(torch.equal(v,m.transformer.enc_out_class_embed[i].state_dict()[k]) for i in range(13) for k,v in m.class_embed.state_dict().items())
        if s==2026:assert whole==historical and head==oldhead
        seed(s)
        draws=dict(python=__import__('random').random(),numpy=float(np.random.random()),torch=torch.rand(4).tolist(),cuda=torch.rand(4,device='cuda').cpu().tolist())
        out[s]=dict(model_initial_state_sha256=whole,head_sha256=head,RNG_probe=draws,all13heads_equal=True,from_COCO=True,
            load_report=ad.load_report,head_shape=list(m.class_embed.weight.shape))
        del m,ad;gc.collect();torch.cuda.empty_cache()
    assert len({r['head_sha256'] for r in out.values()})==3
    assert len({digest(r['RNG_probe']) for r in out.values()})==3
    report=dict(at=now(),status='PASS',seed2026_exact_all_model_tensors=True,seed2026_schedule_byte_identical=True,
        historical_model_initial_state_sha256=historical,seeds=out,
        worker_RNG='not applicable; no DataLoader/workers; synchronous per-input locally seeded augmentation',
        sampling=read_json(RF/'schedule_checks.json'),global_stochastic='explicit seed before build and reset after build; allCUDA plus Python/numpy/torch',
        unaffected_QA_reused=dict(file='reports/nb2_rfdetr_context_v1/continuation_01/training_checks_verified.json',
            sha256=sha(ROOT/'reports/nb2_rfdetr_context_v1/continuation_01/training_checks_verified.json'),
            scope=['geometry','labels','classmapping','officialcriterion','nativepostprocess','accumulation'],
            justification='window/batch bodies and Inputs/criterion unchanged; only explicit seed and own config paths/state metadata differ'))
    write_json(RF/'seed_wiring_checks.json',report)

def warm(e):
    e.inputs.cache.limit=8*2**30;st=time.perf_counter();stopped=False
    for j,v in enumerate(sorted({o['view_id'] for o in e.order},key=lambda v:(e.inputs.pool[v]['parent_image_id'],v))):
        if psutil.virtual_memory().available<.75*2**30:
            stopped=True;break
        e.inputs.cache.get(v)
        if (j+1)%200==0:print('CACHE',j+1,'RAM_GiB',round(psutil.virtual_memory().available/2**30,2),flush=True)
    e.inputs.cache._src=(None,None);gc.collect()
    if stopped:e.inputs.cache.limit=e.inputs.cache.bytes
    assert e.inputs.cache.bytes>0
    return dict(seconds=time.perf_counter()-st,bytes=e.inputs.cache.bytes,limit_bytes=e.inputs.cache.limit,
        views=len(e.inputs.cache.data),pool_views=len(e.pool),all_resident=len(e.inputs.cache.data)==len(e.pool),
        RAM=psutil.virtual_memory()._asdict(),RAM_reserve_bytes=int(.75*2**30))

def numerical(e,s):
    # Complete-state roundtrip and next-step continuation under the existing NB2 tolerance.
    path=UF/f'qa/seed{s}_boundary.pt';e.save(path)
    ck=e.restore(path);same(ck,e.state())
    a=e.window();expected=e.state();finite_state(expected['model']);finite_state(expected['ema']);finite_state(expected['optimizer'])
    e.restore(path);b=e.window();actual=e.state()
    same(expected['rng'],actual['rng'])
    for k in ['position','calls','successful','skips','ema_updates','scheduler','scaler']:same(expected[k],actual[k],k)
    differences=tensor_diffs(expected,actual)
    write_json(RF/f'qa_resume_seed{s}.json',dict(at=now(),seed=s,exact_serialization=True,
        exact_RNG_counters_sampler=True,loss_abs_difference=abs(a['loss']-b['loss']),differences=differences,
        passed=all(x['allclose_1e6_1e5'] and not x['nonfinite'] for x in differences) and abs(a['loss']-b['loss'])<=1e-5))
    assert all(x['allclose_1e6_1e5'] and not x['nonfinite'] for x in differences)
    assert abs(a['loss']-b['loss'])<=1e-5 and a['order']==b['order']
    assert e.ema.updates==e.calls==e.successful+e.skips
    images,_,_=e.batch(e.order[:2]);e.ema.module.eval()
    export=UF/f'qa/seed{s}_EMA.pt';torch.save(dict(model=cpu(e.ema.module.state_dict())),export)
    with torch.no_grad():p=e.adapter.predict(e.ema.module,images[0])
    reload=torch.load(export,map_location='cpu',weights_only=False)
    e.ema.module.load_state_dict(reload['model'],strict=True)
    with torch.no_grad():q=e.adapter.predict(e.ema.module,images[0])
    assert np.allclose(p[0],q[0],atol=1e-4,rtol=0) and np.allclose(p[1],q[1],atol=1e-6,rtol=0) and p[2]==q[2]
    assert len(p[1])==500 and set(p[2])<=set(range(8))
    return dict(status='PASS',serialization='EXACT_FULL_STATE',resume='PASS_WITH_EXISTING_TOLERANCE',
        max_abs_floating_difference=max([x['max_abs'] for x in differences],default=0),loss_abs_difference=abs(a['loss']-b['loss']),
        exact_RNG_counters_sampler=True,EMA_updates=e.ema.updates,calls=e.calls,AMP_skips=e.skips,finite_live_EMA_optimizer=True,
        EMA_export_reload='PASS_BOX1e-4_SCORE1e-6_CLASS_EXACT',boundary_sha256=sha(path),export_sha256=sha(export))

def main():
    assert not (RF/'resource_check.json').exists()
    assert not (ROOT/'runs/skin_multicondition_v1/gpu.lock').exists()
    query=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True)
    assert not query.strip(),query
    owner=UF/'gpu_owner.json'
    with owner.open('x',encoding='utf8') as f:json.dump(dict(pid=os.getpid(),process_created=psutil.Process().create_time(),at=now()),f)
    t=time.perf_counter();ct=time.process_time();rows=[]
    report=dict(at=now(),status='RUNNING',main_started=False,budget=LIMITS,
        environment=dict(GPU=subprocess.check_output(['nvidia-smi'],text=True),RAM=psutil.virtual_memory()._asdict()),
        protocol_sha256=sha(RF/'protocol_lock.json'))
    write_json(RF/'resource_check.json',report)
    qa=dict(status='NOT_RUN',reason='pending measured whole-round resource eligibility',main_started=False)
    try:
        if (RF/'seed_wiring_checks.json').exists():
            assert read_json(RF/'seed_wiring_checks.json')['status']=='PASS'
        else:seed_checks()
        e=Engine(43);report['cache']=warm(e)
        wt=time.perf_counter();wc=time.process_time()
        for i in range(50):
            r=e.window();rows.append(r)
            with (UF/'preflight_steps.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(r,allow_nan=False)+'\n')
            storage()
            if (i+1)%5==0:print('PREFLIGHT',i+1,'seconds',round(r['seconds'],3),'loss',round(r['loss'],3),'AMPskips',e.skips,flush=True)
        median=float(np.median([r['seconds'] for r in rows[5:]]));cpu_per_window=(time.process_time()-wc)/50
        total=median*11400*1.15+1800+used_gpu()+(time.perf_counter()-t)
        cpu_est=cpu_per_window*11400*1.15+600+sum(x.get('CPU_process_seconds',0) for x in read_json(RF/'gpu_sessions.json'))+(time.process_time()-ct)
        report.update(median_window_seconds=median,projected_train_two_seconds=median*11400,
            projected_total_gpu_seconds=total,CPU_per_window_seconds=cpu_per_window,projected_total_CPU_seconds=cpu_est,
            method='median afterfirst5 of50 exact-config windows *11400 *1.15 +1800s QA/inference/eval +elapsed technical GPU wall; CPU measuredprocess perwindow *11400 *1.15 +600s +elapsed',
            completed_windows=len(rows),successful_updates=e.successful,AMP_skips=e.skips,EMA_updates=e.ema.updates,
            peak_reserved_bytes=torch.cuda.max_memory_reserved())
        report['projected_CPU_only_wall_seconds']=900
        report['CPU_budget_convention']='user clarified CPU-only phase wall; host process CPU in GPU phases reported separately'
        if total>43200:
            report.update(status='RESOURCE_NOT_READY',reason='measured projection exceeds whole-round GPU12h budget; no main allowed')
        else:
            checks={43:numerical(e,43)}
            del e;gc.collect();torch.cuda.empty_cache()
            e=Engine(44);warm(e)
            for _ in range(3):e.window()
            checks[44]=numerical(e,44)
            qa=dict(at=now(),status='PASS',checks=checks,accumulation='same unchanged Engine.window and reused NB2 accumulation QA',
                contract=read_json(ROOT/'reports/nb2_rfdetr_context_v1/continuation_01/numerical_QA_contract.json'),main_started=False)
            report.update(status='RESOURCE_MEASUREMENT_PASS',reason='both new runs projected eligible; execution lock still required before main')
    except BaseException as ex:
        report.update(status='TECHNICAL_FAILURE',error=repr(ex),traceback=traceback.format_exc())
        raise
    finally:
        report.update(elapsed_seconds=time.perf_counter()-t,CPU_process_seconds=time.process_time()-ct,finished_at=now(),disk=storage())
        write_json(RF/'resource_check.json',report);write_json(RF/'training_checks.json',qa)
        sessions=read_json(RF/'gpu_sessions.json');sessions.append(dict(name='seed_wiring_resource_numerical_preflight',seconds=report['elapsed_seconds'],CPU_process_seconds=report['CPU_process_seconds'],status=report['status']))
        write_json(RF/'gpu_sessions.json',sessions)
        owner.rename(UF/f'gpu_owner_completed_preflight_{os.getpid()}.json')
        print('PREFLIGHT_RESULT',report['status'],report.get('projected_total_gpu_seconds'),report.get('projected_total_CPU_seconds'),flush=True)

if __name__=='__main__':main()
