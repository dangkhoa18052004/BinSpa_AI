"""Freeze design before any new seed quality measurements."""
import ast
from collections import Counter
from .common import *
from scripts.c2_seed_stability_v1.schedule import generate
from scripts.nb1_parent_context_v1.schedule import audit

def main():
    assert not (RF/'protocol_lock.json').exists()
    for d in (CF,RF,UF,CODE):d.mkdir(parents=True,exist_ok=True)
    protected=set(subprocess.check_output(['git','ls-files','-m'],cwd=ROOT,text=True).splitlines())
    for folder in ['configs/nb2_rfdetr_context_v1','scripts/nb2_rfdetr_context_v1','reports/nb2_rfdetr_context_v1',
                   'configs/c3_inference_policy_v1','scripts/c3_inference_policy_v1','reports/c3_inference_policy_v1',
                   'scripts/nb1_parent_context_v1','scripts/c2_seed_stability_v1','configs/ft2_shifted_context_v1']:
        protected.update(p.relative_to(ROOT).as_posix() for p in (ROOT/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    for p in [INIT,DATA/'coco/train.json',DATA/'coco/val.json',FOLDS,
              ROOT/'runs/nb2_rfdetr_context_v1/continuation_01/train/final_EMA.pt']:
        protected.add(p.relative_to(ROOT).as_posix())
    previous=read_json(ROOT/'configs/c3_inference_policy_v1/protocol.json')
    protected.update(previous['raw_hashes'])
    hh={p:sha(ROOT/p) for p in sorted(protected)}
    write_json(RF/'protected_files.json',dict(at=now(),hashes=hh))
    assert sha(INIT)==INIT_SHA
    assert sha(ROOT/'runs/nb2_rfdetr_context_v1/continuation_01/train/final_EMA.pt')=='4663ffab4c4a00e63049707071a926d1d929d1a56f2c0996892082a96e8a07c6'
    config=read_json(ROOT/'configs/nb2_rfdetr_context_v1/effective_config.json')
    poolpath=ROOT/'configs/ft2_shifted_context_v1/pool_manifest.jsonl';pool=read_jsonl(poolpath)
    assert sha(poolpath)=='36dd87d34712336e759a9f749d074502e9fc3151a5bc98115cbd4f9e451903d9'
    summaries={};orders={}
    for s in [2026,43,44]:
        cf=CF/f'seed{s}';cf.mkdir()
        shutil.copyfile(poolpath,cf/'pool_manifest.jsonl')
        order,repairs,count=generate(pool,s);again,_,_=generate(pool,s);assert order==again
        jsonl(cf/'sample_order.jsonl',order);orders[s]=order
        if s==2026:assert sha(cf/'sample_order.jsonl')==sha(ROOT/'configs/ft2_shifted_context_v1/sample_order.jsonl')
        assert len(order)==45600 and Counter(o['epoch'] for o in order)==Counter({e:760 for e in range(1,61)})
        parents={o['parent_id'] for o in order};assert len(parents)==190
        assert all(Counter(o['parent_id'] for o in order if o['epoch']==e)==Counter({p:4 for p in parents}) for e in range(1,61))
        assert all(order[i]['parent_id']!=order[i+1]['parent_id'] for i in range(0,45600,2))
        assert sum(o['slot']==0 for o in order)==11400
        exposures,summary=audit(pool,order,count);summary.update(seed=s,inputs=len(order),microbatches=22800,calls=5700,collision_repairs=repairs,
            order_sha256=sha(cf/'sample_order.jsonl'),pool_sha256=sha(cf/'pool_manifest.jsonl'),deterministic_regeneration=True)
        assert summary['every_safe_tile_used']
        write_csv(RF/f'sampling_exposure_seed{s}.csv',exposures,list(exposures[0]));summaries[s]=summary
        write_json(cf/'effective_config.json',dict(config,seed=s,budget=LIMITS))
    assert all(orders[a]!=orders[b] for a,b in [(2026,43),(2026,44),(43,44)])
    assert all(any(x['augmentation_seed']!=y['augmentation_seed'] for x,y in zip(orders[a],orders[b])) for a,b in [(2026,43),(2026,44),(43,44)])
    write_json(RF/'schedule_checks.json',dict(status='PASS',seed2026_byte_identical=True,seeds=summaries))
    protocol=dict(at=now(),status='DESIGN_LOCKED',version=VERSION,seeds=[2026,43,44],new_seeds=[43,44],reuse_seed2026='reports/c3_inference_policy_v1 C3 S1T1; final EMA60 NB2 continuation_01',
        purpose='development seed stability; no winner, independent validation, or deployment',budgets=LIMITS,
        recipe='same NB2 numerical recipe; full8 classes; clean original COCO init; 60 epochs;45600 inputs; micro2 accumulation4; final EMA60 only',
        effective_config_hashes={s:sha(CF/f'seed{s}/effective_config.json') for s in [2026,43,44]},
        seed_wiring=dict(init='seed all RNG before official build; reset fresh shared9-logit head with explicit seed',model='reset Python/numpy/torch/CUDA after build exactly as historical',
            sampling='same parameterized NB1 generator verified byte-identical2026; fixed FT2 pool and464 shifted windows',augmentation='SeedSequence([seed,epoch,position]); same local random.Random and np.RandomState',
            workers='none: synchronous Inputs.cpu_batch, no worker RNG',resume='restore Python/numpy/torch/allCUDA RNG, full live/EMA/AdamW/scheduler/scaler/counters/sampler and hashes'),
        inference='exact NB2 native300 query /500 query-class pairs; floor.001; FP32 noTF32; full+P0 tiles1920 overlap.25; pad114 right/bottom to32',
        routing='NB2 classes0,1,2,3,5,6,7 + unchanged B0 class4; no ensemble',
        S1='reuse scripts.c3_inference_policy_v1.selector.source_budget; full class NMS.70 kept set;63/437;unused redistribution;stable score/ties;no prequota2000 cap',
        T1='reuse exact historical T0 grids/initial indices plus T1 search; fixed currentfold C2 historical class4 theta;7free; baseObjective AND addedfitconstraints;65quantiles;6starts;6rounds;21000budget;unchangedties',
        evaluation=dict(primary='VAL40 8x35fit/5held merged; no held fitting',secondary='VAL38 remove155/86 from held only without refit',AP='selector output before operating thresholds',
            legacy_full_fit='optional same fixed search on full40 only for legacy resubstitution gates, never primary or checkpoint selection',baselines=['C2 historical','C2 S1T1'],
            no_feasible='locked heuristic least-violation output descriptive only; not feasible PASS; not proof of nonexistence'),
        aggregate_goals=dict(recall_gain_min=.01,tiny_gain_min=.02,precision_delta_min=0,FP_per_image_delta_max=0,AP50_95_delta_min=0,epsilon=1e-12,comparison='every seed against BOTH fixed baselines on VAL40'),
        decision_order=['TECHNICAL_FAILURE','INCOMPLETE_RESOURCE','SEED_SENSITIVE','STABLE_AGGREGATE_GAIN_WITH_CLASS_TRADEOFF','STABLE_AGGREGATE_GAIN_WITH_VARIABLE_CLASS_GUARDS'],
        stability_definitions=dict(SEED_SENSITIVE='any of5 aggregate goals fails for any of3 seeds vs either baseline',
            STABLE_AGGREGATE_GAIN_WITH_CLASS_TRADEOFF='all aggregate goals pass all3; identical boolean per-class-guard pattern across seeds and persistent failures',
            STABLE_AGGREGATE_GAIN_WITH_VARIABLE_CLASS_GUARDS='all aggregate goals pass all3; per-class-guard pattern differs across seeds',
            guard_pattern='TP and precision>=baseline-.02 for nodule/hypertrophic; recall>=baseline-.02 for other6; both baselines; fixedcanonical order',
            qualification='feasibility reported separately; any failedfold precludes configuration PASS regardless of descriptive stability label'),
        aggregation='mean, sampleSD ddof1,min,max,condition passcounts; GT TP0/1/2/3 seeds; image/group contributions; no bootstrap or independent-cohort claim',
        known_before=dict(seed2026_status='INFERENCE_GAIN_BUT_SYSTEM_TRADEOFF',aggregate_goals_pass=True,papule_TP=472,nodule_TP=17,hypertrophic_TP=38,
            papule_guard_failed_both_baselines=True,hypertrophic_TP_guard_failed_vs_C2S1T1=True,source=sha(OLD/'decision.json')),
        stopping='only technical failure, elapsed/projection over budget, nonfinite loss/state, irrecoverable data/hash/checkpoint mismatch or RAM/disk/OOM; no metric-based stopping;43not scored to decide44',
        resource_projection='50 exact-config optimizer windows; discard first5; median*11400*1.15 +1800s QA/infer/eval reserve +elapsed technical GPU time;12h total; fullcache8GiB if RAM permits0.75GiB reserve; no system changes',
        protected_hashes_sha256=sha(RF/'protected_files.json'),data_init_code_hashes=hh,
        numerical_contract=read_json(ROOT/'reports/nb2_rfdetr_context_v1/continuation_01/numerical_QA_contract.json'),
        prohibitions=['test45','history edits','data/label/split edits','extra seed/epoch/recipe/checkpoint','serving/API','kill user apps','deploy','commit/push','data deletion'])
    write_json(CF/'protocol.json',protocol);write_json(RF/'protocol_lock.json',protocol)
    write_json(RF/'gpu_sessions.json',[])
    print('DESIGN_LOCKED',len(hh),'protected files',storage(),flush=True)

if __name__=='__main__':main()
