"""Same bounded threshold/gate protocol for all three fixed final checkpoints."""
from collections import Counter
import numpy as np
from .common import *
from .search import search
from scripts.skin_multicondition_v4.cache import Cache,metric_counts
from scripts.skin_multicondition_v4.gates import gate

def main():
    assert all(read_json(UD/a/'run_manifest.json')['status']=='COMPLETE' for a in ['control','candidate'])
    cfg=read_json(CD/'protocol.json');coco=read_json(DATA/'coco/val.json');folds=read_json(ROOT/'reports/skin_multicondition_v3_1/fold_manifest.json')['folds'];names=['B0','control','candidate']
    records={n:read_jsonl(RD/'validation'/n/'predictions.jsonl') for n in names};caches={n:Cache(coco,r) for n,r in records.items()};bc=caches['B0']
    aps={n:read_json(RD/'validation'/n/'metrics.json') for n in names};rows=[];per_class=[];fits={};held_maps={n:{} for n in names};unsupported={n:[] for n in names}
    assert all(len(records[n])==40 for n in names)
    with session('cpu','equal_full_and_held_group_threshold_search') as deadline:
        task(8,'IN_PROGRESS','27 locked full/held-group problems; same methods for B0/control/candidate')
        for n in names:
            path=RD/'threshold_search'/f'{n}_full';result=read_json(path/'result.json') if (path/'result.json').exists() else search(coco,records[n],bc,path)
            assert result['protocol_sha256']==sha(CD/'protocol.json') and result['evaluations']<=21000
            fits[n]=result
            for fold in folds:
                assert time.monotonic()<deadline-60
                path=RD/'threshold_search'/f"{n}_{fold['name']}"
                r=read_json(path/'result.json') if (path/'result.json').exists() else search(coco,records[n],bc,path,fold['fit_ids'],fold['held_ids'])
                assert r['protocol_sha256']==sha(CD/'protocol.json') and r['evaluations']<=21000
                held_maps[n].update({iid:r['thresholds'] for iid in fold['held_ids']})
                unsupported[n].extend(dict(fold=fold['name'],class_id=k) for k in r['unsupported_classes'] if k in PROTECTED)
                print('THRESHOLDS',n,fold['name'],r['evaluations'],flush=True)
            assert set(held_maps[n])==set(bc.ids)
        fixed=bc.metrics(THRESHOLDS);held={n:caches[n].metrics(held_maps[n]) for n in names};full={n:fits[n]['fit_metrics'] for n in names}
        def add(label,m,ap,scope,threshold_method):
            rows.append(dict(model=label,scope=scope,threshold_method=threshold_method,**{k:m[k] for k in ['TP','FP','FN','GT','recall','small_recall','precision','FP_per_image','macro_recall','macro_acne_recall','macro_F1']},AP50=ap['AP50'],AP500=ap['AP500']))
            per_class.extend(dict(model=label,scope=scope,**c) for c in m['per_class'])
        add('B0_history',read_json(ROOT/'reports/skin_multicondition_v4/baseline.json')['metrics'],aps['B0'],'full40','historical frozen thresholds, old results preserved')
        add('B0_corrected',fixed,aps['B0'],'full40','historical frozen thresholds, current wrapper')
        for n in names:
            add('B0_new' if n=='B0' else n,full[n],aps[n],'full40','same fit-only bounded refit')
            add('B0_new' if n=='B0' else n,held[n],aps[n],'merged_held40','8 fixed source-group held fits')
        gates={}
        for n in ['control','candidate']:
            g=dict(full_vs_deployed=gate(full[n],fixed,aps[n]['AP500'],aps['B0']['AP500']),
                full_vs_B0_new=gate(full[n],full['B0'],aps[n]['AP500'],aps['B0']['AP500'],True),
                held_vs_deployed=gate(held[n],fixed,aps[n]['AP500'],aps['B0']['AP500']),
                held_vs_B0_new=gate(held[n],held['B0'],aps[n]['AP500'],aps['B0']['AP500'],True),unsupported_protected=unsupported[n]+unsupported['B0'])
            g['passes']=all(g[k]['passes'] for k in ['full_vs_deployed','full_vs_B0_new','held_vs_deployed','held_vs_B0_new']) and not g['unsupported_protected'];gates[n]=g
        write_csv(RD/'comparison.csv',rows,list(rows[0]));write_csv(RD/'per_class.csv',per_class,list(per_class[0]));write_json(RD/'gates.json',gates)
        write_json(RD/'threshold_results.json',dict(at=now(),full=fits,held_thresholds=held_maps,held_metrics=held,full_metrics=full,unsupported=unsupported,checkpoint_selection='final20-epoch live only',all_models_same_search=True,groups='8 inferred source groups, not verified patients'))
        # Paired group resampling, with every numerator/denominator recomputed.
        rng=np.random.default_rng(2026);counts={n:np.stack([caches[n].counts(held_maps[n],f['held_ids']) for f in folds]) for n in names}
        gt=np.stack([bc.denominators(f['held_ids'])[0] for f in folds]);sizes=np.stack([bc.denominators(f['held_ids'])[1] for f in folds]);ns=np.array([len(f['held_ids']) for f in folds]);samples={n:[] for n in names}
        for _ in range(2000):
            ix=rng.integers(0,8,8)
            for n in names:
                m=metric_counts(counts[n][ix].sum(0),gt[ix].sum(0),sizes[ix].sum(0),int(ns[ix].sum()))
                samples[n].append([m['recall'],m['small_recall'],m['precision'],m['FP_per_image'],*[m['per_class'][k]['recall'] for k in PROTECTED]])
        labels=['recall','small_recall','precision','FP_per_image','nodule_recall','atrophic_scar_recall','hypertrophic_scar_recall'];ci={}
        for a,b in [('control','B0'),('candidate','B0'),('candidate','control')]:
            delta=np.array(samples[a],float)-np.array(samples[b],float);ci[a+'-'+b]={}
            for k,label in enumerate(labels):
                v=delta[:,k];v=v[np.isfinite(v)];ci[a+'-'+b][label]=dict(CI95=np.quantile(v,[.025,.975]).tolist() if len(v) else None,valid_repeats=len(v))
        write_json(RD/'paired_group_bootstrap.json',dict(at=now(),repeats=2000,seed=2026,unit='8 inferred source groups, development val reused; not independent patients',results=ci))
        transitions=[];refids=bc.matched_ids(held_maps['B0'])
        for n in ['control','candidate']:
            hit=caches[n].matched_ids(held_maps[n]);annotations={a['id']:a for a in coco['annotations']}
            for aid,a in annotations.items():transitions.append(dict(model=n,annotation_id=aid,image_id=a['image_id'],label=LABELS[a['category_id']-1],B0_new_TP=aid in refids,new_TP=aid in hit))
        write_csv(RD/'held_GT_transitions.csv',transitions,list(transitions[0]))
        passed=[n for n in ['candidate','control'] if gates[n]['passes']]
        outcome='QUALIFIED_INITIAL_SIGNAL' if passed else 'NOT_QUALIFIED'
        write_json(RD/'decision.json',dict(at=now(),status='RESULTS_READY',outcome=outcome,qualifying_arms=passed,gates=gates,
            primary='final20 epoch LIVE',no_deployment=True,active_serving_changed=False,test_used=False,
            next_action='PLAN_PAIRED_SEED_CONFIRMATION_WITH_FIXED_PROTOCOL' if passed else 'STOP_LR_SEARCH_AND_AUDIT_EXISTING_DATA_LABEL_DISTRIBUTION',
            single_seed=True,development_validation_reused=True))
        task(8,'DONE','Equal27 threshold fits, full+held gates, comparison/per_class and paired group bootstrap')
    print('EVALUATION COMPLETE',outcome,passed,flush=True)

if __name__=='__main__':main()
