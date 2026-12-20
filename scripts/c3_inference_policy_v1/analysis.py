"""Bounded post-evaluation audits for nodule,papule,tiny and2x2 interaction."""
from .common import *
from .backend import Cache,record,np

def analyze(coco,records,caches,traces,hm,metrics,aps,historical,old_maps,scopes,folds,check):
    group={i:f['group'] for f in folds for i in f['held_ids']}
    matched={f'{sys}_{p}':caches[f'{sys}_{p[:2]}'].matched_ids(hm[sys][p]) for sys in SYSTEMS for p in POLICIES}
    matched['C3_historical']=caches['C3_S0'].matched_ids(old_maps['C3'])
    matched['C2_historical']=caches['C2_S0'].matched_ids(old_maps['C2_historical'])
    nbcache=Cache(coco,read_jsonl(OLD/'predictions/NB2_control.jsonl'))
    matched['NB2_control_historical']=nbcache.matched_ids(old_maps['NB2_control'])
    assert matched['C3_S0T0']==matched['C3_historical']
    assert matched['C2_S0T0']==caches['C2_S0'].matched_ids(old_maps['C2_control'])
    ground=caches['C3_S0'].ann;gtrows=[]
    for aid,g in sorted(ground.items()):
        gtrows.append(dict(annotation_id=aid,image_id=g['image_id'],group=group[g['image_id']],class_id=g['cls'],label=LABELS[g['cls']],size=g['size'],VAL38_included=g['image_id'] not in [155,86],
            **{name:aid in values for name,values in matched.items()}))
    write_csv(RF/'GT_transitions.csv',gtrows,list(gtrows[0]))
    pairs=[]
    for sys in SYSTEMS:
        for effect,baseline,candidate in [('selector_at_T0','S0T0','S1T0'),('selector_at_T1','S0T1','S1T1'),('threshold_at_S0','S0T0','S0T1'),('threshold_at_S1','S1T0','S1T1'),('joint','S0T0','S1T1')]:
            pairs.append((sys+'_'+effect,sys+'_'+baseline,sys+'_'+candidate))
    pairs.extend([('main_vs_C2_same','C2_S1T1','C3_S1T1'),('main_vs_C2_historical','C2_historical','C3_S1T1'),('main_vs_NB2_control_historical','NB2_control_historical','C3_S1T1')])
    summaries=[];tiny=[]
    for scope,ids in scopes.items():
        iset=set(ids)
        for name,baseline,candidate in pairs:
            for k in range(8):
                support={aid for aid,g in ground.items() if g['image_id'] in iset and g['cls']==k}
                b=matched[baseline]&support;a=matched[candidate]&support
                summaries.append(dict(comparison=name,scope=scope,class_id=k,label=LABELS[k],GT=len(support),baseline_TP=len(b),candidate_TP=len(a),gain=len(a-b),loss=len(b-a),
                    gain_GT_ids=json.dumps(sorted(a-b)),loss_GT_ids=json.dumps(sorted(b-a))))
                support={aid for aid in support if ground[aid]['size']=='lt8px'};a=matched[candidate]&support;b=matched[baseline]&support
                tiny.append(dict(comparison=name,scope=scope,class_id=k,label=LABELS[k],GT=len(support),gain=len(a-b),loss=len(b-a),net_TP=len(a)-len(b),gain_GT_ids=json.dumps(sorted(a-b)),loss_GT_ids=json.dumps(sorted(b-a))))
    write_csv(RF/'GT_transition_summary.csv',summaries,list(summaries[0]));write_csv(RF/'tiny_GT_changes_by_class.csv',tiny,list(tiny[0]))
    image_rows=[];nodule=[];coverage=[]
    for sys in SYSTEMS:
        full=[]
        for im in coco['images']:
            tr=traces[sys][im['id']];full.append(record(im['id'],im['width'],im['height'],tr['selected'],tr['NMS']))
        pre=Cache(coco,full);before_nodes={i for i in pre.matched_ids(hm[sys]['S0T0']) if ground[i]['cls']==4}
        for p in POLICIES:
            if p.endswith('T1'):
                baseline=p[:2]+'T0'
                assert {i for i in matched[f'{sys}_{p}'] if ground[i]['cls']==4}=={i for i in matched[f'{sys}_{baseline}'] if ground[i]['cls']==4}
            for im in coco['images']:
                iid=im['id'];cache=caches[f'{sys}_{p[:2]}'];mm=cache.metrics(hm[sys][p],[iid]);tr=traces[sys][iid]
                for k,v in enumerate(mm['per_class']):image_rows.append(dict(system=sys,policy=p,image_id=iid,group=group[iid],class_id=k,**v))
                b={i for i in before_nodes if ground[i]['image_id']==iid};a={i for i in matched[f'{sys}_{p}'] if ground[i]['image_id']==iid and ground[i]['cls']==4}
                th=hm[sys][p][iid][4];selected=tr['top500'] if p[:2]=='S0' else tr['S1']
                before=[i for i in tr['NMS'] if tr['selected'][i]['class_id']==4]
                after=[i for i in selected if tr['selected'][i]['class_id']==4]
                nodule.append(dict(system=sys,policy=p,image_id=iid,threshold4=th,NMS_B0_nodule=len(before),selected_B0_nodule=len(after),
                    above_threshold_before=sum(tr['selected'][i]['detector_score']>=th for i in before),above_threshold_after=sum(tr['selected'][i]['detector_score']>=th for i in after),
                    TP_before_selector=len(b),TP_after_selector=len(a),FP_after_selector=mm['per_class'][4]['FP'],lost_GT_ids=json.dumps(sorted(b-a)),gained_GT_ids=json.dumps(sorted(a-b))))
        for scope,ids in scopes.items():
            for stage,cache in [('FULL_NMS',pre),('S0',caches[sys+'_S0']),('S1',caches[sys+'_S1'])]:
                check();m=cache.metrics([.001]*8,ids);target=historical['C2_historical'][scope]['per_class'][2]['recall']-.02
                coverage.append(dict(system=sys,scope=scope,stage=stage,diagnostic_not_operating_point=True,GT=m['GT'],max_threshold_prefix_TP=m['TP'],
                    papule_GT=m['per_class'][2]['GT'],max_papule_TP=m['per_class'][2]['TP'],max_papule_recall=m['per_class'][2]['recall'],historical_papule_guard_target=target,
                    papule_floor_below_historical_guard=m['per_class'][2]['recall']<target-EPS,tiny_GT=m['per_size']['lt8px']['GT'],max_tiny_TP=m['per_size']['lt8px']['TP'],max_tiny_recall=m['small_recall']))
    write_csv(RF/'operating_by_image.csv',image_rows,list(image_rows[0]));write_csv(RF/'nodule_selector_audit.csv',nodule,list(nodule[0]));write_csv(RF/'proposal_prefix_bounds.csv',coverage,list(coverage[0]))
    effects=[]
    def value(sys,p,scope,name):
        m=metrics[sys][p][scope]
        if name=='AP50_95':return aps[(sys,p[:2],scope)]['AP50_95']
        if name=='tiny_TP':return m['per_size']['lt8px']['TP']
        for label,k in [('papule',2),('nodule',4),('hypertrophic',7)]:
            if name.startswith(label+'_'):return m['per_class'][k][name.split('_')[-1]]
        return m[name]
    names=['TP','FP','recall','small_recall','precision','FP_per_image','AP50_95','macro_F1','papule_TP','papule_FP','nodule_TP','nodule_FP','hypertrophic_TP','hypertrophic_FP','tiny_TP']
    for sys in SYSTEMS:
        for scope in scopes:
            for name in names:
                v={p:value(sys,p,scope,name) for p in POLICIES}
                selector=v['S1T0']-v['S0T0'];threshold=v['S0T1']-v['S0T0'];interaction=v['S1T1']-v['S1T0']-v['S0T1']+v['S0T0'];joint=v['S1T1']-v['S0T0']
                assert abs(joint-selector-threshold-interaction)<1e-9
                if name=='AP50_95':assert abs(threshold)<1e-12 and abs(interaction)<1e-12
                effects.append(dict(system=sys,scope=scope,metric=name,**v,selector_at_T0=selector,threshold_at_S0=threshold,interaction=interaction,joint=joint,
                    selector_at_T1=v['S1T1']-v['S0T1'],threshold_at_S1=v['S1T1']-v['S1T0']))
    write_csv(RF/'factor_effects.csv',effects,list(effects[0]))
    costs=[]
    for sys in SYSTEMS:
        for scope in scopes:
            for effect,bp,cp in [('selector_at_T0','S0T0','S1T0'),('selector_at_T1','S0T1','S1T1'),('threshold_at_S0','S0T0','S0T1'),('threshold_at_S1','S1T0','S1T1'),('joint','S0T0','S1T1')]:
                b=metrics[sys][bp][scope];a=metrics[sys][cp][scope];dt=a['per_class'][2]['TP']-b['per_class'][2]['TP'];df=a['per_class'][2]['FP']-b['per_class'][2]['FP']
                costs.append(dict(system=sys,scope=scope,effect=effect,baseline=bp,candidate=cp,papule_TP_delta=dt,papule_FP_delta=df,FP_per_added_TP=df/dt if dt>0 else None,
                    total_TP_delta=a['TP']-b['TP'],total_FP_delta=a['FP']-b['FP'],precision_delta=a['precision']-b['precision'],FP_per_image_delta=a['FP_per_image']-b['FP_per_image']))
    write_csv(RF/'papule_FP_cost.csv',costs,list(costs[0]))
    write_json(RF/'analysis_summary.json',dict(at=now(),status='COMPLETE',GT_rows=len(gtrows),source_budget_uses_GT=False,
        note='prefix bounds apply only to fixed native proposals,NMS,selector and greedy evaluator;absence of binding bounds does not prove a feasible precision/FP point exists;heuristic failure does not prove impossibility'))
