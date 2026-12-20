"""Execute the fixed C3/C2 x selector x threshold2x2 on CPU raw caches."""
from .common import *
from .backend import *
from .selector import source_budget,identity
from .search import T1,diagnostics
from collections import Counter

def key(system,selector):return f'{system}_{selector}'
def original_name(system):return 'C3' if system=='C3' else 'C2_control'
def image_map(results,folds):return {i:results[f['name']]['thresholds'] for f in folds for i in f['held_ids']}

def get_references(coco,records,caches,old,old_maps,anchors,scopes,check):
    output={};ap_values={}
    for label,system in [('C3_historical','C3'),('C2_control','C2'),('C2_historical','C2')]:
        check();source='C3' if label=='C3_historical' else label
        th=old_maps[source];cache=caches[key(system,'S0')];output[label]={}
        for scope,ids in scopes.items():
            oldscope='S0' if scope=='VAL40' else 'S3';mm=cache.metrics(th,ids)
            assert not compare_metrics(mm,old['metrics'][source][oldscope]),(label,scope,'counts')
            apkey=(system,'S0',scope)
            if apkey not in ap_values:
                co,rr=subset(coco,records[key(system,'S0')],ids);ap_values[apkey]=coco_metrics(co,validate_predictions(co,rr,500),500)
            ap=ap_values[apkey];expected=old['AP'][source][oldscope]
            for metric in ['AP50','AP50_95']:assert abs(ap[metric]-expected[metric])<=1e-9
            for lab in LABELS:
                for metric in ['AP50','AP50_95']:assert abs(ap['per_class'][lab][metric]-expected['per_class'][lab][metric])<=1e-9
            output[label][scope]=dict(status='PASS',metrics=mm,AP=ap)
        print('REFERENCE_PASS',label,flush=True)
    write_json(RF/'reference_reproduction.json',dict(at=now(),status='PASS',references=output,core_records_exact=True,
        threshold_fold_sources='oldC3 thresholds_by_fold for C3/C2_control;C2historical own fold anchors',search_reproduction='pending T0S0 refits below'))
    return ap_values

def goal_test(candidate,baseline,cap,bap,c38,b38):
    a,b=candidate,baseline;conditions={}
    def ge(name,x,y):conditions[name]=False if x is None or y is None else bool(x>=y-EPS)
    ge('recall_gain_0.01',a['recall']-b['recall'],.01);ge('tiny_gain_0.02',a['small_recall']-b['small_recall'],.02)
    ge('precision_no_drop',a['precision'],b['precision']);ge('FP_per_image_no_increase',b['FP_per_image'],a['FP_per_image']);ge('AP50_95_no_drop',cap['AP50_95'],bap['AP50_95'])
    for k in [4,7]:
        ge('TP_'+LABELS[k],a['per_class'][k]['TP'],b['per_class'][k]['TP'])
        ge('precision_'+LABELS[k]+'_drop_le0.02',a['per_class'][k]['precision'],b['per_class'][k]['precision']-.02)
    for k in [0,1,2,3,5,6]:ge('recall_'+LABELS[k]+'_drop_le0.02',a['per_class'][k]['recall'],b['per_class'][k]['recall']-.02)
    conditions['VAL38_recall_positive']=bool(c38['recall']>b38['recall']+EPS)
    conditions['VAL38_tiny_positive']=bool(c38['small_recall']>b38['small_recall']+EPS)
    return dict(all_pass=all(conditions.values()),conditions=conditions,failed=[k for k,v in conditions.items() if not v],
        deltas={k:a[k]-b[k] for k in ['TP','FP','recall','small_recall','precision','FP_per_image','macro_F1']},AP50_95_delta=cap['AP50_95']-bap['AP50_95'])

def decisions(metrics,aps,historical,fit_results,folds):
    tests={}
    for policy in POLICIES:
        s=policy[:2];c=metrics['C3'][policy]
        tests[policy]={
            'C2_same_policy':goal_test(c['VAL40'],metrics['C2'][policy]['VAL40'],aps[('C3',s,'VAL40')],aps[('C2',s,'VAL40')],c['VAL38'],metrics['C2'][policy]['VAL38']),
            'C2_historical':goal_test(c['VAL40'],historical['C2_historical']['VAL40'],aps[('C3',s,'VAL40')],historical['AP_C2_historical']['VAL40'],c['VAL38'],historical['C2_historical']['VAL38'])}
    main='S1T1';feasible={sys:dict(feasible_folds=[f['name'] for f in folds if fit_results[sys][main][f['name']]['feasibility']['combined_feasible']],
        no_feasible_folds=[f['name'] for f in folds if not fit_results[sys][main][f['name']]['feasibility']['combined_feasible']]) for sys in SYSTEMS}
    allfeasible=all(not f['no_feasible_folds'] for f in feasible.values());goals=all(x['all_pass'] for x in tests[main].values())
    a=metrics['C3'][main]['VAL40'];b=historical['C3_historical']['VAL40']
    targetgain=a['per_class'][4]['TP']>b['per_class'][4]['TP'] or a['per_class'][2]['TP']>b['per_class'][2]['TP']
    balancedgain=(a['recall']>b['recall']+EPS or a['small_recall']>b['small_recall']+EPS) and a['precision']>=b['precision']-EPS and a['FP_per_image']<=b['FP_per_image']+EPS
    promising=goals and allfeasible
    status='PROMISING_FOR_CONFIRMATION' if promising else 'INFERENCE_GAIN_BUT_SYSTEM_TRADEOFF' if targetgain or balancedgain else 'NO_USEFUL_GAIN'
    return dict(at=now(),status=status,primary_policy=main,primary_goals_pass=goals,primary_all_fit_feasible=allfeasible,main_fit_status=feasible,
        partial_gain=dict(target_nodule_or_papule_TP=targetgain,balanced_recall_or_tiny_gain=balancedgain),tests=tests,
        auxiliary_goal_passing_cells=[p for p in POLICIES if p!=main and all(t['all_pass'] for t in tests[p].values())],
        auxiliary_never_promoted=True,criteria_changed=False,protocol_sha256=sha(CF/'protocol.json'),
        feasibility_warning='any least-violation T1 output from a failed fold is descriptive;not a feasible/pass configuration;heuristic failure is not a nonexistence proof')

def main():
    lock=assert_locked()
    if lock['missing_raw']:return
    assert read_json(RF/'selector_tests.json')['status']=='PASS'
    assert not (RF/'metrics.json').exists(),'completed metrics may not be rerun to rescue'
    assert not torch.cuda.is_initialized()
    with session('reference_2x2_search_evaluation_analysis') as check:
        try:
            coco=read_json(DATA/'coco/val.json');ims=sorted(coco['images'],key=lambda im:im['id']);ids=[im['id'] for im in ims]
            scopes=dict(VAL40=ids,VAL38=[i for i in ids if i not in [155,86]])
            folds=read_json(FOLDS)['folds'];anchors=anchored_results(folds);old=read_json(OLD/'metrics.json');old_th=read_json(OLD/'thresholds_by_fold.json')
            old_maps={m:{int(i):v for i,v in t.items()} for m,t in old_th['held_image_thresholds'].items()}
            old_maps['C2_historical']={i:anchors[f['name']]['thresholds'] for f in folds for i in f['held_ids']}
            originals={m:{r['image_id']:core_record(r) for r in read_jsonl(OLD/f'predictions/{m}.jsonl')} for m in ['C3','C2_control']}
            historical_core={r['image_id']:core_record(r) for r in read_jsonl(ROOT/'reports/c2_ft2_b0_routing_v1/predictions/predictions.jsonl')}
            raw={};records={key(sys,'S0'):[] for sys in SYSTEMS};traces={sys:{} for sys in SYSTEMS}
            for im in ims:
                check();iid=im['id'];raw[iid]={s:load_raw(s,iid,im) for s in ['NB2','FT2','B0']}
                for sys in SYSTEMS:
                    source=original_name(sys);selected=select(raw[iid],source);rec,tr=merge(iid,im,selected)
                    assert core_record(rec)==originals[source][iid]
                    if sys=='C2':assert core_record(rec)==historical_core[iid]
                    with np.load(OLD/f'merge_trace/{source}/{iid}.npz',allow_pickle=False) as oldtr:
                        for name in ['NMS','cap2000','top500']:assert tr[name]==oldtr[name].tolist()
                    records[key(sys,'S0')].append(rec);traces[sys][iid]=tr
            caches={k:Cache(coco,v) for k,v in records.items()}
            old_maps['C3_historical']=old_maps['C3']
            aps=get_references(coco,records,caches,old,old_maps,anchors,scopes,check)
            selector_counts=[];box_changes=[];selector_times={sys:[] for sys in SYSTEMS}
            for sys in SYSTEMS:
                records[key(sys,'S1')]=[]
                for im in ims:
                    iid=im['id'];tr=traces[sys][iid];st=time.perf_counter()
                    chosen,metadata=source_budget(tr['selected'],tr['NMS'],1 if sys=='C3' else 2)
                    selector_times[sys].append((time.perf_counter()-st)*1000)
                    tr['S1']=chosen;tr['S1_metadata']=metadata
                    rec=record(iid,im['width'],im['height'],tr['selected'],chosen);records[key(sys,'S1')].append(rec)
                    allowed_B0={4} if sys=='C3' else {4,7}
                    assert all((p['source']=='B0')==(p['class_id'] in allowed_B0) for p in rec['predictions'])
                    capset=set(tr['cap2000'])
                    selector_counts.append(dict(system=sys,image_id=iid,NMS=len(tr['NMS']),S0_cap2000=len(tr['cap2000']),S0_total=len(tr['top500']),S1_total=len(chosen),
                        S0_B0=sum(tr['selected'][i]['source']=='B0' for i in tr['top500']),
                        S1_beyond_historical_cap2000=sum(i not in capset for i in chosen),**metadata))
                    oldset=set(tr['top500']);newset=set(chosen);rank={i:j+1 for j,i in enumerate(tr['NMS'])}
                    for i in sorted(oldset|newset,key=lambda i:rank[i]):
                        p=tr['selected'][i]
                        box_changes.append(dict(system=sys,image_id=iid,source=p['source'],raw_index=p['raw_index'],class_id=p['class_id'],label=p['label'],tile_id=p['tile_id'],score=p['detector_score'],NMS_rank=rank[i],
                            in_historical_cap2000=i in capset,selected_S0=i in oldset,selected_S1=i in newset,
                            transition='gain' if i in newset-oldset else 'loss' if i in oldset-newset else 'common'))
                    folder=RF/'selector_trace'/sys;folder.mkdir(parents=True,exist_ok=True)
                    np.savez_compressed(folder/f'{iid}.npz',source=np.array([['NB2','FT2','B0'].index(p['source']) for p in tr['selected']],np.uint8),
                        raw_index=np.array([p['raw_index'] for p in tr['selected']],np.int32),NMS=np.array(tr['NMS'],np.int32),cap2000=np.array(tr['cap2000'],np.int32),S0=np.array(tr['top500'],np.int32),S1=np.array(chosen,np.int32))
                caches[key(sys,'S1')]=Cache(coco,records[key(sys,'S1')])
                for scope,ss in scopes.items():
                    check();co,rr=subset(coco,records[key(sys,'S1')],ss);aps[(sys,'S1',scope)]=coco_metrics(co,validate_predictions(co,rr,500),500)
            for name,rr in records.items():jsonl(RF/f'predictions/{name}.jsonl',rr)
            write_csv(RF/'selector_counts_by_image.csv',selector_counts,list(selector_counts[0]));write_csv(RF/'selector_box_transitions.csv',box_changes,list(box_changes[0]))
            b0=Cache(coco,read_jsonl(ROOT/'reports/full_train_lr_pilot_v1/validation/B0/predictions.jsonl'))
            results={sys:{p:{} for p in POLICIES} for sys in SYSTEMS};feasibility=[];repro=[]
            fits=[('full',ids,[])]+[(f['name'],f['fit_ids'],f['held_ids']) for f in folds]
            for sys in SYSTEMS:
                for selector in ['S0','S1']:
                    cache=caches[key(sys,selector)]
                    for name,fit,held in fits:
                        check();assert not set(fit)&set(held)
                        reference=caches['C2_S0'].metrics(anchors[name]['thresholds'],fit)
                        assert reference['images']==len(fit)
                        out0=RF/f'threshold_search/{sys}_{selector}T0_{name}'
                        r0=historical_search.search(coco,records[key(sys,selector)],cache,b0,fit,held,out0,{4:anchors[name]['thresholds'][4]})
                        diag=diagnostics(cache,r0['thresholds'],fit,b0,reference);r0['feasibility']=diag
                        write_json(out0/'fit_diagnostics.json',diag)
                        if selector=='S0':
                            prior=read_json(OLD/f'threshold_search/{original_name(sys)}_{name}/result.json')
                            assert r0['thresholds']==prior['thresholds'] and r0['evaluations']==prior['evaluations'] and r0['grid_sha256']==prior['grid_sha256'],(sys,name,'T0 reproduction')
                            repro.append(dict(system=sys,fold=name,thresholds_exact=True,grid_exact=True,evaluations_exact=True))
                        out1=RF/f'threshold_search/{sys}_{selector}T1_{name}'
                        r1=T1(coco,cache,b0,fit,held,out1,out0/'grids.json',reference)
                        assert r0['grid_sha256']==r1['grid_sha256']
                        for mode,r in [('T0',r0),('T1',r1)]:
                            p=selector+mode;results[sys][p][name]=r;d=r['feasibility']
                            assert r['thresholds'][4]==anchors[name]['thresholds'][4]
                            feasibility.append(dict(system=sys,policy=p,fold=name,is_held_fold=name!='full',constraints_prioritized=mode=='T1',
                                status=('FEASIBLE_POINT_FOUND' if d['combined_feasible'] else 'NO_FEASIBLE_POINT_FOUND_WITH_LOCKED_SEARCH') if mode=='T1' else 'HISTORICAL_SEARCH_DIAGNOSTIC',
                                feasible=d['combined_feasible'],base_feasible=d['base_feasible'],added_feasible=d['added_feasible'],normalized_violation=d['normalized_violation'],base_violation=d['base_violation'],added_violation=d['added_violation'],
                                fixed_nodule_below_anchor=d['fixed_nodule_recall_below_anchor'],papule_floor_below_target=d['papule_floor_below_recall_target'],
                                unsupported_classes=json.dumps(d['unsupported_recall_classes']),added_constraint_violations=json.dumps(d['added_constraints']),base_constraint_violations=json.dumps(d['base_constraints']),evaluations=r['evaluations']))
                        print('FIT',sys,selector,name,'T1',r1['status'],round(r1['normalized_violation'],6),flush=True)
            reference_report=read_json(RF/'reference_reproduction.json');reference_report['search_reproduction']=dict(status='PASS',fits=repro);write_json(RF/'reference_reproduction.json',reference_report)
            hm={sys:{p:image_map(results[sys][p],folds) for p in POLICIES} for sys in SYSTEMS}
            write_json(RF/'thresholds_by_fold.json',dict(at=now(),main_policy='S1T1',folds=folds,held_image_thresholds=hm,
                results={sys:{p:{f['name']:results[sys][p][f['name']] for f in folds} for p in POLICIES} for sys in SYSTEMS},
                full40_legacy_only={sys:{p:results[sys][p]['full']['thresholds'] for p in POLICIES} for sys in SYSTEMS}))
            write_csv(RF/'fit_feasibility_by_fold.csv',feasibility,list(feasibility[0]))
            metrics={sys:{} for sys in SYSTEMS};rows=[];per=[]
            for sys in SYSTEMS:
                for p in POLICIES:
                    s=p[:2];metrics[sys][p]={};nfeasible=sum(results[sys][p][f['name']]['feasibility']['combined_feasible'] for f in folds)
                    for scope,ss in scopes.items():
                        mm=caches[key(sys,s)].metrics(hm[sys][p],ss);metrics[sys][p][scope]=mm;ap=aps[(sys,s,scope)]
                        rows.append(dict(system=sys,policy=p,selector=s,threshold_mode=p[2:],scope=scope,primary=p=='S1T1',fit_feasible_folds=nfeasible,fit_total_folds=8,
                            **{k:mm[k] for k in ['TP','FP','FN','GT','recall','small_recall','precision','FP_per_image','macro_F1']},AP50=ap['AP50'],AP50_95=ap['AP50_95']))
                        per.extend(dict(system=sys,policy=p,scope=scope,class_id=k,**v,AP50=ap['per_class'][v['label']]['AP50'],AP50_95=ap['per_class'][v['label']]['AP50_95']) for k,v in enumerate(mm['per_class']))
            historical={name:{sc:old['metrics'][source]['S0' if sc=='VAL40' else 'S3'] for sc in scopes} for name,source in [('C3_historical','C3'),('C2_historical','C2_historical'),('NB2_control_historical','NB2_control')]}
            historical['AP_C2_historical']={sc:old['AP']['C2_historical']['S0' if sc=='VAL40' else 'S3'] for sc in scopes}
            historical['AP_C3_historical']={sc:old['AP']['C3']['S0' if sc=='VAL40' else 'S3'] for sc in scopes}
            historical['AP_NB2_control_historical']={sc:old['AP']['NB2_control']['S0' if sc=='VAL40' else 'S3'] for sc in scopes}
            for sys in SYSTEMS:
                assert metrics[sys]['S0T0']['VAL40']['TP']==old['metrics'][original_name(sys)]['S0']['TP']
                for s in ['S0','S1']:
                    for scope in scopes:
                        t0=next(r for r in rows if r['system']==sys and r['policy']==s+'T0' and r['scope']==scope)
                        t1=next(r for r in rows if r['system']==sys and r['policy']==s+'T1' and r['scope']==scope)
                        assert t0['AP50_95']==t1['AP50_95'] and t0['AP50']==t1['AP50']
            write_csv(RF/'metrics_2x2.csv',rows,list(rows[0]));write_csv(RF/'per_class_metrics.csv',per,list(per[0]))
            legacy={};from scripts.c2_ft2_b0_routing_v1.common import THRESHOLDS
            old_b0=OLD.parent/'post_pilot_inference_audit_v1/threshold_search';bresults={n:read_json(old_b0/f'B0_P0_{n}/result.json') for n,_,_ in fits}
            bhm=image_map(bresults,folds);b_fixed=b0.metrics(THRESHOLDS);b_full=b0.metrics(bresults['full']['thresholds']);b_held=b0.metrics(bhm)
            bap=read_json(NB/'metrics.json')['AP']['B0']['S0']['AP50_95']
            for sys in SYSTEMS:
                legacy[sys]={}
                for p in POLICIES:
                    full=caches[key(sys,p[:2])].metrics(results[sys][p]['full']['thresholds']);held=metrics[sys][p]['VAL40'];ap=aps[(sys,p[:2],'VAL40')]['AP50_95']
                    legacy[sys][p]=dict(full_vs_deployed=gate(full,b_fixed,ap,bap),full_vs_B0_refit=gate(full,b_full,ap,bap,True),held_vs_deployed=gate(held,b_fixed,ap,bap),held_vs_B0_refit=gate(held,b_held,ap,bap,True))
            ap_serial={sys:{s:{scope:aps[(sys,s,scope)] for scope in scopes} for s in ['S0','S1']} for sys in SYSTEMS}
            write_json(RF/'metrics.json',dict(at=now(),status='COMPLETE',metrics=metrics,AP=ap_serial,historical=historical,legacy_gates=legacy,AP_before_threshold=True,main_policy='S1T1'))
            dec=decisions(metrics,aps,historical,results,folds);write_json(RF/'decision.json',dec)
            from .analysis import analyze
            analyze(coco,records,caches,traces,hm,metrics,aps,historical,old_maps,scopes,folds,check)
            write_json(RF/'latency.json',dict(GPU_seconds=0,system_latency='NOT_MEASURED',historical_NB2_system_median_ms=read_json(NB/'latency.json')['NB2_system_ms']['p50'],historical_is_not_new_measurement=True,
                CPU_S1_selector_ms={sys:dict(p50=float(np.median(v)),p95=float(np.percentile(v,95)),n=len(v)) for sys,v in selector_times.items()}))
            assert not torch.cuda.is_initialized();check();protected_check()
            write_json(RF/'execution_summary.json',dict(at=now(),status='COMPLETE',GPU_seconds=0,checkpoints_loaded=False,new_routings=0,train_runs=0,inference_runs=0,CUDA_initialized=False,main_policy='S1T1',decision=dec['status']))
            print('DONE',dec['status'],flush=True)
        except BaseException as ex:
            import traceback
            write_json(RF/'technical_failure.json',dict(status='TECHNICAL_FAILURE',error=repr(ex),traceback=traceback.format_exc()));raise

if __name__=='__main__':main()
