"""T1 adds fit-only constraints to the historical feasibility rank, preserving J/ties.

T0 is called unchanged in backend. T1 reads that T0 fit's grids/initial indices;
it does not use the T0 optimum as an extra start or use held outcomes.
"""
from .common import *
from .backend import np,Objective,THRESHOLDS

def additional(counts,gt,nimages,reference):
    tp=counts[:,:,0];fp=counts[:,:,1];names=[];viol=[];targets={};unsupported=[]
    R=np.divide(tp,gt,out=np.zeros_like(tp,dtype=float),where=gt>0)
    P=np.divide(tp.sum(1),tp.sum(1)+fp.sum(1),out=np.zeros(len(counts)),where=tp.sum(1)+fp.sum(1)>0)
    F=fp.sum(1)/nimages
    for k in range(8):
        if gt[k]==0:unsupported.append(k);continue
        target=reference['per_class'][k]['recall']-(0 if k in [4,7] else .02)
        name='added_recall_'+LABELS[k];names.append(name);targets[name]=target
        viol.append(np.maximum(target-R[:,k]-EPS,0)/.01)
    name='added_precision';names.append(name);targets[name]=reference['precision']
    viol.append(np.maximum(reference['precision']-P-EPS,0)/.01)
    name='added_FP_per_image';names.append(name);targets[name]=reference['FP_per_image']
    viol.append(np.maximum(F-reference['FP_per_image']-EPS,0)/max(1.,.05*reference['FP_per_image']))
    matrix=np.stack(viol,axis=1)
    return matrix.sum(1),matrix,names,targets,unsupported

def diagnostics(cache,thresholds,fit_ids,b0,reference):
    gt,sz=cache.denominators(fit_ids);assert gt.sum()>0,'no fit GT'
    base=Objective(b0.metrics(THRESHOLDS,fit_ids),gt,sz,len(fit_ids))
    counts=cache.counts(thresholds,fit_ids);v,names,vio=base.batch(counts[None])
    extra,ev,en,targets,unsupported=additional(counts[None],gt,len(fit_ids),reference)
    total=float(v[0,7]+extra[0]);m=cache.metrics(thresholds,fit_ids)
    floor=cache.metrics([.001]*8,fit_ids)
    return dict(combined_feasible=bool(total<=0),base_feasible=bool(v[0,7]<=0),added_feasible=bool(extra[0]<=0),
        normalized_violation=total,base_violation=float(v[0,7]),added_violation=float(extra[0]),
        base_constraints=dict(zip(names,vio[0].tolist())),added_constraints=dict(zip(en,ev[0].tolist())),added_targets=targets,
        unsupported_recall_classes=unsupported,fit_metrics=m,reference_fit_metrics=reference,
        fixed_nodule_recall_below_anchor=bool(gt[4]>0 and m['per_class'][4]['recall']<reference['per_class'][4]['recall']-EPS),
        papule_floor_TP=floor['per_class'][2]['TP'],papule_GT=int(gt[2]),
        papule_floor_below_recall_target=bool(gt[2]>0 and floor['per_class'][2]['recall']<reference['per_class'][2]['recall']-.02-EPS),
        note='floor is a threshold-prefix upper bound under this fixed selector/greedy matcher,not a new operating candidate; unsupported recall constraints omitted')

def T1(coco,cache,b0,fit,held,out,grid_path,reference):
    specification=read_json(grid_path);assert specification['fit_ids']==fit and specification['held_ids']==held
    grids=specification['grids'];initials=specification['initial_indices'];assert len(initials)==6 and all(len(x)<=70 for x in grids)
    assert len(grids[4])==1
    table=cache.table(grids,fit);gt,sz=cache.denominators(fit);assert gt.sum()>0
    objective=Objective(b0.metrics(THRESHOLDS,fit),gt,sz,len(fit))
    trace=[];values=[];totals=[];starts=[];calls=0
    def score(ix):
        nonlocal calls
        assert calls+len(ix)<=21000
        counts=np.stack([table[k][ix[:,k]] for k in range(8)],axis=1);vv,_,_=objective.batch(counts)
        extra,_,_,_,_=additional(counts,gt,len(fit),reference);total=vv[:,7]+extra
        ranks=[(int(total[j]<=0),-total[j],v[8],v[4],v[1] if np.isfinite(v[1]) else -1.,-v[3],*[-grids[k][row[k]] for k in range(8)]) for j,(row,v) in enumerate(zip(ix,vv))]
        calls+=len(ix);trace.extend(ix.tolist());values.extend(vv.tolist());totals.extend(total.tolist())
        return ranks
    best=None;best_rank=None
    for initial in initials:
        ix=np.array(initial,np.int64);rank=score(ix[None])[0];rounds=0
        for rnd in range(6):
            before=ix.copy()
            for k in range(8):
                trial=np.tile(ix,(len(grids[k]),1));trial[:,k]=np.arange(len(trial));ranks=score(trial)
                winner=max(range(len(trial)),key=lambda j:ranks[j]);ix=trial[winner];rank=ranks[winner]
            rounds=rnd+1
            if np.array_equal(before,ix):break
        starts.append(dict(initial=initial,final=ix.tolist(),rounds=rounds,evaluations=calls))
        if best_rank is None or rank>best_rank:best=ix.copy();best_rank=rank
    th=[grids[k][best[k]] for k in range(8)];diag=diagnostics(cache,th,fit,b0,reference)
    result=dict(at=now(),thresholds=th,fit_ids=fit,held_ids=held,fit_metrics=diag['fit_metrics'],held_metrics=cache.metrics(th,held) if held else None,
        evaluations=calls,starts=starts,grid_sha256=digest(grids),T0_grid_file_sha256=sha(grid_path),protocol_sha256=sha(RF/'protocol_lock.json'),
        feasibility=diag,status='FEASIBLE_POINT_FOUND' if diag['combined_feasible'] else 'NO_FEASIBLE_POINT_FOUND_WITH_LOCKED_SEARCH',
        no_existence_claim=True,J=float(best_rank[2]),normalized_violation=diag['normalized_violation'])
    out.mkdir(parents=True,exist_ok=True);write_json(out/'result.json',result)
    write_json(out/'grids.json',dict(specification,T0_grid_file_sha256=sha(grid_path)))
    np.savez_compressed(out/'evaluated_vectors.npz',indices=np.asarray(trace,np.int16),values=np.asarray(values,np.float64),combined_violation=np.asarray(totals,np.float64))
    return result
