"""T06/T07: one frozen bounded coordinate-search implementation for all27 problems."""
import argparse
import numpy as np
from .common import *
from .cache import Cache,metric_counts

class Objective:
    def __init__(self,reference,gt,sz,n):
        self.ref=reference;self.gt=np.asarray(gt,float);self.sz=np.asarray(sz,float);self.n=n
    def batch(self,counts):
        tp=counts[:,:,0];fp=counts[:,:,1];valid=self.gt>0
        recall=np.divide(tp,self.gt,out=np.zeros_like(tp,dtype=float),where=self.gt>0)
        prec=np.divide(tp,tp+fp,out=np.zeros_like(tp,dtype=float),where=tp+fp>0)
        f1=np.divide(2*tp,self.gt+tp+fp,out=np.zeros_like(tp,dtype=float),where=self.gt+tp+fp>0)
        R=tp.sum(1)/self.gt.sum();S=counts[:,:,2].sum(1)/self.sz[0] if self.sz[0] else np.full(len(counts),np.nan)
        P=np.divide(tp.sum(1),tp.sum(1)+fp.sum(1),out=np.zeros(len(counts)),where=tp.sum(1)+fp.sum(1)>0)
        F=fp.sum(1)/self.n;macro=recall[:,valid].mean(1);acne=recall[:,:5][:,valid[:5]].mean(1);F1=f1[:,valid].mean(1)
        b=self.ref;violations=[];names=[]
        def low(value,target,name,den=.01):
            if target is not None:names.append(name);violations.append(np.maximum(target-value-1e-12,0)/den)
        def high(value,target,name,den):names.append(name);violations.append(np.maximum(value-target-1e-12,0)/den)
        low(R,b['recall'],'recall');low(P,b['precision'],'precision');high(F,b['FP_per_image'],'FP',max(1,.05*b['FP_per_image']))
        if self.sz[0]:low(S,b['small_recall'],'small')
        for k in range(8):
            if not self.gt[k]:continue
            base=b['per_class'][k]
            loss=0 if k in [4,7] else .01 if k==6 else .02
            low(recall[:,k],base['recall']-loss,f'recall_{LABELS[k]}')
            if k in PROTECTED and base['precision'] is not None:low(prec[:,k],base['precision']-.02,f'precision_{LABELS[k]}')
        low(acne,b['macro_acne_recall'],'macro_acne');low(F1,b['macro_F1'],'macro_F1')
        violation=np.stack(violations,axis=1).sum(1)
        parts=[(R-b['recall'])/.02,(P-b['precision'])/.01]
        if self.sz[0]:parts.append((S-b['small_recall'])/.02)
        if b['FP_per_image']>0:parts.append((b['FP_per_image']-F)/(.05*b['FP_per_image']))
        J=np.stack(parts,axis=1).min(1)
        values=np.stack([R,S,P,F,macro,acne,F1,violation,J],axis=1)
        return values,names,np.stack(violations,axis=1)

def optimize(name,sub,cache,baseline_cache,grids,deadline):
    g=grids[name][sub];ids=g['fit_ids'];reference=baseline_cache.metrics(read_json(REPORT/'input_manifest.json')['models']['B0']['old_thresholds'],ids)
    curve=read_json(REPORT/'class_curves'/f'{name}_{sub}.json');table=[np.asarray(t,dtype=np.int64) for t in curve['counts']]
    gt,sz=cache.denominators(ids);objective=Objective(reference,gt,sz,len(ids));trace_indices=[];trace_values=[];starts=[];calls=0
    path=REPORT/('full_val_search' if sub=='full' else 'group_crossfit')/f'{name}_{sub}';path.mkdir(parents=True,exist_ok=True)
    def score(ix):
        nonlocal calls
        assert time.monotonic()<deadline,'INCOMPLETE_BUDGET: analysis time'
        assert calls+len(ix)<=21000,'INCOMPLETE_BUDGET: vector evaluation cap'
        counts=np.stack([table[k][ix[:,k]] for k in range(8)],axis=1);values,_,_=objective.batch(counts)
        calls+=len(ix);trace_indices.extend(ix.tolist());trace_values.extend(values.tolist())
        ranks=[]
        for row,v in zip(ix,values):
            thresholds=[g['grids'][k][row[k]] for k in range(8)]
            ranks.append((int(v[7]<=0),-v[7],v[8],v[4],v[1] if np.isfinite(v[1]) else -1.,-v[3],*[-t for t in thresholds]))
        return ranks,values
    log=REPORT/'search_log.jsonl'
    best=None;best_rank=None
    for start,initial in enumerate(g['initial_indices']):
        ix=np.array(initial,dtype=np.int64);ranks,vals=score(ix[None]);rank=ranks[0];value=vals[0];rounds=0
        for rnd in range(6):
            before=ix.copy()
            for k in range(8):
                trial=np.tile(ix,(len(g['grids'][k]),1));trial[:,k]=np.arange(len(trial));rr,vv=score(trial)
                win=max(range(len(trial)),key=lambda j:rr[j]);ix=trial[win];rank=rr[win];value=vv[win]
                with log.open('a',encoding='utf8') as f:f.write(json.dumps(dict(model=name,subset=sub,start=start,round=rnd,coordinate=k,tried=len(trial),evaluations=calls,chosen_indices=ix.tolist(),violation=float(value[7]),J=float(value[8])))+'\n')
            rounds=rnd+1
            if np.array_equal(before,ix):break
        starts.append(dict(start=start,initial_indices=initial,final_indices=ix.tolist(),rounds=rounds,evaluations_cumulative=calls,violation=float(value[7]),J=float(value[8])))
        if best_rank is None or rank>best_rank:best=ix.copy();best_rank=rank
    thresholds=[g['grids'][k][best[k]] for k in range(8)];counts=np.stack([table[k][best[k]] for k in range(8)]);m=metric_counts(counts,gt,sz,len(ids));values,names,violation=objective.batch(counts[None]);v=values[0]
    held=cache.metrics(thresholds,g['held_ids']) if g['held_ids'] else None
    result=dict(at=now(),model=name,subset=sub,status='FEASIBLE_POINT_FOUND' if v[7]<=0 else 'NO_FEASIBLE_POINT_IN_SEARCH',thresholds=thresholds,thresholds_sha256=digest(thresholds),indices=best.tolist(),fit_ids=ids,held_ids=g['held_ids'],unsupported_calibration_classes=g['unsupported_classes'],fit_metrics=m,held_metrics=held,reference_metrics=reference,J=float(v[8]),normalized_violation=float(v[7]),violations={n:float(x) for n,x in zip(names,violation[0])},evaluations=calls,starts=starts,global_optimum_claimed=False,protocol_sha256=sha(CONFIG/'protocol.json'),grid_sha256=sha(CONFIG/'threshold_grids.json'))
    np.savez_compressed(path/'evaluated_vectors.npz',indices=np.asarray(trace_indices,dtype=np.int16),values=np.asarray(trace_values,dtype=float),columns=np.array(['recall','small_recall','precision','FP_per_image','macro_recall','macro_acne_recall','macro_F1','normalized_violation','J']))
    write_json(path/'result.json',result)
    print(now(),name,sub,'evals',calls,result['status'],'J',round(result['J'],4),flush=True)
    return result

def pareto():
    rows=[]
    for name in ['B0','C0','A1']:
        p=REPORT/'full_val_search'/f'{name}_full';trace=np.load(p/'evaluated_vectors.npz');vals=trace['values'];ix=trace['indices'];grid=read_json(CONFIG/'threshold_grids.json')[name]['full']['grids']
        # Observed nondominated feasible vectors only; not a global Pareto frontier.
        valid=np.where(vals[:,7]<=0)[0];unique={}
        for j in valid:unique.setdefault(tuple(vals[j,:4]),j)
        js=list(unique.values());a=vals[js,:4].copy()
        if len(a):a[:,3]*=-1
        for j,row in enumerate(a):
            dominates=(a>=row-1e-12).all(1)&(a>row+1e-12).any(1)
            if dominates.any():continue
            index=js[j];v=vals[index];t=[grid[k][ix[index,k]] for k in range(8)]
            rows.append(dict(model=name,recall=v[0],small_recall=v[1],precision=v[2],FP_per_image=v[3],J=v[8],thresholds=json.dumps(t),scope='observed feasible vectors only; not globally optimal frontier'))
    write_csv(REPORT/'pareto.csv',rows,['model','recall','small_recall','precision','FP_per_image','J','thresholds','scope'])

def main(deadline):
    assert read_json(REPORT/'cache_equivalence.json')['status']=='PASS'
    protocol=read_json(CONFIG/'protocol.json');lock=read_json(REPORT/'protocol_lock.json')
    assert sha(CONFIG/'protocol.json')==lock['protocol_sha256'] and sha(CONFIG/'threshold_grids.json')==lock['grid_sha256']
    coco,recs,_=load_inputs();caches={n:Cache(coco,r) for n,r in recs.items()};grids=read_json(CONFIG/'threshold_grids.json');results=[]
    write_json(REPORT/'search_implementation_lock.json',dict(at=now(),before_search=True,hashes={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),Path(__file__).with_name('cache.py')]})) if not (REPORT/'search_implementation_lock.json').exists() else None
    for p,h in read_json(REPORT/'search_implementation_lock.json')['hashes'].items():assert sha(ROOT/p)==h,'Search implementation changed after start; do not silently retry'
    task(6,'IN_PROGRESS','Bounded full-val search; same grids algorithm and budgets for3 models');task(7,'IN_PROGRESS','Eight fixed leave-one-group-out calibration fits/model; held labels excluded from search')
    for sub in protocol['subsets']:
        for name in protocol['models']:
            out=REPORT/('full_val_search' if sub=='full' else 'group_crossfit')/f'{name}_{sub}'/'result.json'
            if out.exists():
                r=read_json(out);assert r['protocol_sha256']==lock['protocol_sha256'] and r['grid_sha256']==lock['grid_sha256']
            else:r=optimize(name,sub,caches[name],caches['B0'],grids,deadline)
            results.append(dict(model=name,subset=sub,status=r['status'],evaluations=r['evaluations'],J=r['J'],normalized_violation=r['normalized_violation']))
        write_json(REPORT/'search_progress.json',dict(at=now(),completed=len(results),total=27,results=results))
        if sub=='full':pareto();task(6,'DONE','full_val_search/; search_log.jsonl; pareto.csv; evaluated_vectors.npz; no global optimum claim')
    assert len(results)==27 and all(r['evaluations']<=21000 for r in results)
    task(7,'DONE','group_crossfit/:24 held-group problems; fixed fold_manifest.json; no held labels used for threshold fitting')
    write_json(REPORT/'search_summary.json',dict(at=now(),status='COMPLETE',problems=len(results),evaluations=sum(r['evaluations'] for r in results),results=results,storage=storage()))

if __name__=='__main__':
    with session('search') as deadline:main(deadline)
