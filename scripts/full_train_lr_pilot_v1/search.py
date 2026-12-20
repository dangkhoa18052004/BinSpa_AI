"""V3.1 bounded coordinate search, isolated from all previous report paths."""
from collections import Counter
import numpy as np
from .common import *
CONFIG=CD
from scripts.skin_multicondition_v4.common import digest
from scripts.skin_multicondition_v4.cache import Cache,metric_counts
from scripts.skin_multicondition_v4.objective import Objective
from scripts.skin_multicondition_v4.gates import gate
from scripts.skin_multicondition_v1.evaluation.evaluator import fit_thresholds

def search(coco,records,baseline_cache,out,ids=None,held=None):
    cache=Cache(coco,records);ids=cache.ids if ids is None else ids;held=held or [];iset=set(ids)
    sub=dict(coco,images=[im for im in coco['images'] if im['id'] in iset],annotations=[a for a in coco['annotations'] if a['image_id'] in iset])
    rs=[r for r in records if r['image_id'] in iset];f1=fit_thresholds(sub,rs,'val');support=Counter(a['category_id']-1 for a in sub['annotations']);grids=[];unsupported=[]
    for k in range(8):
        if not support[k]:grids.append([.25]);unsupported.append(k);f1[k]=.25;continue
        scores=[p['detector_score'] for r in rs for p in r['predictions'] if p['class_id']==k]
        vals={.001,1.,float(f1[k])}
        if scores:vals.update(float(x) for x in np.quantile(scores,np.linspace(0,1,65),method='linear'))
        for initial in [.01,.05,.15,.35,.65]:
            if len(vals)<70:vals.add(initial)
        assert len(vals)<=70;grids.append(sorted(vals))
    initial_thresholds=[[v]*8 for v in [.01,.05,.15,.35,.65]]+[f1]
    initials=[[min(range(len(grids[k])),key=lambda j:(abs(grids[k][j]-t[k]),grids[k][j])) for k in range(8)] for t in initial_thresholds]
    table=cache.table(grids,ids);gt,sz=cache.denominators(ids);ref=baseline_cache.metrics(THRESHOLDS,ids);obj=Objective(ref,gt,sz,len(ids))
    trace=[];values=[];calls=0;starts=[]
    def score(ix):
        nonlocal calls
        assert calls+len(ix)<=21000
        counts=np.stack([table[k][ix[:,k]] for k in range(8)],axis=1);vv,_,_=obj.batch(counts)
        calls+=len(ix);trace.extend(ix.tolist());values.extend(vv.tolist())
        ranks=[(int(v[7]<=0),-v[7],v[8],v[4],v[1] if np.isfinite(v[1]) else -1.,-v[3],*[-grids[k][row[k]] for k in range(8)]) for row,v in zip(ix,vv)]
        return ranks,vv
    best=None;best_rank=None
    for initial in initials:
        ix=np.array(initial,dtype=np.int64);ranks,vv=score(ix[None]);rank=ranks[0];rounds=0
        for rnd in range(6):
            before=ix.copy()
            for k in range(8):
                trial=np.tile(ix,(len(grids[k]),1));trial[:,k]=np.arange(len(trial));rr,vv=score(trial)
                win=max(range(len(trial)),key=lambda j:rr[j]);ix=trial[win];rank=rr[win]
            rounds=rnd+1
            if np.array_equal(before,ix):break
        starts.append(dict(initial=initial,final=ix.tolist(),rounds=rounds,evaluations=calls))
        if best_rank is None or rank>best_rank:best=ix.copy();best_rank=rank
    thresholds=[grids[k][best[k]] for k in range(8)];counts=cache.counts(thresholds,ids);v,names,viol=obj.batch(counts[None]);v=v[0]
    result=dict(at=now(),thresholds=thresholds,fit_ids=ids,held_ids=held,fit_metrics=cache.metrics(thresholds,ids),held_metrics=cache.metrics(thresholds,held) if held else None,J=float(v[8]),normalized_violation=float(v[7]),violations=dict(zip(names,viol[0].tolist())),evaluations=calls,starts=starts,unsupported_classes=unsupported,global_optimum_claimed=False,protocol_sha256=sha(CONFIG/'protocol.json'),grid_sha256=digest(grids))
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    write_json(out/'grids.json',dict(grids=grids,initial_indices=initials,max_F1=f1,unsupported_classes=unsupported,fit_ids=ids,held_ids=held))
    np.savez_compressed(out/'evaluated_vectors.npz',indices=np.asarray(trace,dtype=np.int16),values=np.asarray(values,dtype=np.float64))
    write_json(out/'result.json',result);return result
