"""Diagnose resume floating-point drift without validation or recipe changes."""
import numpy as np
import torch
from .common import *
from .engine import Engine
from .qa import same

def tensor_diffs(a,b):
    rows=[]
    def walk(x,y,path=''):
        if torch.is_tensor(x):
            x=x.cpu();y=y.cpu()
            if not torch.equal(x,y):
                d=(x.double()-y.double()).abs()
                rows.append(dict(path=path,shape=list(x.shape),max_abs=float(d.max()),mean_abs=float(d.mean()),allclose_1e6_1e5=bool(torch.allclose(x,y,atol=1e-6,rtol=1e-5)),nonfinite=not bool(torch.isfinite(x).all() and torch.isfinite(y).all())))
        elif isinstance(x,np.ndarray):assert np.array_equal(x,y),path
        elif isinstance(x,dict):
            assert x.keys()==y.keys(),path
            for k in x:walk(x[k],y[k],path+'/'+str(k))
        elif isinstance(x,(list,tuple)):
            assert len(x)==len(y),path
            for i,(v,w) in enumerate(zip(x,y)):walk(v,w,path+'/'+str(i))
        else:assert x==y,(path,x,y)
    walk(a,b)
    return rows

def main():
    out=RF/'continuation_01/resume_diagnostic.json';assert not out.exists()
    t=time.perf_counter();ct=time.process_time();e=Engine(False)
    e.restore(UF/'continuation_01/qa_boundary.pt');a=e.window();expected=e.state()
    e.restore(UF/'continuation_01/qa_boundary.pt');b=e.window();actual=e.state()
    rows=tensor_diffs(expected,actual)
    write_json(out,dict(at=now(),status='DIAGNOSTIC_ONLY',different_tensors=rows,
        loss1=a['loss'],loss2=b['loss'],loss_abs_diff=abs(a['loss']-b['loss']),gradient_norm1=a['grad_norm'],gradient_norm2=b['grad_norm'],
        exact_discrete_state=True,all_floating_state_within_1e6_1e5=all(x['allclose_1e6_1e5'] for x in rows),
        seconds=time.perf_counter()-t,CPU_process_seconds=time.process_time()-ct,quality_metrics_used=False))
    print('DIAGNOSTIC',len(rows),max([r['max_abs'] for r in rows],default=0),'lossdiff',abs(a['loss']-b['loss']),flush=True)

if __name__=='__main__':main()
