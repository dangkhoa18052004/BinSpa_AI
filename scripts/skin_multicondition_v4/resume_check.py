"""Real pilot-trained R1 resume check with nonzero KD ramp and decayed native branch weights."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import gc
import torch
from .common import *
from .data import dataset,batch_for
from .engine import Engine

def main():
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False;torch.use_deterministic_algorithms(True,warn_only=True)
    source=RUNS/'R1_s42_pilot/weights/last.pt';assert read_json(source.parent.parent/'run_manifest.json')['status']=='COMPLETE'
    ds=dataset(True);rows=[r for r in read_jsonl(REPORT/'sample_manifest.jsonl') if r['seed']==42 and r['epoch']==3][:8];temp=REPORT/'resume_after_pilot.pt'
    with gpu_session('resume_after_pilot'):
        e=Engine('R1',42);e.restore(source)
        assert e.steps==95 and e.epoch==2 and e.criterion.updates==2 and e.criterion.o2m<.8
        micro=read_json(source.parent.parent/'run_manifest.json')['microbatch'];batches=[batch_for(ds,rows[i:i+micro],'cuda') for i in range(0,8,micro)]
        for batch in batches[:-1]:e.step_batch(batch)
        e.save(temp);row=e.step_batch(batches[-1],measure=True);e.teacher.verify()
        assert row['lambda_value']>0 and row['KD_gradient_norm']>0 and e.steps==96
        expected={k:v.detach().cpu().clone() for k,v in e.model.state_dict().items()};ema={k:v.detach().cpu().clone() for k,v in e.ema.ema.state_dict().items()};native=(e.criterion.updates,e.criterion.o2m,e.criterion.o2o);scheduler=e.scheduler.state_dict();scaler=e.scaler.state_dict()
        del e;gc.collect();torch.cuda.empty_cache()
        e=Engine('R1',42);e.restore(temp);actual=e.step_batch(batches[-1],measure=True);e.teacher.verify()
        diff=max(float((v.float()-e.model.state_dict()[k].detach().cpu().float()).abs().max()) for k,v in expected.items());ediff=max(float((v.float()-e.ema.ema.state_dict()[k].detach().cpu().float()).abs().max()) for k,v in ema.items())
        assert diff<=1e-6 and ediff<=1e-6 and native==(e.criterion.updates,e.criterion.o2m,e.criterion.o2o) and scheduler==e.scheduler.state_dict() and scaler==e.scaler.state_dict() and e.steps==96
        result=dict(at=now(),status='PASS',source_sha256=sha(source),checkpoint_sha256=sha(temp),model_max_abs=diff,EMA_max_abs=ediff,native_updates=e.criterion.updates,native_o2m=e.criterion.o2m,optimizer_steps=e.steps,pending_images_saved=8-micro,lambda_value=actual['lambda_value'],KD_gradient_norm=actual['KD_gradient_norm'],scheduler_restored=True,scaler_restored=True)
        temp.unlink()
    report=read_json(REPORT/'integration_checks.json');report['resume_after_pilot']=result;write_json(REPORT/'integration_checks.json',report)
    print('NONZERO KD RESUME PASS',result,flush=True)

if __name__=='__main__':main()
