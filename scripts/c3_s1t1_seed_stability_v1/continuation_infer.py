"""Use unchanged historical Predictor.passes with explicit seed/model/path initialization."""
import os
import torch
import psutil
from .continuation_common import *
from .adapter import Adapter
from .engine import seed
from .continuation_train import verify_lock
from scripts.nb2_rfdetr_context_v1.infer_01 import Predictor as HistoricalPredictor
from scripts.skin_multicondition_v1.recall_recovery import read_bgr

class Predictor(HistoricalPredictor):
    def __init__(self,s):
        seed(s);self.adapter=Adapter(read_json(CF/f'seed{s}/effective_config.json')['recipe'],s)
        self.model=self.adapter.build(False).cuda().eval();seed(s)
        path=UF/f'seed{s}/train/final_EMA.pt';ck=torch.load(path,map_location='cpu',weights_only=False)
        assert ck['epoch']==60 and ck['weights_kind']=='EMA' and ck['seed']==s
        assert sha(path)==read_json(RF/f'seed{s}/training_summary.json')['candidate_sha256']
        self.model.load_state_dict(ck['model'],strict=True)

def main():
    verify_lock()
    # Both mains must finish before quality-related inference of either new seed.
    assert all(read_json(RF/f'seed{s}/training_summary.json')['status']=='COMPLETE' for s in [43,44])
    assert not (UF/'gpu_owner.json').exists()
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).strip()
    with (UF/'gpu_owner.json').open('x',encoding='utf8') as f:json.dump(dict(pid=os.getpid(),at=now()),f)
    t=time.perf_counter();ct=time.process_time();prior=used_gpu();rows=[];status='RUNNING'
    try:
        coco=read_json(DATA/'coco/val.json')
        for s in [43,44]:
            assert not (RF/f'seed{s}/inference_summary.json').exists()
            p=Predictor(s);images=[];st=time.perf_counter()
            for im in sorted(coco['images'],key=lambda v:v['id']):
                assert prior+time.perf_counter()-t<43200-300,'INCOMPLETE_RESOURCE: inference budget'
                path=UF/f'seed{s}/raw/NB2/{im["id"]}.npz';image=read_bgr(DATA/im['file_name'])
                it=time.perf_counter();passes=p.passes(image,im['id'],path);torch.cuda.synchronize()
                images.append(dict(image_id=im['id'],passes=len(passes),seconds=time.perf_counter()-it,sha256=sha(path)))
                print('INFER',s,im['id'],'passes',len(passes),flush=True);storage()
            row=dict(seed=s,status='PASS',images=images,seconds=time.perf_counter()-st,FP32_no_TF32=True,source='unchanged HistoricalPredictor.passes',
                candidate_sha256=sha(UF/f'seed{s}/train/final_EMA.pt'),system_latency='NOT_MEASURED; B0 cached, no fresh end-to-end timing claim')
            write_json(RF/f'seed{s}/inference_summary.json',row);rows.append(row)
            del p;gc.collect();torch.cuda.empty_cache()
        status='PASS'
    finally:
        sessions=read_json(RF/'gpu_sessions.json');sessions.append(dict(name='inference_both_seeds',seconds=time.perf_counter()-t,CPU_process_seconds=time.process_time()-ct,status=status))
        write_json(RF/'gpu_sessions.json',sessions)
        (UF/'gpu_owner.json').rename(UF/f'gpu_owner_completed_inference_{os.getpid()}.json')

if __name__=='__main__':main()
