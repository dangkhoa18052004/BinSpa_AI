import gc
import numpy as np
import torch
from ultralytics import YOLO
from .common import *
def main():
 torch.set_num_threads(4);cfg=read_json(CD/'protocol.json');cache=torch.load(D2U/'paired_tensors_uint8.pt',weights_only=False);names=['B0','A1000','B1000']+(['M1000'] if (UD/'M/run_manifest.json').exists() else []);results={}
 with session('gpu','performance_forward_only') as deadline:
  for name in names:
   if name=='B0':model=YOLO(str(WEIGHTS)).model.float().cuda()
   else:
    path=UD/'M/checkpoint_1000.pt' if name=='M1000' else Path(cfg['weights'][name]['path']);model=torch.load(path,map_location='cpu',weights_only=False)['model'].float().cuda()
   model.eval();model.model[-1].end2end=True;model.set_head_attr(max_det=2000);times=[];torch.cuda.reset_peak_memory_stats()
   with torch.no_grad():
    for i in range(10):
     with torch.autocast('cuda',dtype=torch.float16):model(cache[i]['img'][None].cuda().float()/255)
    for pair in range(49):
     row=[]
     for v in [0,1]:
      assert time.monotonic()<deadline-15
      x=cache[2*pair+v]['img'][None].cuda().float()/255;torch.cuda.synchronize();start=time.perf_counter()
      with torch.autocast('cuda',dtype=torch.float16):model(x)
      torch.cuda.synchronize();row.append((time.perf_counter()-start)*1000)
     times.append(row)
   arr=np.array(times);results[name]=dict(A_only_forward_ms=dict(p50=float(np.median(arr[:,0])),p95=float(np.quantile(arr[:,0],.95))),AplusB_forward_ms=dict(p50=float(np.median(arr.sum(1))),p95=float(np.quantile(arr.sum(1),.95))),peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,measured_pairs=49,warmup_inputs=10,precision='AMP FP16 native model live',excludes=['decode','H2D','CPU NMS/remap','disk writes'],not_deployment_latency=True)
   del model;gc.collect();torch.cuda.empty_cache()
 write_json(RD/'performance.json',dict(at=now(),results=results,cache_reinference_purpose='Performance benchmark only; original cached quality predictions retained',one_detector=True))
 print('PERFORMANCE DONE',flush=True)
if __name__=='__main__':main()
