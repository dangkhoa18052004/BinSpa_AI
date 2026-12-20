"""FT-11 (GPU): B0 / C1 / FT1 latency in one session, 40 val, warmup 5 per model, CUDA sync, order rotated by image index;
each call = decode + preprocess + forward (all P0 passes) + merge (C1: decode once, both detectors, routing + merge). Models resident together."""
import time
import numpy as np
import torch
from .common import *
from scripts.post_pilot_inference_audit_v1.engine import PassPredictor, flatten, merge_trace, load_image

ORDER = ['B0', 'C1', 'FT1']


def main():
    quiet_ultralytics()
    protected_check()
    assert (RF/'validation/FT1/predictions.jsonl').exists()
    coco = read_json(DATA/'coco/val.json')
    ims = sorted(coco['images'], key=lambda i: i['id'])
    apps = command(['nvidia-smi', '--query-compute-apps=pid,process_name', '--format=csv,noheader'])['stdout'].strip()
    with session('gpu', 'FT-11_latency'):
        torch.cuda.reset_peak_memory_stats()
        pred = {'B0': PassPredictor(B0), 'NB1': PassPredictor(NB1), 'FT1': PassPredictor(UF/'train/final_EMA.pt')}
        vram_loaded = torch.cuda.memory_allocated()/2**30

        def call(model, im):
            img = load_image(im)
            if model == 'C1':
                b = flatten(pred['B0'].predict_image(img, im['id'], include_detail=False)[0])
                n = flatten(pred['NB1'].predict_image(img, im['id'], include_detail=False)[0])
                sel = [p for p in b if ROUTE[p['class_id']] == 'B0']+[p for p in n if ROUTE[p['class_id']] == 'NB1']
                merge_trace(sel)
                return 2
            ps = pred[model].predict_image(img, im['id'], include_detail=False)[0]
            merge_trace(flatten(ps))
            return len(ps)
        for model in ORDER:
            for im in ims[:5]:
                call(model, im)
        T = {m: [] for m in ORDER}
        P = {m: [] for m in ORDER}
        V = {m: 0. for m in ORDER}
        for i, im in enumerate(ims):
            for model in ORDER[i % 3:]+ORDER[:i % 3]:
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                s = time.perf_counter()
                passes = call(model, im)
                torch.cuda.synchronize()
                T[model].append((time.perf_counter()-s)*1000)
                V[model] = max(V[model], torch.cuda.max_memory_allocated()/2**30)
                P[model].append(passes)
        apps_after = command(['nvidia-smi', '--query-compute-apps=pid,process_name', '--format=csv,noheader'])['stdout'].strip()
    b0 = np.array(T['B0'])
    nb1_passes = read_json(NB1R/'performance.json')['cells']['NB1_EMA']['passes_per_image'] if (NB1R/'performance.json').exists() else 10.375
    cells = {m: dict(p50_ms=float(np.percentile(T[m], 50)), p95_ms=float(np.percentile(T[m], 95)), mean_ms=float(np.mean(T[m])),
                     per_image_ratio_vs_B0_median=float(np.median(np.array(T[m])/b0)), passes_per_image=(10.375*2 if m == 'C1' else float(np.mean(P[m]))),
                     detectors=2 if m == 'C1' else 1, peak_allocated_GiB_in_call=V[m]) for m in ORDER}
    import os
    own = str(os.getpid())
    valid = not [l for l in apps.splitlines()+apps_after.splitlines() if l.strip() and not l.strip().startswith(own+',') and 'python' in l.lower()]
    write_json(RF/'performance.json', dict(at=now(), gpu=torch.cuda.get_device_name(0), method='one session; 40 val sorted by id; warmup 5/model; order rotated by image index (B0,C1,FT1); CUDA sync; decode+preprocess+forward(P0 passes)+merge; all three detectors resident',
                                           coexisting_gpu_apps_before=apps, coexisting_gpu_apps_after=apps_after, timing_valid=valid, VRAM_all_models_loaded_GiB=vram_loaded, cells=cells,
                                           ratios=dict(C1_over_B0_p50=cells['C1']['p50_ms']/cells['B0']['p50_ms'], FT1_over_B0_p50=cells['FT1']['p50_ms']/cells['B0']['p50_ms'], FT1_over_C1_p50=cells['FT1']['p50_ms']/cells['C1']['p50_ms']),
                                           note='load time excluded; no SLO; FT1 and B0 have identical architecture/profile so equal compute is expected'))
    print('LATENCY', cells, valid, flush=True)


if __name__ == '__main__':
    main()
