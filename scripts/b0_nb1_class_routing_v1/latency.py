"""R-06: latency/VRAM of B0 alone vs the routed system (decode once + B0 P0 + NB1 P0 + routing/merge/top500), same session/device/images."""
import time
import numpy as np
import torch
from .common import *
from .route import tag, routed
from scripts.post_pilot_inference_audit_v1.engine import PassPredictor, flatten, merge_trace, load_image


def main():
    quiet_ultralytics()
    coco = read_json(DATA/'coco/val.json')
    ims = sorted(coco['images'], key=lambda i: i['id'])
    sysrec = {r['image_id']: r for r in read_jsonl(RR/'predictions/predictions.jsonl')}
    res = {}
    with session('gpu', 'R-06_latency'):
        gpu_apps = command(['nvidia-smi', '--query-compute-apps=pid,process_name', '--format=csv,noheader'])['stdout'].strip()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        pb = PassPredictor(B0)
        torch.cuda.synchronize()
        res['VRAM_after_B0_load_GiB'] = torch.cuda.memory_reserved()/2**30
        pn = PassPredictor(NB1)
        torch.cuda.synchronize()
        res['VRAM_after_both_loaded_GiB'] = torch.cuda.memory_reserved()/2**30

        def b0_only(im):
            img = load_image(im)
            pr = flatten(pb.predict_image(img, im['id'], include_detail=False)[0])
            merge_trace(pr)

        def system(im):
            img = load_image(im)
            a = tag(flatten(pb.predict_image(img, im['id'], include_detail=False)[0]), 'B0')
            b = tag(flatten(pn.predict_image(img, im['id'], include_detail=False)[0]), 'NB1')
            sel, kept, cap, top = routed(a, b)
            return [sel[i] for i in top]

        parity = []
        for im in ims[:5]:
            b0_only(im)
            system(im)
        torch.cuda.reset_peak_memory_stats()
        t = {'B0_alone': [], 'B0+NB1_routed': []}
        cpu = {'B0_alone': [], 'B0+NB1_routed': []}
        for j, im in enumerate(ims):  # interleaved, alternating order per image (pre-declared primary design)
            for name in (['B0_alone', 'B0+NB1_routed'] if j % 2 == 0 else ['B0+NB1_routed', 'B0_alone']):
                torch.cuda.synchronize()
                s, c0 = time.perf_counter(), time.process_time()
                out = b0_only(im) if name == 'B0_alone' else system(im)
                torch.cuda.synchronize()
                t[name].append((time.perf_counter()-s)*1000)
                cpu[name].append(time.process_time()-c0)
                if name != 'B0_alone':
                    parity.append(out == sysrec[im['id']]['predictions'])
        for name in t:
            res[name] = dict(p50_ms=float(np.percentile(t[name], 50)), p95_ms=float(np.percentile(t[name], 95)), mean_ms=float(np.mean(t[name])), cpu_process_s_40=float(np.sum(cpu[name])),
                             passes_per_image=10.375 if name == 'B0_alone' else 20.75, peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30)
        res['per_image_ratio_median'] = float(np.median(np.array(t['B0+NB1_routed'])/np.array(t['B0_alone'])))
        res['ratio_p50'] = res['B0+NB1_routed']['p50_ms']/res['B0_alone']['p50_ms']
        res['ratio_p95'] = res['B0+NB1_routed']['p95_ms']/res['B0_alone']['p95_ms']
        res['system_output_equals_offline_predictions'] = all(parity)
    write_json(RR/'performance.json', dict(at=now(), gpu=torch.cuda.get_device_name(0), coexisting_gpu_apps=gpu_apps,
                                           method='run 3 (pre-declared primary): 40 val, warmup 5 by id, B0 and system interleaved per image with alternating order, CUDA synchronize; end-to-end decode once + preprocess + forward + merge; both models resident; sequential on one GPU',
                                           note='Coexisting GPU apps are listed in coexisting_gpu_apps. No SLO set.', **res))
    assert res['system_output_equals_offline_predictions']
    task('R-06', 'DONE', f"p50 x{res['ratio_p50']:.2f}, p95 x{res['ratio_p95']:.2f}; online routed output equals offline predictions")
    print(res, flush=True)


if __name__ == '__main__':
    main()
