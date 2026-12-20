"""C2-08 (GPU): B0 / C1 / FT2 / C2 latency in one session (locked in protocol): 40 val sorted by id, warmup 5 per system, CUDA sync,
decode + preprocess + forward (all P0 passes) + routing/merge; order rotated by image index (B0, C1, FT2, C2); detectors resident (B0, NB1, FT2).
C2 online output is compared with the offline predictions on all 40 images."""
import os
import time
import numpy as np
import torch
from .common import *
from .route import routed, tag
from scripts.post_pilot_inference_audit_v1.engine import PassPredictor, flatten, merge_trace, load_image

ORDER = ['B0', 'C1', 'FT2', 'C2']


def main():
    quiet_ultralytics()
    protected_check()
    coco = read_json(DATA/'coco/val.json')
    ims = sorted(coco['images'], key=lambda i: i['id'])
    off = {r['image_id']: r['predictions'] for r in read_jsonl(C2_REC)}
    apps = command(['nvidia-smi', '--query-compute-apps=pid,process_name', '--format=csv,noheader'])['stdout'].strip()
    task('C2-08', 'IN_PROGRESS', 'latency')
    with session('gpu', 'C2-08_latency'):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        pred = {}
        vram = {}
        for k, path in [('B0', B0), ('NB1', NB1), ('FT2', FT2)]:
            pred[k] = PassPredictor(path)
            torch.cuda.synchronize()
            vram[f'after_{k}_load_GiB'] = torch.cuda.memory_allocated()/2**30
        parity = []

        def call(system, im):
            img = load_image(im)
            if system == 'C1':
                b = flatten(pred['B0'].predict_image(img, im['id'], include_detail=False)[0])
                n = flatten(pred['NB1'].predict_image(img, im['id'], include_detail=False)[0])
                merge_trace([p for p in b if ROUTE[p['class_id']] == 'B0']+[p for p in n if ROUTE[p['class_id']] == 'NB1'])
                return 2, None
            if system == 'C2':
                f = tag(flatten(pred['FT2'].predict_image(img, im['id'], include_detail=False)[0]), 'FT2')
                b = tag(flatten(pred['B0'].predict_image(img, im['id'], include_detail=False)[0]), 'B0')
                sel, kept, cap, top = routed(f, b)
                return 2, [sel[i] for i in top]
            ps = pred[system].predict_image(img, im['id'], include_detail=False)[0]
            merge_trace(flatten(ps))
            return 1, None
        for s in ORDER:
            for im in ims[:5]:
                call(s, im)
        T = {s: [] for s in ORDER}
        V = {s: 0. for s in ORDER}
        for i, im in enumerate(ims):
            for s in ORDER[i % 4:]+ORDER[:i % 4]:
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                _, out = call(s, im)
                torch.cuda.synchronize()
                T[s].append((time.perf_counter()-t0)*1000)
                V[s] = max(V[s], torch.cuda.max_memory_allocated()/2**30)
                if s == 'C2':
                    parity.append(out == off[im['id']])
        apps_after = command(['nvidia-smi', '--query-compute-apps=pid,process_name', '--format=csv,noheader'])['stdout'].strip()
    b0 = np.array(T['B0'])
    ft2 = np.array(T['FT2'])
    cells = {s: dict(p50_ms=float(np.percentile(T[s], 50)), p95_ms=float(np.percentile(T[s], 95)), mean_ms=float(np.mean(T[s])),
                     per_image_ratio_vs_B0_median=float(np.median(np.array(T[s])/b0)), per_image_ratio_vs_FT2_median=float(np.median(np.array(T[s])/ft2)),
                     passes_per_image=20.75 if s in ('C1', 'C2') else 10.375, detectors=2 if s in ('C1', 'C2') else 1, peak_allocated_GiB_in_call=V[s]) for s in ORDER}
    own = str(os.getpid())
    valid = not [l for l in apps.splitlines()+apps_after.splitlines() if l.strip() and not l.strip().startswith(own+',') and 'python' in l.lower()]
    ok = all(parity) and len(parity) == 40
    write_json(RF/'performance.json', dict(at=now(), gpu=torch.cuda.get_device_name(0), method='one session; 40 val sorted by id; warmup 5/system; order rotated by image index (B0,C1,FT2,C2); CUDA sync; decode+preprocess+forward(P0 passes)+routing/merge; B0, NB1, FT2 resident; detectors run sequentially on one GPU',
                                           coexisting_gpu_apps_before=apps, coexisting_gpu_apps_after=apps_after, timing_valid=valid, VRAM_loaded=vram, cells=cells,
                                           ratios=dict(C2_over_FT2_p50=cells['C2']['p50_ms']/cells['FT2']['p50_ms'], C2_over_C1_p50=cells['C2']['p50_ms']/cells['C1']['p50_ms'],
                                                       C2_over_B0_p50=cells['C2']['p50_ms']/cells['B0']['p50_ms'], C2_over_FT2_p95=cells['C2']['p95_ms']/cells['FT2']['p95_ms']),
                                           C2_online_equals_offline=dict(images=len(parity), all_equal=all(parity)), note='load time excluded; no SLO'))
    task('C2-08', 'DONE' if ok else 'BLOCKED', f"performance.json (valid={valid}; p50 B0 {cells['B0']['p50_ms']:.0f} / C1 {cells['C1']['p50_ms']:.0f} / FT2 {cells['FT2']['p50_ms']:.0f} / C2 {cells['C2']['p50_ms']:.0f} ms); C2 online == offline {sum(parity)}/40")
    print('LATENCY', {s: (round(c['p50_ms']), round(c['p95_ms'])) for s, c in cells.items()}, valid, sum(parity), flush=True)
    assert ok


if __name__ == '__main__':
    main()
