"""PIA-04: grid manifest from image size only, geometry checks, train-only dry-run, resource estimate."""
import gc
import io
import subprocess
import sys
import time
import numpy as np
import torch
from .common import *
from .grid import p1_windows, coverage_ok, detail_windows
from .engine import PassPredictor, flatten, merge_trace, record, merged_record, pack, load_image


def letterbox_pixels(w, h):
    s = 1280/max(w, h)
    return int(round(w*s))*int(round(h*s))  # letterboxed long side 1280 before stride padding


def grid_manifest():
    coco = read_json(DATA/'coco/val.json')
    rows = []
    for im in coco['images']:
        w, h = im['width'], im['height']
        base, extra, dropped = p1_windows(w, h)
        rows.append(dict(image_id=im['id'], width=w, height=h, P0_windows=[list(x) for x in base], detail_windows=[list(x) for x in extra],
                         dropped_duplicates=[list(x) for x in dropped], passes_P0=len(base), passes_P1=len(base)+len(extra),
                         source_pixels_P0=sum((x1-x0)*(y1-y0) for x0, y0, x1, y1 in base), source_pixels_P1=sum((x1-x0)*(y1-y0) for x0, y0, x1, y1 in base+extra),
                         input_pixels_P0=sum(letterbox_pixels(x1-x0, y1-y0) for x0, y0, x1, y1 in base),
                         input_pixels_P1=sum(letterbox_pixels(x1-x0, y1-y0) for x0, y0, x1, y1 in base+extra),
                         detail_full_coverage=coverage_ok(extra, w, h) if extra else None))
    return rows


def main():
    from .common import quiet_ultralytics
    quiet_ultralytics()
    task('PIA-04', 'IN_PROGRESS', 'grid manifest, tests, train dry-run')
    protected_check()
    with session('cpu', 'PIA-04_grid_and_tests'):
        rows = grid_manifest()
        assert all(r['detail_full_coverage'] for r in rows)
        write_json(RP/'grid_manifest.json', dict(at=now(), protocol_sha256=sha(CP/'protocol.json'), source='COCO width/height (decoded size asserted equal at inference); annotations never read',
                                                  images=rows, total_passes_P0=sum(r['passes_P0'] for r in rows), total_passes_P1=sum(r['passes_P1'] for r in rows),
                                                  mean_passes_P0=float(np.mean([r['passes_P0'] for r in rows])), mean_passes_P1=float(np.mean([r['passes_P1'] for r in rows])),
                                                  mean_input_pixels_P0=float(np.mean([r['input_pixels_P0'] for r in rows])), mean_input_pixels_P1=float(np.mean([r['input_pixels_P1'] for r in rows]))))
        t = subprocess.run([sys.executable, '-m', 'unittest', 'tests.post_pilot_inference_audit_v1.test_geometry', '-v'], cwd=ROOT, capture_output=True, text=True)
        p0_cached = read_jsonl(PILOT_R/'validation/B0/passes.jsonl')
        p0_match = all([ps['window'] for ps in tr['passes']] == r['P0_windows'] for tr, r in zip(p0_cached, rows))
        geo = dict(at=now(), unittest_exit=t.returncode, unittest_output=t.stderr[-3000:], P0_windows_equal_pilot_passes=p0_match,
                   all_detail_cover_image=True, sizes={f"{r['width']}x{r['height']}": r['passes_P1']-r['passes_P0'] for r in rows},
                   GT_dependent_windows=False, padding=False, tile_cap=False)
        write_json(RP/'geometry_checks.json', geo)
        assert t.returncode == 0 and p0_match
    # Dry-run: 3 train images (largest/median/smallest size class, lowest id each). Technical/resource only.
    train = read_json(DATA/'coco/train.json')
    sizes = sorted({(im['width'], im['height']) for im in train['images']}, key=lambda s: s[0]*s[1])
    picks = [min((im for im in train['images'] if (im['width'], im['height']) == s), key=lambda im: im['id']) for s in [sizes[-1], sizes[len(sizes)//2], sizes[0]]]
    dry = []
    with session('gpu', 'PIA-04_dryrun_train') as deadline:
        for w in WEIGHTS:
            torch.cuda.reset_peak_memory_stats()
            pred = PassPredictor(WEIGHTS[w])
            for im in picks:
                img = load_image(im)
                h, wd = img.shape[:2]
                assert [wd, h] == [im['width'], im['height']]
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                passes, events, meta = pred.predict_image(img, im['id'])
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                preds = flatten(passes)
                n0 = sum(len(ps['predictions']) for ps in passes[:meta['P0_windows']])
                kept, cap, top = merge_trace(preds)
                t2 = time.perf_counter()
                assert record(im['id'], wd, h, preds, top) == merged_record(im['id'], wd, h, preds)
                buf = io.BytesIO()
                np.savez_compressed(buf, **pack(passes))
                shapes = sorted({tuple(tuple(k[0]) for k in e['feature_key']) for e in events})
                dry.append(dict(weights=w, image_id=im['id'], size=[wd, h], passes=len(passes), P0_passes=meta['P0_windows'], detail_passes=meta['detail_windows'],
                                raw_P0=n0, raw_total=len(preds), after_nms=len(kept), cap2000=len(cap), output=len(top), cap2000_hit=len(kept) > 2000,
                                infer_s=t1-t0, merge_s=t2-t1, trace_npz_MiB=buf.tell()/2**20, decode_events=len(events), invalidations=sum(e['invalidated'] for e in events),
                                distinct_feature_shapes=len(shapes), cache_dtypes=sorted({e['cache_dtype'] for e in events})))
                print('DRY', dry[-1], flush=True)
            dry_peak = torch.cuda.max_memory_reserved()/2**30
            for d in dry:
                if d['weights'] == w:
                    d['peak_reserved_GiB'] = dry_peak
            del pred
            gc.collect()
            torch.cuda.empty_cache()
    write_json(RP/'dryrun.json', dict(at=now(), split='train only', images=[im['id'] for im in picks], rule='largest/median/smallest size class, lowest id each',
                                      rows=dry, note='Technical/resource measurement only; grid size/overlap were locked in PIA-01 and not chosen from these numbers'))
    gm = read_json(RP/'grid_manifest.json')
    sec_per_pass = max(d['infer_s']/d['passes'] for d in dry)
    merge_s = max(d['merge_s'] for d in dry)
    npz = max(d['trace_npz_MiB'] for d in dry)
    est = dict(at=now(), val_images=40, total_passes_P1_per_model=gm['total_passes_P1'], sec_per_pass_worst=sec_per_pass, merge_s_worst=merge_s,
               P1_inference_GPU_s_two_models=2*(gm['total_passes_P1']*sec_per_pass+40*merge_s),
               latency_run_GPU_s_four_cells=2*(45*(gm['mean_passes_P0']+gm['mean_passes_P1'])*sec_per_pass)+4*45*merge_s,
               trace_storage_GiB=2*40*npz*1.1/1024, budget=LIMITS, used_GPU_s=used('gpu'), used_CPU_s=used('cpu'), storage=storage())
    est['fits_budget'] = used('gpu')+est['P1_inference_GPU_s_two_models']+est['latency_run_GPU_s_four_cells'] < LIMITS['GPU_seconds']*.5 and est['trace_storage_GiB'] < LIMITS['artifact_GiB']*.5
    write_json(RP/'resource_estimate.json', est)
    assert est['fits_budget'], 'INCOMPLETE_RESOURCE'
    task('PIA-04', 'DONE', f"grid manifest {gm['total_passes_P1']} P1 passes/model; unittest OK; dry-run 3 train imgs x2 weights; est GPU {est['P1_inference_GPU_s_two_models']:.0f}s, trace {est['trace_storage_GiB']:.2f}GiB")
    print('PIA-04 DONE', est, flush=True)


if __name__ == '__main__':
    main()
