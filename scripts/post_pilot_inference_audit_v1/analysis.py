"""PIA-07: factor effects (view vs weights), stage-resolved error analysis, cap/FP lineage, paired group bootstrap, latency."""
import gc
import sys
from collections import Counter, defaultdict
import numpy as np
from .common import *
from .engine import unpack, PassPredictor, flatten, merge_trace, record, load_image
from .stages import classify
from .evaluate import records_path
from scripts.skin_multicondition_v4.cache import Cache, metric_counts
from scripts.skin_multicondition_v1.error_analysis import size_bin

COMPS = [('B0_P1', 'B0_P0'), ('C_P1', 'C_P0'), ('C_P0', 'B0_P0'), ('C_P1', 'B0_P1')]
KEYS = ['recall', 'small_recall', 'precision', 'FP_per_image', 'macro_acne_recall', 'macro_F1']


def thresholds():
    s = read_json(RP/'threshold_search/summary.json')
    th = {}
    for c in s['full_thresholds']:
        th[(c, 'full40_fixed')] = THRESHOLDS
        th[(c, 'full40_refit')] = s['full_thresholds'][c]
        th[(c, 'merged_held40')] = {int(k): v for k, v in s['held_thresholds'][c].items()}
    return th, s['AP']


def flat(m, ap):
    d = {k: m[k] for k in KEYS}
    d.update(TP=m['TP'], FP=m['FP'])
    for k in PROTECTED:
        d[f'recall_{LABELS[k]}'] = m['per_class'][k]['recall']
        d[f'TP_{LABELS[k]}'] = m['per_class'][k]['TP']
        d[f'precision_{LABELS[k]}'] = m['per_class'][k]['precision']
    d.update(AP50=ap['AP50'], AP500=ap['AP500'])
    return d


def factor_table(caches, th, ap):
    rows = []
    for scope in ['full40_fixed', 'full40_refit', 'merged_held40']:
        v = {c: flat(caches[c].metrics(th[(c, scope)]), ap[c]) for c in caches}
        for a, b in COMPS:
            rows.append(dict(scope=scope, comparison=f'{a}-{b}', factor={'B0_P1-B0_P0': 'view (B0)', 'C_P1-C_P0': 'view (C)', 'C_P0-B0_P0': 'weights (P0)', 'C_P1-B0_P1': 'weights (P1)'}[f'{a}-{b}'],
                             **{k: v[a][k]-v[b][k] for k in v[a]}))
        rows.append(dict(scope=scope, comparison='(C_P1-C_P0)-(B0_P1-B0_P0)', factor='interaction: P1 gain difference', **{k: (v['C_P1'][k]-v['C_P0'][k])-(v['B0_P1'][k]-v['B0_P0'][k]) for k in v['C_P1']}))
    return rows


def traces(w, profile):
    """Per image: raw pass predictions, post-NMS, cap2000 lists for the profile (P0 from the P0 subset of the same run)."""
    coco = read_json(DATA/'coco/val.json')
    out = {}
    for im in coco['images']:
        z = np.load(UP/'P1'/w/f"{im['id']}.npz")
        preds = unpack(z)
        if profile == 'P0':
            preds = preds[:int(z['n0_pred'])]
            kept = z['kept_P0'].tolist()
        else:
            kept = z['kept_P1'].tolist()
        out[im['id']] = dict(raw=preds, post_nms=[preds[i] for i in kept], cap2000=[preds[i] for i in kept[:2000]])
    return out


def error_analysis(coco, recs, caches, th):
    images = {im['id']: im for im in coco['images']}
    rows = []
    for w in WEIGHTS:
        tr = {p: traces(w, p) for p in PROFILES}
        for scope in ['merged_held40', 'full40_refit']:
            matched = {p: caches[cell(w, p)].matched_ids(th[(cell(w, p), scope)]) for p in PROFILES}
            byimg = {p: {r['image_id']: r for r in recs[cell(w, p)]} for p in PROFILES}
            for a in coco['annotations']:
                k = a['category_id']-1
                x, y, bw, bh = a['bbox']
                g = dict(id=a['id'], cls=k, box=[x, y, x+bw, y+bh])
                sz = size_bin(g['box'], images[a['image_id']])
                if k not in PROTECTED and sz != 'lt8px':
                    continue
                row = dict(weights=w, scope=scope, annotation_id=a['id'], image_id=a['image_id'], label=LABELS[k], size=sz)
                for p in PROFILES:
                    t = th[(cell(w, p), scope)]
                    t = t[a['image_id']] if isinstance(t, dict) else t
                    out, info, stage = classify(g, byimg[p][a['image_id']]['predictions'], t, matched[p], tr[p][a['image_id']])
                    bs = info['best_same']
                    row.update({f'{p}_outcome': out, f'{p}_stage': stage, f'{p}_best_same_IoU': bs['iou'] if bs else None, f'{p}_best_same_score': bs['score'] if bs else None,
                                f'{p}_best_same_tile': bs['tile_id'] if bs else None})
                row['P1_vs_P0'] = {(True, True): 'both', (True, False): 'loss', (False, True): 'gain', (False, False): 'neither'}[(row['P0_outcome'] == 'TP', row['P1_outcome'] == 'TP')]
                rows.append(row)
    return rows


def fp_lineage(coco, recs, th):
    """Above-threshold output predictions per source of the kept box (full / tile1920 / detail768), FP by greedy matching."""
    out = []
    grid = {r['image_id']: r for r in read_json(RP/'grid_manifest.json')['images']}
    for c, rs in recs.items():
        for scope in ['full40_refit', 'merged_held40']:
            t_all = th[(c, scope)]
            ca = Cache(coco, rs)
            byimg = {r['image_id']: r for r in rs}
            cnt = Counter()
            for e in ca.events:
                t = t_all[e['image_id']] if isinstance(t_all, dict) else t_all
                if e['score'] < t[e['cls']]:
                    continue
                p = byimg[e['image_id']]['predictions'][e['prediction_index']]
                n0 = grid[e['image_id']]['passes_P0']
                src = 'full' if p['tile_id'] == 0 else 'tile1920' if p['tile_id'] < n0 else 'detail768'
                cnt[(src, 'TP' if e['TP'] else 'FP')] += 1
            out.append(dict(cell=c, scope=scope, **{f'{s}_{k}': cnt[(s, k)] for s in ['full', 'tile1920', 'detail768'] for k in ['TP', 'FP']}))
    return out


def bootstrap(coco, caches, th):
    folds = read_json(ROOT/'reports/skin_multicondition_v3_1/fold_manifest.json')['folds']
    bc = caches['B0_P0']
    gt = np.stack([bc.denominators(f['held_ids'])[0] for f in folds])
    sizes = np.stack([bc.denominators(f['held_ids'])[1] for f in folds])
    ns = np.array([len(f['held_ids']) for f in folds])
    labels = ['recall', 'small_recall', 'precision', 'FP_per_image', 'nodule_recall', 'atrophic_scar_recall', 'hypertrophic_scar_recall', 'macro_F1']
    res = {}
    for scope in ['merged_held40', 'full40_refit']:
        counts = {c: np.stack([caches[c].counts(th[(c, scope)], f['held_ids']) for f in folds]) for c in caches}
        rng = np.random.default_rng(2026)
        samples = {c: [] for c in caches}
        for _ in range(2000):
            ix = rng.integers(0, 8, 8)
            for c in caches:
                m = metric_counts(counts[c][ix].sum(0), gt[ix].sum(0), sizes[ix].sum(0), int(ns[ix].sum()))
                samples[c].append([m['recall'], m['small_recall'], m['precision'], m['FP_per_image'], *[m['per_class'][k]['recall'] for k in PROTECTED], m['macro_F1']])
        S = {c: np.array(v, dtype=float) for c, v in samples.items()}
        out = {}
        pairs = [(f'{a}-{b}', S[a]-S[b]) for a, b in COMPS]+[('(C_P1-C_P0)-(B0_P1-B0_P0)', (S['C_P1']-S['C_P0'])-(S['B0_P1']-S['B0_P0']))]
        for name, d in pairs:
            out[name] = {}
            for j, lab in enumerate(labels):
                v = d[:, j]
                v = v[np.isfinite(v)]
                out[name][lab] = dict(CI95=np.quantile(v, [.025, .975]).tolist() if len(v) else None, mean=float(v.mean()) if len(v) else None, valid_repeats=int(len(v)))
        res[scope] = out
    return dict(at=now(), repeats=2000, seed=2026, unit='8 inferred source groups (fold held sets), development val reused; not verified patients',
                note='Numerators and denominators recomputed per replicate; full40_refit uses full-fit thresholds (selection optimism). CI does not override protected-class gates.', results=res)


def latency():
    """All 4 cells, same env and wrapper: warmup 5 first images by id, then one synchronized pass over 40."""
    import time
    import torch
    from .common import quiet_ultralytics
    quiet_ultralytics()
    coco = read_json(DATA/'coco/val.json')
    ims = sorted(coco['images'], key=lambda im: im['id'])
    res = {}
    with session('gpu', 'PIA-07_latency_4cells'):
        for w in WEIGHTS:
            for p in PROFILES:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                pred = PassPredictor(WEIGHTS[w])
                load_s = time.perf_counter()-t0
                first = None
                for j, im in enumerate(ims[:5]):
                    torch.cuda.synchronize()
                    s = time.perf_counter()
                    img = load_image(im)
                    ps, _, _ = pred.predict_image(img, im['id'], include_detail=p == 'P1')
                    merge_trace(flatten(ps))
                    torch.cuda.synchronize()
                    if j == 0:
                        first = (time.perf_counter()-s)*1000
                times, cpu, npass = [], [], []
                g0 = time.perf_counter()
                for im in ims:
                    torch.cuda.synchronize()
                    s, c0 = time.perf_counter(), time.process_time()
                    img = load_image(im)
                    ps, _, _ = pred.predict_image(img, im['id'], include_detail=p == 'P1')
                    preds = flatten(ps)
                    record(im['id'], img.shape[1], img.shape[0], preds, merge_trace(preds)[2])
                    torch.cuda.synchronize()
                    times.append((time.perf_counter()-s)*1000)
                    cpu.append(time.process_time()-c0)
                    npass.append(len(ps))
                res[cell(w, p)] = dict(first_call_ms=first, model_load_s=load_s, p50_ms=float(np.percentile(times, 50)), p95_ms=float(np.percentile(times, 95)), mean_ms=float(np.mean(times)),
                                       total_s_40=float(time.perf_counter()-g0), cpu_process_s_40=float(np.sum(cpu)), mean_passes=float(np.mean(npass)),
                                       peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30, peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30)
                print('LAT', cell(w, p), res[cell(w, p)], flush=True)
                del pred
                gc.collect()
    gm = read_json(RP/'grid_manifest.json')
    for c, r in res.items():
        p = c.split('_')[1]
        r['source_pixels_per_image'] = float(np.mean([im[f'source_pixels_{p}'] for im in gm['images']]))
        r['input_pixels_per_image'] = float(np.mean([im[f'input_pixels_{p}'] for im in gm['images']]))
    for w in WEIGHTS:
        res[f'{w}_P1_over_P0'] = dict(p50=res[cell(w, 'P1')]['p50_ms']/res[cell(w, 'P0')]['p50_ms'], p95=res[cell(w, 'P1')]['p95_ms']/res[cell(w, 'P0')]['p95_ms'])
    import torch
    return dict(at=now(), gpu=torch.cuda.get_device_name(0), method='end-to-end read+preprocess+forward+merge, no threshold search; warmup 5 by id; 1 pass 40 images; CUDA synchronize', cells=res)


def panel_p1(e, recs, th, out):
    """<=24 fixed cases (held scope): per weights P1 protected losses (nodule, hypertrophic), P1 tiny gains, controls; sorted by image/annotation id."""
    from PIL import Image, ImageDraw
    coco = read_json(DATA/'coco/val.json')
    held = [r for r in e if r['scope'] == 'merged_held40']
    by = lambda rs: sorted(rs, key=lambda r: (r['image_id'], r['annotation_id']))
    spec = []
    for w in WEIGHTS:
        rs = [r for r in held if r['weights'] == w]
        spec += [(f'{w}_nodule_P1loss', by([r for r in rs if r['label'] == 'nodule' and r['P1_vs_P0'] == 'loss']), 3),
                 (f'{w}_hypertrophic_P1loss', by([r for r in rs if r['label'] == 'hypertrophic_scar' and r['P1_vs_P0'] == 'loss']), 3),
                 (f'{w}_tiny_P1gain', by([r for r in rs if r['size'] == 'lt8px' and r['P1_vs_P0'] == 'gain']), 3),
                 (f'{w}_protected_P1gain', by([r for r in rs if r['label'] in ('nodule', 'hypertrophic_scar') and r['P1_vs_P0'] == 'gain']), 2),
                 (f'{w}_control', by([r for r in rs if r['label'] in ('nodule', 'hypertrophic_scar') and r['P1_vs_P0'] == 'both']), 1)]
    chosen = []
    for name, rs, n in spec:
        chosen += [(name, r) for r in rs[:n]]
    chosen = chosen[:24]
    ann = {a['id']: a for a in coco['annotations']}
    images = {im['id']: im for im in coco['images']}
    byimg = {c: {r['image_id']: r for r in rs} for c, rs in recs.items()}
    sheet = Image.new('RGB', (4*610, 6*330), '#222')
    d0 = ImageDraw.Draw(sheet)
    img_cache = {}
    cases = []
    for i, (name, r) in enumerate(chosen):
        a = ann[r['annotation_id']]
        iid = a['image_id']
        if iid not in img_cache:
            img_cache = {iid: load_image(images[iid])[:, :, ::-1]}
        img = img_cache[iid]
        x, y, bw, bh = a['bbox']
        side = max(160, 3*max(bw, bh))
        cx, cy = x+bw/2, y+bh/2
        x0, y0 = int(max(0, cx-side/2)), int(max(0, cy-side/2))
        x1, y1 = int(min(img.shape[1], cx+side/2)), int(min(img.shape[0], cy+side/2))
        n0 = read_json(UP/'P1'/r['weights']/f'{iid}.json')['P0_windows']
        for j, p in enumerate(PROFILES):
            c = cell(r['weights'], p)
            t = th[(c, 'merged_held40')][iid]
            pic = Image.fromarray(np.ascontiguousarray(img[y0:y1, x0:x1])).convert('RGB')
            s = 300/max(pic.size)
            pic = pic.resize((max(1, int(pic.size[0]*s)), max(1, int(pic.size[1]*s))))
            d = ImageDraw.Draw(pic)
            for q in byimg[c][iid]['predictions']:
                if q['detector_score'] < t[q['class_id']]:
                    continue
                b = q['bbox_xyxy']
                if b[2] < x0 or b[0] > x1 or b[3] < y0 or b[1] > y1:
                    continue
                col = ('magenta' if q['tile_id'] >= n0 else 'red') if q['class_id'] == a['category_id']-1 else 'orange'
                d.rectangle([(b[0]-x0)*s, (b[1]-y0)*s, (b[2]-x0)*s, (b[3]-y0)*s], outline=col, width=1)
            d.rectangle([(x-x0)*s, (y-y0)*s, (x+bw-x0)*s, (y+bh-y0)*s], outline='lime', width=2)
            d.text((3, 3), f"{c} {r[p+'_outcome']}", fill='yellow')
            canvas = Image.new('RGB', (300, 300), '#111')
            canvas.paste(pic, (0, 0))
            sheet.paste(canvas, ((i % 4)*610+j*305, (i//4)*330))
        d0.text(((i % 4)*610+3, (i//4)*330+302), f"{name} img{iid} ann{a['id']} {r['label']}", fill='white')
        cases.append(dict(group=name, annotation_id=a['id'], image_id=iid, label=r['label'], P0=r['P0_outcome'], P1=r['P1_outcome'], P1_stage=r['P1_stage']))
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=90)
    return cases


def main(part='all'):
    protected_check()
    task('PIA-07', 'IN_PROGRESS', 'analysis '+part)
    if part in ('all', 'latency') and not (RP/'performance.json').exists():
        write_json(RP/'performance.json', latency())
    if part == 'latency':
        return
    with session('cpu', 'PIA-07_analysis'):
        coco = read_json(DATA/'coco/val.json')
        recs = {cell(w, p): read_jsonl(records_path(w, p)) for w, p in CELLS}
        caches = {c: Cache(coco, r) for c, r in recs.items()}
        th, ap = thresholds()
        f = factor_table(caches, th, ap)
        write_csv(RP/'factor_comparison.csv', f, list(f[0]))
        e = error_analysis(coco, recs, caches, th)
        write_csv(RP/'error_analysis.csv', e, list(e[0]))
        lin = fp_lineage(coco, recs, th)
        write_csv(RP/'fp_lineage.csv', lin, list(lin[0]))
        write_json(RP/'paired_group_bootstrap.json', bootstrap(coco, caches, th))
        # Summaries for the report.
        summ = {}
        for w in WEIGHTS:
            for scope in ['merged_held40', 'full40_refit']:
                rs = [r for r in e if r['weights'] == w and r['scope'] == scope]
                s = {}
                for lab in ['nodule', 'atrophic_scar', 'hypertrophic_scar', 'tiny_all']:
                    sub = [r for r in rs if (r['size'] == 'lt8px' if lab == 'tiny_all' else r['label'] == lab)]
                    s[lab] = dict(transitions=dict(Counter(r['P1_vs_P0'] for r in sub)),
                                  P1_loss_outcomes=dict(Counter(f"{r['P1_outcome']}|{r['P1_stage']}" for r in sub if r['P1_vs_P0'] == 'loss')),
                                  P0_miss_stages=dict(Counter(f"{r['P0_outcome']}|{r['P0_stage']}" for r in sub if r['P0_outcome'] != 'TP')),
                                  P1_miss_stages=dict(Counter(f"{r['P1_outcome']}|{r['P1_stage']}" for r in sub if r['P1_outcome'] != 'TP')))
                summ[f'{w}|{scope}'] = s
        passes = {w: read_jsonl(RP/'passes'/f"{cell(w, 'P1')}.jsonl") for w in WEIGHTS}
        cap = {w: dict(cap2000_hit_P0_images=sum(t['cap2000_hit_P0'] for t in passes[w]), cap2000_hit_P1_images=sum(t['cap2000_hit_P1'] for t in passes[w]),
                       mean_after_nms_P0=float(np.mean([t['after_nms_P0'] for t in passes[w]])), mean_after_nms_P1=float(np.mean([t['after_nms_P1'] for t in passes[w]])),
                       mean_output_from_detail=float(np.mean([t['output_from_detail'] for t in passes[w]]))) for w in WEIGHTS}
        cases = panel_p1(e, recs, th, RP/'panel/P1_vs_P0_cases.jpg')
        write_json(RP/'error_summary.json', dict(at=now(), summary=summ, cap=cap, panel_cases=cases, note='Outcome order: TP, score_low, wrong_class, localization, matching_competition_or_NMS, cap, missing_proposal; stage from full pass trace (P0 subset trace equals pilot cache exactly).'))
    task('PIA-07', 'IN_PROGRESS', 'factor/error/bootstrap/performance written; panel pending')
    print('ANALYSIS DONE', flush=True)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'all')
