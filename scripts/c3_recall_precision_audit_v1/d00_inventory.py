"""D00: inventory of inputs, caches (what stage each holds and where it is cut), resources; protected hashes."""
from .core import *
import subprocess
from collections import Counter

CODE_INPUTS = ['scripts/c3_s1t1_seed_stability_v1/continuation_evaluate.py', 'scripts/c3_s1t1_seed_stability_v1/common.py',
               'scripts/c3_s1t1_seed_stability_v1/continuation_common.py', 'scripts/c3_inference_policy_v1/backend.py',
               'scripts/c3_inference_policy_v1/selector.py', 'scripts/c3_inference_policy_v1/search.py', 'scripts/c3_inference_policy_v1/common.py',
               'scripts/c3_nb2_b0_nodule_v1/run.py', 'scripts/c3_nb2_b0_nodule_v1/common.py', 'scripts/post_pilot_inference_audit_v1/engine.py',
               'scripts/post_pilot_inference_audit_v1/grid.py', 'scripts/skin_multicondition_v4/cache.py', 'scripts/skin_multicondition_v1/evaluation/evaluator.py',
               'scripts/skin_multicondition_v1/error_analysis.py', 'scripts/nb2_rfdetr_context_v1/infer_01.py', 'scripts/nb1_parent_context_v1/data.py']
REPORT_INPUTS = ['reports/c3_s1t1_seed_stability_v1/continuation_01/'+x for x in
                 ['metrics.json', 'thresholds_by_seed.json', 'decision.json', 'GT_seed_stability.csv', 'per_class_by_seed.csv', 'metrics_by_seed.csv',
                  'evaluation_summary.json', 'execution_lock.json', 'FINAL_REPORT.md', 'nodule_selector_audit.csv']]+\
    [f'reports/c3_s1t1_seed_stability_v1/continuation_01/seed{s}/predictions.jsonl' for s in SEEDS]+\
    ['reports/c3_inference_policy_v1/predictions/C3_S1.jsonl', 'reports/c3_inference_policy_v1/metrics.json', 'reports/c3_inference_policy_v1/thresholds_by_fold.json',
     'reports/skin_multicondition_v3_1/fold_manifest.json', 'datasets/skin_multicondition_v1/coco/val.json', 'datasets/skin_multicondition_v1/coco/train.json',
     'configs/nb2_rfdetr_context_v1/effective_config.json', 'configs/nb2_rfdetr_context_v1/execution_addendum_01.json',
     'configs/nb2_rfdetr_context_v1/pool_manifest.jsonl', 'configs/nb2_rfdetr_context_v1/sample_order.jsonl', 'docs/AGENT_DEVELOPMENT_PLAN_C3_RECALL_PRECISION_V1.md']


def main():
    assert not (RF/'INPUT_INVENTORY.json').exists()
    with session('D00_inventory') as check:
        coco, ims = load_coco()
        files = list(CODE_INPUTS)+list(REPORT_INPUTS)
        for s in SEEDS:
            files += [str((RAW[s]/f'{im["id"]}.npz').relative_to(ROOT)).replace('\\', '/') for im in ims]
            files += [f'reports/c3_s1t1_seed_stability_v1/continuation_01/seed{s}/selector_trace/{im["id"]}.npz' for im in ims]
        files += [str((B0_RAW/f'{im["id"]}.npz').relative_to(ROOT)).replace('\\', '/') for im in ims]
        hashes = {}
        for f in files:
            check(); hashes[f] = sha(ROOT/f)
        write_once(RF/'protected_files.json', dict(at=now(), purpose='inputs read by this audit; re-verified at start/end of every session', hashes=hashes))
        cache = {}
        for s in SEEDS:
            per_pass = Counter(); floor_cut = 0; n = 0; minsc = 1.; passes = 0; qa = []
            for im in ims:
                pp = new_raw(s, im); n += len(pp); minsc = min(minsc, min(p['detector_score'] for p in pp))
                cnt = Counter(p['tile_id'] for p in pp)
                with np.load(RAW[s]/f'{im["id"]}.npz') as z:
                    nt = len(z['windows'])
                    for t in range(nt):
                        passes += 1; per_pass[cnt.get(t, 0)] += 1
                        floor_cut += int((z[f'native_score_{t}'] < .001).sum())
                if im['id'] in (ims[0]['id'], 155, 86):
                    qa.append(dict(image_id=im['id'], **verify_query_decoding(s, im, pp)))
            cache[f'NB2_seed{s}'] = dict(path=str(RAW[s].relative_to(ROOT)), images=len(ims), passes=passes, decoded_proposals=n,
                                         passes_with_exactly_500=per_pass[500], native_pairs_below_floor=floor_cut, min_score=minsc,
                                         query_logits_saved='300 queries x 9 logits per pass (8 classes + unused); normalized boxes; native top500 query/class index',
                                         query_decoding_check=qa)
        b0 = dict(n=0, maxpass=0)
        for im in ims:
            bo = load_raw('B0', im['id'], im); b0['n'] += len(bo)
            b0['maxpass'] = max(b0['maxpass'], max(Counter(p['tile_id'] for p in bo).values()))
        cache['B0_P0'] = dict(path=str(B0_RAW.relative_to(ROOT)), images=len(ims), proposals=b0['n'], max_per_pass=b0['maxpass'],
                              cut='YOLO26s one2one head, conf .001, max_det 2000 per pass; P0 prefix (n0_pred) of the P1 cache, exactly as continuation load_raw')
        git = subprocess.run(['git', 'status', '--porcelain'], cwd=ROOT, capture_output=True, text=True).stdout.splitlines()
        head = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        gpu = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.used,memory.total', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()
        inv = dict(at=now(), status='COMPLETE', git_head=head, git_status_lines=len(git), git_status_modified=[x for x in git if not x.startswith('??')],
                   python=os.sys.executable, torch=torch.__version__, cuda_visible_for_this_process=False, gpu_observed_not_used=gpu,
                   disk=storage(), images=len(ims), GT=len(coco['annotations']), files_hashed=len(hashes), caches=cache,
                   stages=dict(observed_raw='NB2 native top500 query/class per pass with score>=.001 (+300-query logits) and B0 P0 raw (<=2000/pass, conf .001)',
                               routed='NB2 classes 0,1,2,3,5,6,7 + B0 class4', NMS='class-aware batched_nms .70 over routed, full kept order',
                               S1='source_budget quota 63 B0/437 main, redistribution, <=500', operating='S1 score >= held fold threshold per class',
                               routing_removed='NB2 class4 and B0 classes !=4'),
                   metric=dict(matching='per image/class, predictions by descending score, each takes the unused GT with highest IoU>=.5 (Cache)',
                               tiny='size_bin: sqrt(w*h)*1280/max(W,H) < 8 (lt8px)', thresholds='held thresholds of the image fold (fit35/held5 x8)',
                               AP='coco_metrics on S1 records cap500 before thresholds'),
                   B0_loader='scripts.c3_nb2_b0_nodule_v1.run.load_raw(B0) as used by continuation_evaluate')
        write_once(RF/'INPUT_INVENTORY.json', inv)
        print(json.dumps(cache, indent=1)[:3000])


if __name__ == '__main__':
    main()
