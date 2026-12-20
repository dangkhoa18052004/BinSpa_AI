"""Unchanged historical Predictor.passes (FP32 noTF32, full+P0 tiles) with an arm's EMA60.

Before scoring a new arm: the same code path with A's EMA60 must reproduce A's cached val raw for 3 hash-chosen
images (box 1e-4, score 1e-6, classes exact). Optional --train: 190 train images for the mechanism analysis.
"""
import argparse
import gc
import hashlib
import os
import subprocess
import numpy as np
import torch
from .common import *
from scripts.c3_s1t1_seed_stability_v1.adapter import Adapter
from scripts.c3_s1t1_seed_stability_v1.engine import seed
from scripts.nb2_rfdetr_context_v1.infer_01 import Predictor as HistoricalPredictor
from scripts.skin_multicondition_v1.recall_recovery import read_bgr


class Predictor(HistoricalPredictor):
    def __init__(self, arm, checkpoint, expected_sha):
        seed(2026); self.adapter = Adapter(read_json(CF/f'arm_{arm}/effective_config.json')['recipe'], 2026)
        self.model = self.adapter.build(False).cuda().eval(); seed(2026)
        assert sha(checkpoint) == expected_sha
        ck = torch.load(checkpoint, map_location='cpu', weights_only=False)
        assert ck['epoch'] == 60 and ck['weights_kind'] == 'EMA'
        self.model.load_state_dict(ck['model'], strict=True)
        assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32


def qa_ids(ims):
    return sorted(ims, key=lambda im: hashlib.sha256(f'c3rflr|qa|{im["id"]}'.encode()).hexdigest())[:3]


def compare(a_path, b_path):
    with np.load(a_path) as a, np.load(b_path) as b:
        same_n = a['boxes'].shape == b['boxes'].shape
        r = dict(same_count=same_n, box_max_abs=float(np.abs(a['boxes']-b['boxes']).max()) if same_n else None,
                 score_max_abs=float(np.abs(a['scores']-b['scores']).max()) if same_n else None,
                 classes_exact=bool(same_n and (a['classes'] == b['classes']).all() and (a['tiles'] == b['tiles']).all()))
    r['pass'] = bool(same_n and r['box_max_abs'] <= 1e-4 and r['score_max_abs'] <= 1e-6 and r['classes_exact'])
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--arm', choices=['A', 'B'], required=True); ap.add_argument('--split', choices=['val', 'train'], default='val'); args = ap.parse_args()
    protocol_check()
    summ = read_json(RF/f'arm_{args.arm}/training_summary.json'); assert summ['status'] == 'COMPLETE'
    ckpt = ROOT/summ['checkpoint']
    out_name = f'inference_{args.split}.json'; assert not (RF/f'arm_{args.arm}'/out_name).exists()
    if args.split == 'val': assert (RF/'CODE_PREREGISTERED.json').exists(), 'evaluation code must be registered before new quality outputs'
    assert not (UF/'gpu_owner.json').exists()
    apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,process_name', '--format=csv,noheader'], text=True).strip()
    assert not apps, f'other GPU compute apps present: {apps}'
    with (UF/'gpu_owner.json').open('x', encoding='utf8') as f: json.dump(dict(pid=os.getpid(), at=now(), task=f'infer_{args.arm}_{args.split}'), f)
    try:
        with session(f'infer_{args.arm}_{args.split}', 'GPU') as check:
            coco = read_json(DATA/f'coco/{args.split}.json'); ims = sorted(coco['images'], key=lambda i: i['id'])
            qa = []
            if args.split == 'val':
                pa = Predictor('A', A_CKPT, A_CKPT_SHA)
                for im in qa_ids(ims):
                    path = UF/f'qa/infer_A_repro/{im["id"]}.npz'; pa.passes(read_bgr(DATA/im['file_name']), im['id'], path)
                    qa.append(dict(image_id=im['id'], **compare(path, A_VAL_RAW/f'{im["id"]}.npz')))
                del pa; gc.collect(); torch.cuda.empty_cache()
                assert all(r['pass'] for r in qa), f'REFERENCE_MISMATCH inference path: {qa}'
            p = Predictor(args.arm, ckpt, summ['checkpoint_sha256']); rows = []; t0 = time.perf_counter()
            folder = UF/f'arm_{args.arm}/raw/{"NB2" if args.split == "val" else "NB2_train"}'
            for im in ims:
                check(margin=120)
                path = folder/f'{im["id"]}.npz'; assert not path.exists()
                t = time.perf_counter(); ps = p.passes(read_bgr(DATA/im['file_name']), im['id'], path); torch.cuda.synchronize()
                rows.append(dict(image_id=im['id'], passes=len(ps), seconds=time.perf_counter()-t, sha256=sha(path)))
            write_once(RF/f'arm_{args.arm}'/out_name, dict(at=now(), status='PASS', split=args.split, images=len(rows), seconds=time.perf_counter()-t0,
                inference_path_QA_vs_A_cache=qa, checkpoint_sha256=summ['checkpoint_sha256'], FP32_no_TF32=True, rows=rows,
                predictor='unchanged scripts.nb2_rfdetr_context_v1.infer_01.Predictor.passes', peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20))
            print('INFER_DONE', args.arm, args.split, len(rows), time.perf_counter()-t0, flush=True)
    finally:
        (UF/'gpu_owner.json').rename(UF/f'gpu_owner_completed_infer_{args.arm}_{args.split}_{os.getpid()}.json')


if __name__ == '__main__':
    main()
