"""M02 QA (3 val images vs cache) -> M03 train inference (unchanged historical Predictor.passes) -> M04 letterbox control.

Single GPU job. The user's idle demo server may hold a GPU context; it is not stopped. Checkpoint is read-only.
"""
import os
import sys
import math
import hashlib
from .common import *
import numpy as np
import torch
import torch.nn.functional as F
from scripts.nb2_rfdetr_context_v1.infer_01 import Predictor  # historical: loads continuation_01 final_EMA.pt, FP32/no TF32 via seed()
from scripts.nb1_parent_context_v1.data import resize_view, letterbox
from scripts.post_pilot_inference_audit_v1.grid import p0_windows
from scripts.post_pilot_inference_audit_v1.engine import pack
from scripts.skin_multicondition_v1.recall_recovery import read_bgr, to_parent
from scripts.skin_multicondition_v1.adapters.records import canonical_record


def qa_ids(ims):
    return sorted(ims, key=lambda im: hashlib.sha256(f'c3rtv|qa|{im["id"]}'.encode()).hexdigest())[:3]


@torch.no_grad()
def passes_letterbox(p, image, iid, save):
    """Identical to Predictor.passes except geometry: centered square letterbox 1280 (as training ViewCache), no augmentation."""
    h, w = image.shape[:2]; passes = []; raw = {}
    for tid, window in enumerate(p0_windows(w, h)):
        small, (sx, sy) = resize_view(image, window)
        lb, (left, top) = letterbox(small)
        ih, iw = small.shape[:2]; H, W = lb.shape[:2]
        x = torch.from_numpy(np.ascontiguousarray(lb[:, :, ::-1].transpose(2, 0, 1))).cuda().float()[None]/255
        out = p.model(p.adapter._samples(x))
        logits = out['pred_logits']; boxes = out['pred_boxes']
        clean = dict(pred_logits=logits[..., :8], pred_boxes=boxes)
        native = p.adapter.postprocess(clean, torch.tensor([[H, W]], device='cuda'))[0]
        _, _, query = p.adapter.postprocess._select_topk(clean['pred_logits'])
        bb = native['boxes'].float().cpu().numpy(); bb[:, [0, 2]] -= left; bb[:, [1, 3]] -= top
        bb[:, [0, 2]] /= sx; bb[:, [1, 3]] /= sy
        cropw, croph = window[2]-window[0], window[3]-window[1]
        bb[:, [0, 2]] = bb[:, [0, 2]].clip(0, cropw); bb[:, [1, 3]] = bb[:, [1, 3]].clip(0, croph)
        scores = native['scores'].float().cpu().tolist(); labels = native['labels'].cpu().tolist()
        cr = canonical_record(iid, [cropw, croph], bb.tolist(), scores, labels)
        preds = [dict(q, bbox_xyxy=to_parent(q['bbox_xyxy'], window[:2], (w, h)), tile_id=tid, source='NB2_letterbox') for q in cr['predictions'] if q['detector_score'] >= .001]
        passes.append(dict(tile_id=tid, window=list(window), predictions=preds))
        raw[f'logits_{tid}'] = logits[0].float().cpu().numpy(); raw[f'normalized_boxes_{tid}'] = boxes[0].float().cpu().numpy()
        raw[f'native_query_{tid}'] = query[0].cpu().numpy(); raw[f'native_class_{tid}'] = native['labels'].cpu().numpy()
        raw[f'native_score_{tid}'] = native['scores'].float().cpu().numpy(); raw[f'input_shape_{tid}'] = np.array([H, W, ih, iw], np.int32)
        raw[f'pad_{tid}'] = np.array([left, top], np.int32)
    save.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(save, **pack(passes), **raw)
    return passes


def main():
    lock = read_json(RF/'MEASUREMENT_PROTOCOL.sha256.json'); assert lock['sha256'] == sha(CF/'MEASUREMENT_PROTOCOL.json')
    assert not (RF/'INFERENCE_QA.json').exists()
    owner = UF/'gpu_owner.json'; UF.mkdir(parents=True, exist_ok=True)
    with owner.open('x', encoding='utf8') as f: json.dump(dict(pid=os.getpid(), at=now()), f)
    try:
        with session('M02_M04_gpu', 'GPU') as check:
            assert sha(CKPT) == read_json(RF/'INPUT_INVENTORY.json')['checkpoint_sha256']
            p = Predictor()
            assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
            va = read_json(DATA/'coco/val.json'); tr = read_json(DATA/'coco/train.json')
            # M02
            qa = []
            for im in qa_ids(va['images']):
                t = time.perf_counter(); p.passes(read_bgr(DATA/im['file_name']), im['id'], QA_RAW/f'{im["id"]}.npz'); torch.cuda.synchronize(); sec = time.perf_counter()-t
                with np.load(QA_RAW/f'{im["id"]}.npz') as a, np.load(VAL_RAW/f'{im["id"]}.npz') as b:
                    same_n = a['boxes'].shape == b['boxes'].shape
                    r = dict(image_id=im['id'], seconds=sec, n=len(a['scores']), n_ref=len(b['scores']), same_count=same_n,
                             box_max_abs=float(np.abs(a['boxes']-b['boxes']).max()) if same_n else None,
                             score_max_abs=float(np.abs(a['scores']-b['scores']).max()) if same_n else None,
                             classes_exact=bool(same_n and (a['classes'] == b['classes']).all() and (a['tiles'] == b['tiles']).all()),
                             logits_max_abs=float(max(np.abs(a[k]-b[k]).max() for k in a.files if k.startswith('logits_'))))
                r['pass'] = bool(same_n and r['box_max_abs'] <= 1e-4 and r['score_max_abs'] <= 1e-6 and r['classes_exact'])
                qa.append(r); print('QA', r, flush=True)
            ok = all(r['pass'] for r in qa)
            write_once(RF/'INFERENCE_QA.json', dict(at=now(), status='PASS' if ok else 'REFERENCE_MISMATCH', images=qa, tolerance=dict(box=1e-4, score=1e-6, classes='exact'),
                                                    note='user demo server (port 8012) held an idle GPU context; not stopped'))
            if not ok:
                print('REFERENCE_MISMATCH: stop before train inference'); sys.exit(2)
            # M03
            rows = []; t0 = time.perf_counter()
            for im in sorted(tr['images'], key=lambda i: i['id']):
                check(margin=900)
                out = TRAIN_RAW/f'{im["id"]}.npz'; assert not out.exists()
                t = time.perf_counter(); ps = p.passes(read_bgr(DATA/im['file_name']), im['id'], out); torch.cuda.synchronize()
                rows.append(dict(image_id=im['id'], passes=len(ps), seconds=time.perf_counter()-t, sha256=sha(out)))
            write_once(RF/'inference_summary_train.json', dict(at=now(), status='PASS', images=len(rows), seconds=time.perf_counter()-t0, rows=rows,
                                                               peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20, predictor='unchanged scripts.nb2_rfdetr_context_v1.infer_01.Predictor.passes'))
            print('M03 done', len(rows), time.perf_counter()-t0, flush=True)
            # M04
            rows = []; t0 = time.perf_counter()
            for im in sorted(tr['images'], key=lambda i: i['id']):
                check(margin=120)
                out = LB_RAW/f'{im["id"]}.npz'; assert not out.exists()
                t = time.perf_counter(); ps = passes_letterbox(p, read_bgr(DATA/im['file_name']), im['id'], out); torch.cuda.synchronize()
                rows.append(dict(image_id=im['id'], passes=len(ps), seconds=time.perf_counter()-t, sha256=sha(out)))
            write_once(RF/'inference_summary_letterbox.json', dict(at=now(), status='PASS', images=len(rows), seconds=time.perf_counter()-t0, rows=rows,
                                                                   geometry='centered square letterbox 1280, pad 114, no augmentation; only difference vs M03'))
            print('M04 done', len(rows), time.perf_counter()-t0, flush=True)
    finally:
        owner.rename(UF/f'gpu_owner_completed_{os.getpid()}.json')


if __name__ == '__main__':
    main()
