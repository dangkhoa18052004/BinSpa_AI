"""CPU: write + lock the protocol, then cut 'not a lesion' crops from out-of-fold detector mistakes on the 190 train images."""
from collections import Counter, defaultdict
import cv2
import numpy as np
from .common import *
from scripts.skin_multicondition_v1.build_crops import crop_square, side_of
from scripts.skin_multicondition_v1.evaluation.evaluator import iou

PROTOCOL = dict(version=VERSION, question='Does a crop classifier with a not-a-lesion option improve the whole C3 system on VAL40?',
    detector='C3 unchanged (S1 records). Only RF-DETR boxes are classified; nodule stays with B0 and its anchored threshold',
    train=TRAIN,
    train_crops='gt_jitter + oof_proposal (existing, 8 types) + background: OOF proposals, score>=.05, max IoU<.2 with every label and no label centre inside the box. Boxes between are ignored',
    known_limit='a background crop can be a real but unlabeled lesion; OOF boxes come from YOLO26s, not RF-DETR',
    fusion=dict(rescore='PRIMARY (new classifier): type kept, score=sqrt(s*p[type])', filter='score=sqrt(s*(1-p[not_a_lesion])), type kept',
                rename='type=argmax over the 7 RF-DETR types, score=sqrt(s*p[new type]), then class NMS .70'),
    no_training_reference='existing 8-class C4_B and C2_A with rescore and rename',
    thresholds='C3 T0/T1 search refit per variant, fit35/held5 x 8 folds, class 4 anchored',
    gates='unchanged gates() and decide() of c3_rf_lr_ab_v1 on C3 vs primary; other variants are exploratory', test45='never read')


def background():
    c = read_json(DATA/'coco/train.json'); ims = {i['id']: i for i in c['images']}; gts = defaultdict(list)
    held = {i['id'] for s in ('val', 'test') for i in read_json(DATA/f'coco/{s}.json')['images']}; assert not held & set(ims)
    for a in c['annotations']:
        x, y, w, h = a['bbox']; gts[a['image_id']].append([x, y, x+w, y+h])
    recs = []
    for k in range(3):
        recs += read_jsonl(next((ROOT/'runs/skin_multicondition_v1').glob(f'skin_multicondition_v1_yolo26s_A_s42_oof{k}_*'))/'oof_predictions.jsonl')
    assert {r['image_id'] for r in recs} == set(ims) and len(recs) == len(ims)
    rows, stat = [], Counter(); (BG/'train').mkdir(parents=True, exist_ok=True)
    for r in recs:
        iid = r['image_id']; pp = [p for p in r['predictions'] if p['detector_score'] >= .05]; g = np.array(gts[iid], float).reshape(-1, 4)
        if not pp: continue
        b = np.array([p['bbox_xyxy'] for p in pp]); m = iou(b, g).max(1) if len(g) else np.zeros(len(b)); cx, cy = (g[:, 0]+g[:, 2])/2, (g[:, 1]+g[:, 3])/2
        img = cv2.imread(str(DATA/ims[iid]['file_name']), cv2.IMREAD_COLOR); assert img.shape[:2] == (ims[iid]['height'], ims[iid]['width'])
        for j, p in enumerate(pp):
            if m[j] >= .2: stat['lesion_or_near'] += 1; continue
            if ((cx >= b[j, 0]) & (cx <= b[j, 2]) & (cy >= b[j, 1]) & (cy <= b[j, 3])).any(): stat['label_centre_inside'] += 1; continue
            cid = f'bg_{iid}_{j}'; arr, box = crop_square(img, (b[j, 0]+b[j, 2])/2, (b[j, 1]+b[j, 3])/2, side_of(b[j]))
            cv2.imwrite(str(BG/'train'/f'{cid}.jpg'), arr, [cv2.IMWRITE_JPEG_QUALITY, 95]); stat['background'] += 1
            rows.append(dict(crop_id=cid, split='train', image_id=iid, label=8, box=b[j].tolist(), crop_box=box, det_class=p['class_id'], det_score=p['detector_score'], status='used'))
    jsonl(BG/'background.jsonl', rows)
    return dict(images=len({r['image_id'] for r in rows}), **stat)


if __name__ == '__main__':
    assert not (RF/'PROTOCOL.sha256.json').exists()
    write_json(CF/'PROTOCOL.json', PROTOCOL)
    lock = dict(at=now(), sha256=sha(CF/'PROTOCOL.json'), locked_files={p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(CODE.glob('*.py'))})
    write_json(RF/'PROTOCOL.sha256.json', lock); write_json(RF/'protocol_lock.json', lock)
    prot = [A_CKPT, ROOT/'models/candidates/skin_multicondition_v1_rr1/detector.pt', C3_PRED, ROOT/'configs/c3_s1t1_local_demo_v1/bundle.json', CROPS/'gt_jitter.jsonl', CROPS/'oof_proposal.jsonl', *OLD_CLF.values()]
    write_json(RF/'protected_files.json', dict(at=now(), hashes={p.relative_to(ROOT).as_posix(): sha(p) for p in prot})); assert sha(A_CKPT) == A_CKPT_SHA
    with session('background_crops', 'CPU'): res = background()
    write_json(RF/'CROPS.json', dict(at=now(), **res, background_sha256=sha(BG/'background.jsonl'))); print(res)
