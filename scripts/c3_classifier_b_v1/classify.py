"""GPU: classifier probabilities for every RF-DETR box in C3's saved VAL40 predictions. Usage: classify C4_B C2_A B9"""
import sys
import cv2
import numpy as np
import torch
from .common import *
from .train import build
from scripts.skin_multicondition_v1.train_classifier import build_model
from scripts.skin_multicondition_v1.pipeline_ablation import classify_boxes


def main():
    protocol_check(); recs = read_jsonl(C3_PRED); files = {i['id']: i['file_name'] for i in read_json(DATA/'coco/val.json')['images']}; assert set(files) == {r['image_id'] for r in recs}
    for name in sys.argv[1:]:
        ck_path = OLD_CLF.get(name, UF/'train/final_EMA.pt'); ck = torch.load(ck_path, map_location='cpu', weights_only=False); assert ck['labels'] == (LABELS if name in OLD_CLF else CLASSES)
        m = build_model(ck['arch'], 'IMAGENET1K_V1', pretrained=False)[0] if name in OLD_CLF else build(False); m.load_state_dict(ck['model']); m.eval().cuda().to(memory_format=torch.channels_last); out = {}
        with session(f'classify_{name}', 'GPU') as check:
            t = time.perf_counter()
            for r in recs:
                check(); img = cv2.cvtColor(cv2.imread(str(DATA/files[r['image_id']])), cv2.COLOR_BGR2RGB)
                out[str(r['image_id'])] = classify_boxes(m, img, [p['bbox_xyxy'] for p in r['predictions']])
            sec = time.perf_counter()-t
        np.savez_compressed(UF/f'probs_{name}.npz', **out)
        write_json(RF/f'PROBS_{name}.json', dict(at=now(), classifier=name, checkpoint_sha256=sha(ck_path), predictions_sha256=sha(C3_PRED), seconds_per_image=sec/len(recs), sha256=sha(UF/f'probs_{name}.npz'))); print(name, 'done', round(sec/len(recs), 3), 's/image', flush=True)


if __name__ == '__main__': main()
