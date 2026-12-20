"""Virtual RR samples with deterministic per-sample augmentation and annotation lineage."""
import random
import numpy as np
import torch
from ultralytics.cfg import get_cfg
from ultralytics.data.augment import RandomPerspective,Albumentations
from scripts.skin_multicondition_v2.virtual_data import VirtualDataset
from .common import *

def small_boxes(box1,box2,wh_thr=2,ar_thr=100,area_thr=.1,eps=1e-16):
    return RandomPerspective.box_candidates(box1,box2,wh_thr=0,ar_thr=ar_thr,area_thr=area_thr,eps=eps)

def walk(t):
    yield t
    for c in getattr(t,'transforms',[]):yield from walk(c)

def settings():
    cfg=read_json(ROOT/'configs/skin_multicondition_v3/protocol.json')['augmentation']
    cfg.update(lr0=5e-5,patience=0,epochs=30,optimizer='AdamW',weight_decay=.0005)
    return get_cfg(overrides=cfg)

class Dataset(VirtualDataset):
    def get_img_files(self,img_path):return [str(REPORT/'virtual_names'/f"{r['id']}.jpg") for r in self.rows]
    def get_labels(self):
        labels=super().get_labels()
        # Geometry handles labels as opaque IDs. Restore class only after every transform.
        for label,row in zip(labels,self.rows):label['cls']=np.array([[a['annotation_id']] for a in row['annotations']],dtype=np.float32)
        return labels
    def build_transforms(self,hyp=None):
        out=super().build_transforms(hyp)
        for t in walk(out):
            if isinstance(t,RandomPerspective):t.box_candidates=small_boxes
            if isinstance(t,Albumentations):assert not getattr(t,'contains_spatial',False),'Unexpected extra spatial augmentation'
        return out
    def sample(self,index,seed):
        py=random.getstate();npstate=np.random.get_state();ts=torch.get_rng_state()
        try:
            random.seed(seed);np.random.seed(seed);torch.set_rng_state(torch.Generator().manual_seed(seed).get_state())
            for root in [self.transforms,self.tile_transforms]:
                for t in walk(root):
                    if isinstance(t,Albumentations) and t.transform is not None and hasattr(t.transform,'set_random_seed'):t.transform.set_random_seed(seed)
            out=super().__getitem__(index);ann=out['cls'].flatten().long()
            mapping={a['annotation_id']:a['class_id'] for a in self.rows[index]['annotations']}
            assert all(int(a) in mapping for a in ann)
            out['cls']=torch.tensor([[mapping[int(a)]] for a in ann],dtype=torch.float32).reshape(-1,1)
            out['ann_id']=ann;out['parent_id']=self.rows[index]['parent_image_id'];out['pool_index']=index
            return out
        finally:
            random.setstate(py);np.random.set_state(npstate);torch.set_rng_state(ts)

def dataset(augment=True):
    args=settings();rows=read_jsonl(REPORT/'virtual_pool.jsonl')
    return Dataset(rows,img_path='virtual',imgsz=1280,cache=False,augment=augment,hyp=args,rect=False,batch_size=2,stride=32,data={'names':dict(enumerate(LABELS)),'nc':8,'channels':3},task='detect')

def batch_for(ds,samples,device):
    items=[ds.sample(s['pool_index'],s['augmentation_seed']) for s in samples]
    # Explicit collation prevents metadata IDs being modified or concatenated as class labels.
    batch=dict(img=torch.stack([i['img'] for i in items]).to(device).float()/255,
        cls=torch.cat([i['cls'] for i in items]).to(device),bboxes=torch.cat([i['bboxes'] for i in items]).to(device),
        batch_idx=torch.cat([torch.full((len(i['cls']),),j) for j,i in enumerate(items)]).to(device),
        ann_id=torch.cat([i['ann_id'] for i in items]).to(device),parent_ids=[i['parent_id'] for i in items])
    return batch
