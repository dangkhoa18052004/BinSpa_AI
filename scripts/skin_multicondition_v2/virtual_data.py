"""On-demand source decoding/cropping with bounded parent-first sampling."""
import copy
import math
from pathlib import Path
import cv2
import numpy as np
import torch
from ultralytics.data.dataset import YOLODataset
from ultralytics.data.augment import Compose,LetterBox,RandomHSV,RandomFlip,Format
from .common import REPORT,read_jsonl
from scripts.skin_multicondition_v1.recall_recovery import read_bgr


class ParentSampler(torch.utils.data.Sampler):
    def __init__(self,rows,generator,recipe='S'):
        self.rows=rows;self.generator=generator;self.recipe=recipe
        self.full=[i for i,r in enumerate(rows) if r['kind']=='full'];self.pools={}
        assert len(self.full)==190
        for size in ([1920] if recipe=='S' else [1280,1920]):
            parents={}
            for i,r in enumerate(rows):
                if r['tile_size']==size:parents.setdefault(r['parent_image_id'],[]).append(i)
            assert parents;self.pools[size]=parents

    def __len__(self):return 380

    def __iter__(self):
        indices=list(self.full)
        for size,pools in self.pools.items():
            parents=sorted(pools);count=190//len(self.pools)
            # Exactly 50/50 uniform versus weighted across all190 tile draws.
            for j in range(count):
                parent=parents[int(torch.randint(len(parents),(1,),generator=self.generator))];pool=pools[parent]
                weighted=(j+(0 if size==1920 else 1))%2==0
                if weighted:
                    weights=torch.tensor([self.rows[i]['weight'] for i in pool],dtype=torch.double)
                    choice=int(torch.multinomial(weights,1,generator=self.generator))
                else:choice=int(torch.randint(len(pool),(1,),generator=self.generator))
                indices.append(pool[choice])
        order=torch.randperm(380,generator=self.generator).tolist()
        return iter([indices[i] for i in order])


class VirtualDataset(YOLODataset):
    def __init__(self,rows,*args,**kwargs):
        self.rows=rows
        assert kwargs.get('cache',False) is False,'Virtual dataset never creates a pixel cache'
        super().__init__(*args,**kwargs)
        hyp=kwargs['hyp']
        # Avoid even zero-strength RandomPerspective: its box-candidate filter drops tiny visible targets.
        self.tile_transforms=Compose([LetterBox(new_shape=(self.imgsz,self.imgsz),scaleup=True),
            RandomHSV(hgain=hyp.hsv_h,sgain=hyp.hsv_s,vgain=hyp.hsv_v),RandomFlip(p=hyp.fliplr,direction='horizontal'),
            Format(bbox_format='xywh',normalize=True,batch_idx=True,bgr=hyp.bgr)])

    def get_img_files(self,img_path):
        # Names are metadata only: no file is written and no npy/label cache is consulted.
        return [str(REPORT/'virtual_names'/f"{r['id']}.jpg") for r in self.rows]

    def get_labels(self):
        out=[]
        for i,r in enumerate(self.rows):
            x,y,xx,yy=r['window'];w,h=xx-x,yy-y
            boxes=[];classes=[]
            for a in r['annotations']:
                x1,y1,x2,y2=a['tile_box'];boxes.append([(x1+x2)/2/w,(y1+y2)/2/h,(x2-x1)/w,(y2-y1)/h]);classes.append([a['class_id']])
            out.append(dict(im_file=self.im_files[i],shape=(h,w),cls=np.array(classes,dtype=np.float32).reshape(-1,1),
                bboxes=np.array(boxes,dtype=np.float32).reshape(-1,4),segments=[],keypoints=None,normalized=True,bbox_format='xywh'))
        return out

    def load_image(self,i,rect_mode=True,resize_short=False):
        r=self.rows[i];image=read_bgr(r['source']);x,y,xx,yy=r['window'];crop=image[y:yy,x:xx]
        h,w=crop.shape[:2];assert (w,h)==(xx-x,yy-y)
        ratio=self.imgsz/max(h,w)
        resized=cv2.resize(crop,(min(math.ceil(w*ratio),self.imgsz),min(math.ceil(h*ratio),self.imgsz)),interpolation=cv2.INTER_LINEAR) if ratio!=1 else crop.copy()
        return resized,(h,w),resized.shape[:2]

    def __getitem__(self,index):
        transforms=self.tile_transforms if self.rows[index]['kind']=='tile' else self.transforms
        return transforms(self.get_image_and_label(index))
