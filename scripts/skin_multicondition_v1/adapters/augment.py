"""Common detector input profile and train augmentation for non-Ultralytics adapters.

Mirrors the locked YOLO recipe A as closely as practical (benchmark.yaml yolo_recipe_A):
- load: original image resized so the long side is 1280 (cv2.INTER_AREA, aspect kept);
- train: centered square letterbox 1280 (pad 114) -> random affine scale 1+-0.2,
  translate +-0.05, no rotation/shear/perspective -> HSV gains .015/.3/.2 -> fliplr 0.5;
  boxes filtered with the Ultralytics box_candidates rule (w,h>2 px, area ratio>0.1, aspect<100);
- val/predict: long side 1280, NO square letterbox; minimal bottom/right stride padding is left
  to the adapter. Mosaic/mixup/copy-paste are off as in the YOLO recipe.
Known difference: Ultralytics' random_perspective samples translation/scale with its own RNG call
order; distributions match, sample streams do not.
"""
import math

import cv2
import numpy as np

LONG_SIDE=1280
PAD_VALUE=114


def resize_long_side(image, long_side=LONG_SIDE):
    """Return resized image and per-axis scale (sx, sy) actually applied."""
    h,w=image.shape[:2]
    r=long_side/max(h,w)
    nw,nh=min(math.ceil(w*r),long_side),min(math.ceil(h*r),long_side)
    if (nw,nh)!=(w,h):
        image=cv2.resize(image,(nw,nh),interpolation=cv2.INTER_AREA if r<1 else cv2.INTER_LINEAR)
    return image,(nw/w,nh/h)


def scale_boxes(boxes, sx, sy):
    return np.asarray(boxes,np.float64).reshape(-1,4)*np.array([sx,sy,sx,sy])


def inverse_resize(boxes, sx, sy, original_size):
    """Model-input xyxy -> original pixels, clipped to the original image (W,H)."""
    if not (np.isfinite(sx) and np.isfinite(sy) and sx>0 and sy>0):
        raise ValueError('positive finite scales required')
    out=np.asarray(boxes,np.float64).reshape(-1,4)/np.array([sx,sy,sx,sy])
    w,h=original_size
    return np.clip(out,[0,0,0,0],[w,h,w,h])


def load_rgb(path):
    image=cv2.imread(str(path),cv2.IMREAD_COLOR)  # EXIF identity verified for every image at build time
    if image is None:
        raise ValueError(f'unreadable image {path}')
    return cv2.cvtColor(image,cv2.COLOR_BGR2RGB)


def letterbox_square(image, boxes, size=LONG_SIDE):
    h,w=image.shape[:2]
    if max(h,w)!=size:
        raise ValueError('image must already be long-side resized')
    top,left=(size-h)//2,(size-w)//2
    canvas=np.full((size,size,3),PAD_VALUE,np.uint8)
    canvas[top:top+h,left:left+w]=image
    return canvas,np.asarray(boxes,np.float64).reshape(-1,4)+np.array([left,top,left,top])


def box_candidates(before, after, wh_thr=2, ar_thr=100, area_thr=0.1, eps=1e-16):
    w1,h1=before[:,2]-before[:,0],before[:,3]-before[:,1]
    w2,h2=after[:,2]-after[:,0],after[:,3]-after[:,1]
    ar=np.maximum(w2/(h2+eps),h2/(w2+eps))
    return (w2>wh_thr)&(h2>wh_thr)&(w2*h2/(w1*h1+eps)>area_thr)&(ar<ar_thr)


def random_affine(image, boxes, rng, scale=0.2, translate=0.05):
    size=image.shape[0]
    s=rng.uniform(1-scale,1+scale)
    tx=rng.uniform(0.5-translate,0.5+translate)*size
    ty=rng.uniform(0.5-translate,0.5+translate)*size
    # Center -> scale -> translate (same composition as Ultralytics random_perspective, no R/S/P).
    M=np.array([[s,0,tx-s*size/2],[0,s,ty-s*size/2]],np.float64)
    out=cv2.warpAffine(image,M,(size,size),flags=cv2.INTER_LINEAR,borderValue=(PAD_VALUE,)*3)
    if len(boxes):
        b=boxes*s+np.array([M[0,2],M[1,2],M[0,2],M[1,2]])
        b=np.clip(b,0,size)
        keep=box_candidates(boxes*s,b)
        return out,b,keep
    return out,boxes,np.zeros(0,bool)


def augment_hsv(image, rng, hgain=0.015, sgain=0.3, vgain=0.2):
    r=rng.uniform(-1,1,3)*[hgain,sgain,vgain]+1
    hsv=cv2.cvtColor(image,cv2.COLOR_RGB2HSV)
    x=np.arange(256,dtype=r.dtype)
    lut_h=((x*r[0])%180).astype(np.uint8)
    lut_s=np.clip(x*r[1],0,255).astype(np.uint8)
    lut_v=np.clip(x*r[2],0,255).astype(np.uint8)
    h,s,v=cv2.split(hsv)
    hsv=cv2.merge((cv2.LUT(h,lut_h),cv2.LUT(s,lut_s),cv2.LUT(v,lut_v)))
    return cv2.cvtColor(hsv,cv2.COLOR_HSV2RGB)


def train_sample(image, boxes, classes, rng, size=LONG_SIDE, flip_p=0.5):
    """image: long-side-resized RGB uint8; boxes: xyxy in that image. Returns square sample."""
    classes=np.asarray(classes,np.int64)
    image,boxes=letterbox_square(image,boxes,size)
    image,boxes,keep=random_affine(image,boxes,rng)
    boxes,classes=boxes[keep],classes[keep]
    image=augment_hsv(image,rng)
    if rng.random()<flip_p:
        image=np.ascontiguousarray(image[:,::-1])
        if len(boxes):
            boxes=np.stack([size-boxes[:,2],boxes[:,1],size-boxes[:,0],boxes[:,3]],1)
    return image,boxes.reshape(-1,4),classes


class ImageCache:
    """In-RAM long-side-1280 cache (190 train images ~0.7 GB); originals stay read-only."""
    def __init__(self, coco, root, long_side=LONG_SIDE):
        self.items={}
        anns={}
        for a in coco['annotations']:
            anns.setdefault(a['image_id'],[]).append(a)
        for im in coco['images']:
            rgb=load_rgb(root/im['file_name'])
            if rgb.shape[:2]!=(im['height'],im['width']):
                raise ValueError(f"size mismatch image {im['id']}")
            small,(sx,sy)=resize_long_side(rgb,long_side)
            rows=anns.get(im['id'],[])
            boxes=np.array([[a['bbox'][0],a['bbox'][1],a['bbox'][0]+a['bbox'][2],a['bbox'][1]+a['bbox'][3]] for a in rows],np.float64).reshape(-1,4)
            classes=np.array([a['category_id']-1 for a in rows],np.int64)  # COCO 1..8 -> canonical 0..7
            self.items[im['id']]=dict(image=small,sx=sx,sy=sy,size=(im['width'],im['height']),
                                      boxes=scale_boxes(boxes,sx,sy),classes=classes)
        self.ids=[im['id'] for im in coco['images']]
