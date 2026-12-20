"""D2 adapter: official RT-DETRv2-S (lyuwenyu/RT-DETR rtdetrv2_pytorch, config rtdetrv2_r18vd_120e_coco.yml).

STATUS: written in stage B but NOT yet executed - running the cloned official code was blocked by the
session permission policy (decision D014). Do not cite results from this file until P08 pilot passes.

Model: RTDETR(PResNet-18vd, HybridEncoder, RTDETRTransformerv2) - v2 decoder, not RT-DETR v1 or RT-DETR-L.
Changes vs official COCO config (all recorded in the recipe file):
- num_classes 8; class-dependent heads re-initialized (enc_score_head, dec_score_head.*, denoising_class_embed)
- num_queries 300 -> 500 and postprocessor num_top_queries 500 (dense images: train max 345 GT);
  query selection is top-k from encoder memory, so the query count has no learned weights
- eval_spatial_size None (rectangular long-side-1280 validation; anchors/pos-embeddings computed per input)
- common augmentation profile instead of IoU-crop/zoom-out/multiscale 480-800
Postprocess (native): sigmoid focal scores, top-500 over (query, class) pairs, no NMS.
"""
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision

from ..common import ROOT

REPO=ROOT/'.cache/skin_multicondition_v1/third_party/RT-DETR'
CODE=REPO/'rtdetrv2_pytorch'
CONFIG=CODE/'configs/rtdetrv2/rtdetrv2_r18vd_120e_coco.yml'
WEIGHTS=ROOT/'models/skin_multicondition_v1/pretrained/rtdetrv2_r18vd_120e_coco_rerun_48.1.pth'
WEIGHTS_URL='https://github.com/lyuwenyu/storage/releases/download/v0.2/rtdetrv2_r18vd_120e_coco_rerun_48.1.pth'
REPO_COMMIT='df2a96c8c3a098567a1149bf0248da6efe6d495d'
CLASS_HEAD_PREFIXES=('decoder.enc_score_head','decoder.dec_score_head','decoder.denoising_class_embed')
FIXED_SIZE_BUFFERS=('decoder.anchors','decoder.valid_mask')


def _import_official():
    for p in (ROOT/'.cache/skin_multicondition_v1/rtdetrv2_python',CODE):
        if str(p) not in sys.path:
            sys.path.insert(0,str(p))
    try:
        import tensorboard  # noqa: F401
    except ImportError:
        # src/core imports SummaryWriter only for the official solver's logging, which we never use.
        # A stub avoids installing tensorboard+protobuf/grpc into the shared interpreter; it fails loudly if used.
        import types
        class SummaryWriter:
            def __init__(self,*a,**k):
                raise RuntimeError('tensorboard not installed; official solver logging is not used by this adapter')
        stub=types.ModuleType('torch.utils.tensorboard')
        stub.SummaryWriter=SummaryWriter
        sys.modules.setdefault('torch.utils.tensorboard',stub)
    from src.core import YAMLConfig
    return YAMLConfig


class RtdetrV2Adapter:
    name='rtdetrv2_s'
    family='RT-DETRv2-S (rtdetrv2_r18vd)'
    uses_ema=True
    clip_grad_norm=0.1

    def __init__(self, recipe):
        self.recipe=recipe
        self.ema_args=dict(decay=recipe['ema_decay'],warmups=recipe['ema_warmups'])
        self.last_input_shape=None
        self.load_report=None

    def build(self, pretrained=True):
        YAMLConfig=_import_official()
        # coco_detection.yml sets remap_mscoco_category: True (labels -> COCO category ids); must be off.
        cfg=YAMLConfig(str(CONFIG),num_classes=8,eval_spatial_size=None,remap_mscoco_category=False,PResNet={'pretrained':False},
                       RTDETRTransformerv2={'num_queries':500},RTDETRPostProcessor={'num_top_queries':500})
        model=cfg.model
        self.criterion=cfg.criterion
        self.postprocessor=cfg.postprocessor
        if pretrained:
            ck=torch.load(WEIGHTS,map_location='cpu',weights_only=True)
            sd=ck['ema']['module'] if 'ema' in ck else ck['model']
            own=model.state_dict()
            load={k:v for k,v in sd.items() if k in own and own[k].shape==v.shape}
            skipped=sorted(k for k in sd if k not in load)
            # anchors/valid_mask are non-learned buffers precomputed for a fixed 640x640 eval size;
            # with eval_spatial_size=None they are regenerated per input and are not registered.
            if any(not k.startswith(CLASS_HEAD_PREFIXES) and k not in FIXED_SIZE_BUFFERS for k in skipped):
                raise ValueError(f'unexpected non-class-head weights skipped: {skipped}')
            missing=sorted(k for k in own if k not in load)
            if any(not k.startswith(CLASS_HEAD_PREFIXES) for k in missing):
                raise ValueError(f'unexpected missing weights: {missing}')
            model.load_state_dict(load,strict=False)
            self.load_report=dict(source='ema.module' if 'ema' in ck else 'model',loaded=len(load),
                                  skipped_class_dependent=skipped,reinitialized=missing)
        self.model_ref=model
        return model

    def set_train_mode(self, model):
        self.criterion.train()

    def optimizer(self, model, lr):
        # r18 config replaces include/optimizer.yml param groups: only norm/bn weight_decay 0.
        norm,other=[],[]
        for n,p in model.named_parameters():
            if p.requires_grad:
                (norm if ('norm' in n or 'bn' in n) else other).append(p)
        return torch.optim.AdamW([dict(params=other),dict(params=norm,weight_decay=0.)],lr=lr,
                                 betas=tuple(self.recipe['betas']),weight_decay=self.recipe['weight_decay'])

    def lr_lambda(self, step, steps_per_epoch, epochs):
        warm=self.recipe['warmup_epochs']*steps_per_epoch
        return min(1.,(step+1)/warm) if warm else 1.

    def losses(self, model, images, targets):
        x=torch.stack(images)  # train canvases are all 1280x1280
        h,w=x.shape[-2:]
        scale=torch.tensor([w,h,w,h],dtype=torch.float32,device=x.device)
        tg=[dict(boxes=torchvision.ops.box_convert(t['boxes'],'xyxy','cxcywh')/scale,labels=t['labels']) for t in targets]
        outputs=model(x,targets=tg)
        with torch.autocast('cuda',enabled=False):
            outputs=_float(outputs)
            return self.criterion(outputs,tg)

    def predict(self, model, image):
        h,w=image.shape[-2:]
        H,W=math.ceil(h/32)*32,math.ceil(w/32)*32
        x=F.pad(image,(0,W-w,0,H-h),value=114/255)[None]
        self.last_input_shape=list(x.shape)
        out=model(x)
        res=self.postprocessor(out,torch.tensor([[W,H]],device=x.device,dtype=torch.float32))[0]
        labels=res['labels']
        if len(labels) and (labels.min()<0 or labels.max()>7):
            raise ValueError('RT-DETR label outside canonical 0..7')
        return res['boxes'].float().cpu().numpy(),res['scores'].float().cpu().tolist(),labels.cpu().tolist()

    def provenance(self):
        return dict(framework='lyuwenyu/RT-DETR rtdetrv2_pytorch',repo_commit=REPO_COMMIT,config=str(CONFIG.relative_to(ROOT)),
                    weights=str(WEIGHTS.relative_to(ROOT)),url=WEIGHTS_URL,
                    weights_sha256='2ace52184b620204004509b72752ac7bfe64aadaf7fc1d076b18df8ab5a5c77e',
                    pretraining='COCO (README RT-DETRv2-S row, AP 48.1); backbone ImageNet per upstream',
                    load_report=self.load_report,num_queries=500,num_top_queries=500,eval_spatial_size=None,
                    postprocess='sigmoid focal top-500 over query x class, no NMS',
                    deps='faster-coco-eval 1.6.7 in .cache/skin_multicondition_v1/rtdetrv2_python (--no-deps); demo venv unchanged')


def _float(x):
    if isinstance(x,torch.Tensor):
        # Index tensors (e.g. dn_meta.dn_positive_idx) must stay integer.
        return x.float() if x.is_floating_point() else x
    if isinstance(x,dict):
        return {k:_float(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):
        return type(x)(_float(v) for v in x)
    return x
