"""D5 adapter: author DSDH (Decoupled Sequential Detection Head) on its vendored Detectron2 0.6, bbox only.

Run with .cache/skin_multicondition_v1/envs/dsdh/Scripts/python.exe. The author's files are not modified;
compatibility shims and two documented patches are applied at import time (see dsdh.yaml adapter_patches).
"""
import math
import pickle
import sys
import types

import torch

from ..common import ROOT

REPO=ROOT/'.cache/skin_multicondition_v1/third_party/Decoupled-Sequential-Detection-Head'
CODE=REPO/'Code'
REPO_COMMIT='8f189bba3e72594bed724669af3fea556faeda78'
CFG_FILE=CODE/'configs/COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml'
WEIGHTS=ROOT/'models/skin_multicondition_v1/pretrained/MSRA_R-50.pkl'
WEIGHTS_URL='https://dl.fbaipublicfiles.com/detectron2/ImageNetPretrained/MSRA/R-50.pkl'
WEIGHTS_SHA256='98f5aabca9d6bcc5d61d0517987356d710a8404e7ffe242caf1d8f343357b448'
_D2=None


class _CStub(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith('__'):
            raise AttributeError(name)
        raise RuntimeError(f'detectron2._C.{name} is not compiled (no CUDA toolkit); this op is not part of the bbox R50-FPN path')


def chunked_pairwise_iou(boxes1, boxes2, chunk=16):
    """Bit-identical to detectron2.structures.pairwise_iou; materializes [chunk,M,2] instead of [N,M,2]."""
    a,b=boxes1.tensor,boxes2.tensor
    area1,area2=boxes1.area(),boxes2.area()
    out=torch.empty((a.shape[0],b.shape[0]),dtype=area2.dtype,device=b.device)
    for s in range(0,a.shape[0],chunk):
        wh=torch.min(a[s:s+chunk,None,2:],b[:,2:])-torch.max(a[s:s+chunk,None,:2],b[:,:2])
        wh.clamp_(min=0)
        inter=wh.prod(dim=2)
        out[s:s+chunk]=torch.where(inter>0,inter/(area1[s:s+chunk,None]+area2-inter),
                                   torch.zeros(1,dtype=inter.dtype,device=inter.device))
    return out


class LazyIoU:
    """Stands in for the [GT, anchors] IoU matrix in RPN.label_and_sample_anchors (D026)."""
    def __init__(self, gt, anchors):
        self.gt,self.anchors=gt,anchors


class StreamingMatcher:
    """Exact detectron2 Matcher over anchor chunks; never materializes the full [GT, anchors] matrix.

    Same IoU values (per-element formula), same first-index max over GT per anchor, same thresholds/labels,
    same low-quality rule (every anchor tying a GT's best IoU, including the IoU==0 quirk).
    """
    def __init__(self, matcher, chunk=131072):
        self.matcher,self.chunk=matcher,chunk

    def __call__(self, lazy):
        mt=self.matcher
        gt,anchors=lazy.gt,lazy.anchors
        n=len(anchors)
        if len(gt)==0 or n==0:
            dev=anchors.tensor.device
            return (torch.zeros(n,dtype=torch.int64,device=dev),torch.full((n,),mt.labels[0],dtype=torch.int8,device=dev))
        B=type(anchors)
        vals,idx,best=[],[],None
        for s in range(0,n,self.chunk):
            q=chunked_pairwise_iou(gt,B(anchors.tensor[s:s+self.chunk]))
            if not bool((q>=0).all()):
                raise AssertionError('IoU must be >= 0')
            v,i=q.max(dim=0)
            vals.append(v); idx.append(i)
            b=q.max(dim=1).values
            best=b if best is None else torch.maximum(best,b)
        matched_vals,matches=torch.cat(vals),torch.cat(idx)
        labels=matches.new_full(matches.size(),1,dtype=torch.int8)
        for l,low,high in zip(mt.labels,mt.thresholds[:-1],mt.thresholds[1:]):
            labels[(matched_vals>=low)&(matched_vals<high)]=l
        if mt.allow_low_quality_matches:
            for s in range(0,n,self.chunk):
                q=chunked_pairwise_iou(gt,B(anchors.tensor[s:s+self.chunk]))
                hit=(q==best[:,None]).any(dim=0).nonzero().flatten()
                labels[s+hit]=1
        return matches,labels


def import_detectron2():
    """Import the author's Detectron2 with shims; idempotent."""
    global _D2
    if _D2 is not None:
        return _D2
    import PIL.Image
    if not hasattr(PIL.Image,'LINEAR'):
        PIL.Image.LINEAR=PIL.Image.BILINEAR
    sys.modules.setdefault('detectron2._C',_CStub('detectron2._C'))
    if str(CODE) not in sys.path:
        sys.path.insert(0,str(CODE))
    import detectron2
    if not detectron2.__file__.startswith(str(CODE)):
        raise RuntimeError(f'wrong detectron2 imported: {detectron2.__file__}')
    from detectron2.config import get_cfg
    from detectron2.modeling import build_model
    from detectron2.modeling.roi_heads.roi_heads import My_StandardROIHeads
    from detectron2.modeling.proposal_generator import rpn
    from detectron2.structures import Boxes, Instances
    from detectron2.utils.events import EventStorage
    from detectron2.checkpoint import DetectionCheckpointer
    from detectron2.solver import build_optimizer

    def aligned_proposals(self, boxes, image_sizes):
        # Patch: no empty-box filtering during training, identical to the author's inference branch,
        # so the offset (reg) and scale (ext) branch deltas stay row-aligned for torch.stack.
        proposals=[]
        for b,size in zip(boxes,image_sizes):
            bb=Boxes(b.detach())
            bb.clip(size)
            p=Instances(size)
            p.proposal_boxes=bb
            proposals.append(p)
        return proposals
    My_StandardROIHeads._create_proposals_from_boxes=aligned_proposals
    # D026: label_and_sample_anchors calls pairwise_iou(gt, anchors) then self.anchor_matcher(matrix);
    # pass a lazy handle and match in anchor chunks (the model's anchor_matcher is wrapped in build()).
    rpn.pairwise_iou=LazyIoU
    _D2=types.SimpleNamespace(detectron2=detectron2,get_cfg=get_cfg,build_model=build_model,Boxes=Boxes,
                              Instances=Instances,EventStorage=EventStorage,DetectionCheckpointer=DetectionCheckpointer,
                              build_optimizer=build_optimizer,My_StandardROIHeads=My_StandardROIHeads,rpn=rpn)
    return _D2


class _SafeUnpickler(pickle.Unpickler):
    """Only numpy arrays/scalars and plain containers; refuses any other global."""
    ALLOWED={('numpy.core.multiarray','_reconstruct'),('numpy._core.multiarray','_reconstruct'),
             ('numpy','ndarray'),('numpy','dtype'),('numpy.core.multiarray','scalar'),
             ('numpy._core.multiarray','scalar'),('collections','OrderedDict')}

    def find_class(self, module, name):
        if (module,name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f'blocked global {module}.{name}')
        return super().find_class(module,name)


def safe_load_c2_pkl(path):
    with open(path,'rb') as f:
        data=_SafeUnpickler(f,encoding='latin1').load()
    if 'blobs' in data:
        data=data['blobs']
    data={k:v for k,v in data.items() if not k.endswith('_momentum')}
    return {'model':data,'__author__':'Caffe2','matching_heuristics':True}


class DsdhAdapter:
    name='dsdh'
    family='DSDH (author Detectron2 My_StandardROIHeads, R50-FPN)'
    uses_ema=False
    ema_args={}

    def __init__(self, recipe):
        self.recipe=recipe
        self.clip_grad_norm=recipe.get('clip_grad_norm')
        self.last_input_shape=None
        self.load_report=None

    def make_cfg(self, lr=None):
        d2=import_detectron2()
        cfg=d2.get_cfg()
        cfg.merge_from_file(str(CFG_FILE))
        # Author Training.py settings (bbox only)
        cfg.MODEL.MASK_ON=False
        cfg.MODEL.BACKBONE.FREEZE_AT=1
        cfg.MODEL.ANCHOR_GENERATOR.SIZES=[[32,64,128,256,512]]
        cfg.MODEL.ROI_HEADS.NAME='My_StandardROIHeads'
        cfg.MODEL.ROI_BOX_HEAD.CLS_AGNOSTIC_BBOX_REG=True
        cfg.MODEL.ROI_BOX_HEAD.NAME_reg='FastRCNNConvFCHead_reg'
        cfg.MODEL.ROI_BOX_HEAD.NUM_CONV_reg=0
        cfg.MODEL.ROI_BOX_HEAD.CONV_DIM_reg=256
        cfg.MODEL.ROI_BOX_HEAD.NUM_FC_reg=2
        cfg.MODEL.ROI_BOX_HEAD.FC_DIM_reg=1024
        cfg.MODEL.ROI_BOX_HEAD.NORM_reg=''
        cfg.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE=256
        # Protocol: 8 classes, dense cap 500, score floor .001 (author code expects a list)
        cfg.MODEL.ROI_HEADS.NUM_CLASSES=8
        cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST=[0.001]
        cfg.MODEL.ROI_HEADS.NMS_THRESH_TEST=0.5
        cfg.TEST.DETECTIONS_PER_IMAGE=500
        cfg.MODEL.RPN.POST_NMS_TOPK_TEST=1000
        cfg.MODEL.WEIGHTS=''
        cfg.MODEL.DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
        cfg.SOLVER.BASE_LR=lr if lr is not None else self.recipe['lr']
        cfg.SOLVER.MOMENTUM=self.recipe['momentum']
        cfg.SOLVER.WEIGHT_DECAY=self.recipe['weight_decay']
        cfg.SOLVER.WEIGHT_DECAY_NORM=0.0
        cfg.SOLVER.BIAS_LR_FACTOR=1.0
        cfg.SOLVER.CLIP_GRADIENTS.ENABLED=False  # harness applies clipping if the recipe asks
        return cfg

    def build(self, pretrained=True):
        d2=import_detectron2()
        cfg=self.make_cfg()
        model=d2.build_model(cfg)
        if not isinstance(model.proposal_generator.anchor_matcher,StreamingMatcher):
            model.proposal_generator.anchor_matcher=StreamingMatcher(model.proposal_generator.anchor_matcher)
        if pretrained:
            ck=d2.DetectionCheckpointer(model)
            incompatible=ck._load_model(safe_load_c2_pkl(WEIGHTS))
            missing=sorted(incompatible.missing_keys) if incompatible is not None else None
            self.load_report=dict(loader='safe restricted unpickler -> DetectionCheckpointer._load_model (c2 name heuristics)',
                                  missing_keys=len(missing) if missing is not None else None,
                                  missing_backbone_keys=[k for k in (missing or []) if k.startswith('backbone.bottom_up')],
                                  unexpected_keys=len(incompatible.unexpected_keys) if incompatible is not None else None)
            if self.load_report['missing_backbone_keys']:
                raise ValueError(f"ImageNet backbone not fully loaded: {self.load_report['missing_backbone_keys'][:5]}")
        return model

    def set_train_mode(self, model):
        return  # FrozenBN backbone (detectron2 default for MSRA weights)

    def optimizer(self, model, lr):
        d2=import_detectron2()
        return d2.build_optimizer(self.make_cfg(lr),model)

    def lr_lambda(self, step, steps_per_epoch, epochs):
        total=epochs*steps_per_epoch
        warm=max(1,round(self.recipe['warmup_fraction']*total))
        f=self.recipe['warmup_factor']
        warm_factor=f+(1-f)*step/warm if step<warm else 1.0
        decays=sum(step>=round(x*total) for x in self.recipe['decay_fractions'])
        return warm_factor*self.recipe['gamma']**decays

    @staticmethod
    def _bgr255(x):
        return x[[2,1,0]]*255.0

    def losses(self, model, images, targets):
        d2=import_detectron2()
        batch=[]
        for x,t in zip(images,targets):
            h,w=x.shape[-2:]
            inst=d2.Instances((h,w))
            inst.gt_boxes=d2.Boxes(t['boxes'])
            inst.gt_classes=t['labels']
            batch.append(dict(image=self._bgr255(x),instances=inst,height=h,width=w))
        with d2.EventStorage(0):
            return model(batch)

    def predict(self, model, image):
        h,w=image.shape[-2:]
        self.last_input_shape=[1,3,math.ceil(h/32)*32,math.ceil(w/32)*32]
        inst=model([dict(image=self._bgr255(image),height=h,width=w)])[0]['instances']
        labels=inst.pred_classes
        if len(labels) and (labels.min()<0 or labels.max()>7):
            raise ValueError('DSDH label outside canonical 0..7')
        if len(labels)>500:
            raise ValueError('detections exceed cap 500')
        return inst.pred_boxes.tensor.float().cpu().numpy(),inst.scores.float().cpu().tolist(),labels.cpu().tolist()

    def provenance(self):
        d2=import_detectron2()
        return dict(framework='author vendored detectron2',detectron2_version=d2.detectron2.__version__,repo_commit=REPO_COMMIT,
                    config=str(CFG_FILE.relative_to(ROOT)),weights=str(WEIGHTS.relative_to(ROOT)),url=WEIGHTS_URL,
                    weights_sha256=WEIGHTS_SHA256,pretraining='ImageNet-1K MSRA ResNet-50 (backbone only); detection heads from scratch',
                    supervision='bbox only (MASK_ON False)',load_report=self.load_report,
                    patches=['aligned stage-two proposals in training','chunked rpn.pairwise_iou','detectron2._C stub','PIL Image.LINEAR alias'])
