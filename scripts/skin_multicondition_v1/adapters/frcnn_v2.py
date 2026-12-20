"""D4 adapter: torchvision fasterrcnn_resnet50_fpn_v2 (NOT the v1 model of earlier experiments).

Labels: torchvision 0=background, 1..8 = canonical 0..7 (labels.yaml canonical_to_torchvision).
Input: caller passes the long-side-1280 image; min_size=max_size=1280 makes the internal
GeneralizedRCNNTransform scale exactly 1.0 for every train canvas (1280^2) and val image
(long side 1280), so internal resize is identity and only /32 padding is added.
Detection limits (architecture-native, recorded): RPN pre/post NMS train 2000/2000, test 1000/1000;
per-class box NMS 0.5 (native two-stage behavior, not an extra NMS); score floor 0.001; cap 500.
"""
import math

import torch
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2, FasterRCNN_ResNet50_FPN_V2_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops.boxes import box_area, _upcast


def chunked_box_iou(boxes1, boxes2, chunk=16):
    """Bit-identical to torchvision.ops.box_iou (xyxy) but materializes [chunk,M,2] instead of [N,M,2].

    D020: RPN anchor matching on dense images (344 GT x ~409k anchors at 1280^2) made torchvision's
    full intermediates the training memory peak. Only memory changes, not the matching.
    """
    area1,area2=box_area(boxes1),box_area(boxes2)
    out=torch.empty((boxes1.shape[0],boxes2.shape[0]),dtype=area2.dtype,device=boxes2.device)
    for s in range(0,boxes1.shape[0],chunk):
        b=boxes1[s:s+chunk]
        lt=torch.max(b[:,None,:2],boxes2[None,:,:2])
        rb=torch.min(b[:,None,2:],boxes2[None,:,2:])
        wh=_upcast(rb-lt).clamp(min=0)
        inter=wh[...,0]*wh[...,1]
        out[s:s+chunk]=inter/(area1[s:s+chunk,None]+area2[None,:]-inter)
    return out

DETECTION_SETTINGS=dict(min_size=1280,max_size=1280,box_detections_per_img=500,box_score_thresh=0.001,
                        box_nms_thresh=0.5,rpn_pre_nms_top_n_train=2000,rpn_post_nms_top_n_train=2000,
                        rpn_pre_nms_top_n_test=1000,rpn_post_nms_top_n_test=1000,
                        rpn_batch_size_per_image=256,box_batch_size_per_image=512)


class FrcnnV2Adapter:
    name='frcnn_v2'
    family='torchvision.models.detection.fasterrcnn_resnet50_fpn_v2'
    uses_ema=False          # torchvision detection reference recipe has no EMA
    ema_args={}

    def __init__(self, recipe):
        self.recipe=recipe
        # D018: pilot _01 diverged to NaN without clipping; project FRCNN recipes on this data clip at 10.
        self.clip_grad_norm=recipe.get('clip_grad_norm')
        self.last_input_shape=None

    def build(self, pretrained=True):
        weights=FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1 if pretrained else None
        model=fasterrcnn_resnet50_fpn_v2(weights=weights,weights_backbone=None,trainable_backbone_layers=3,
                                         **DETECTION_SETTINGS)
        if not pretrained:
            # Same frozen-layer pattern as the pretrained path, so resume rebuilds an identical graph.
            for name,p in model.backbone.body.named_parameters():
                if not name.startswith(('layer2','layer3','layer4')):
                    p.requires_grad_(False)
        in_features=model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor=FastRCNNPredictor(in_features,9)
        model.rpn.box_similarity=chunked_box_iou  # D020 memory-only change
        return model

    def set_train_mode(self, model):
        # Micro-batch 2: keep pretrained backbone BN running statistics (FrozenBN practice of v1 /
        # Detectron2). FPN, RPN and RoI-head BN keep training mode. Affine BN params still learn
        # in trainable stages.
        for m in model.backbone.body.modules():
            if isinstance(m,torch.nn.BatchNorm2d):
                m.eval()

    def optimizer(self, model, lr):
        norm,other=[],[]
        for n,p in model.named_parameters():
            if p.requires_grad:
                (norm if p.ndim<=1 else other).append(p)
        return torch.optim.SGD([dict(params=other,weight_decay=self.recipe['weight_decay']),
                                dict(params=norm,weight_decay=0.)],lr=lr,momentum=self.recipe['momentum'])

    def lr_lambda(self, step, steps_per_epoch, epochs):
        warm=self.recipe['warmup_epochs']*steps_per_epoch
        if step<warm:
            f=self.recipe['warmup_factor']
            return f+(1-f)*step/warm
        total=max(1,epochs*steps_per_epoch-warm)
        progress=min(1.,(step-warm)/total)
        final=self.recipe['final_lr_fraction']
        return final+(1-final)*0.5*(1+math.cos(math.pi*progress))

    def losses(self, model, images, targets):
        tv=[dict(boxes=t['boxes'],labels=t['labels']+1) for t in targets]
        return model(images,tv)

    def predict(self, model, image):
        h,w=image.shape[-2:]
        self.last_input_shape=[1,3,math.ceil(h/32)*32,math.ceil(w/32)*32]
        out=model([image])[0]
        labels=out['labels']
        if len(labels) and (labels.min()<1 or labels.max()>8):
            raise ValueError('torchvision label outside 1..8 (background must never be emitted)')
        if len(labels)>500:
            raise ValueError('detections exceed cap 500')
        return out['boxes'].float().cpu().numpy(),out['scores'].float().cpu().tolist(),(labels-1).cpu().tolist()

    def provenance(self):
        w=FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
        return dict(framework='torchvision',torchvision=torchvision.__version__,builder='fasterrcnn_resnet50_fpn_v2',
                    weights='FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1',url=w.url,recipe_url=w.meta['recipe'],
                    pretraining='COCO detection (backbone ImageNet-1K per torchvision v2 recipe)',
                    coco_box_map=w.meta['_metrics']['COCO-val2017']['box_map'],num_params_coco=w.meta['num_params'],
                    head_replaced='FastRCNNPredictor(1024, 9): background + 8 canonical',
                    detection_settings=DETECTION_SETTINGS,
                    backbone_bn='backbone.body BatchNorm2d kept in eval mode during training (micro-batch 2)',
                    trainable_backbone_layers=3)
