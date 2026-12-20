"""D3 adapter: official RF-DETR Small (roboflow/rf-detr, PyPI rfdetr==1.12.0).

Run with the isolated interpreter .cache/skin_multicondition_v1/envs/rfdetr/Scripts/python.exe.
Uses the package's own builders (build_model_from_config, load_pretrain_weights, build_criterion_from_config,
get_param_dict) inside the shared harness; the Lightning trainer and its data pipeline are not used.
"""
import math
from importlib.metadata import version

import torch
import torch.nn.functional as F

from ..common import ROOT

WEIGHTS=ROOT/'models/skin_multicondition_v1/pretrained/rf-detr-small.pth'
WEIGHTS_URL='https://repo.roboflow.com/rfdetr/small_coco/checkpoint_best_regular.pth'
MEAN=torch.tensor([0.485,0.456,0.406]).view(3,1,1)
STD=torch.tensor([0.229,0.224,0.225]).view(3,1,1)


def _official_get_param_dict():
    """Load the unmodified rfdetr/training/param_groups.py by path.

    Importing it as rfdetr.training.param_groups would execute rfdetr/training/__init__.py, which pulls the
    Lightning trainer stack (pytorch_lightning, torchmetrics, faster_coco_eval, ...). param_groups.py itself only
    imports rfdetr.config, rfdetr.models.backbone and the logger.
    """
    import importlib.util
    from pathlib import Path
    import rfdetr
    path=Path(rfdetr.__file__).parent/'training/param_groups.py'
    spec=importlib.util.spec_from_file_location('rfdetr_param_groups_official_standalone',path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.get_param_dict


class RfdetrSmallAdapter:
    name='rfdetr_s'
    family='RF-DETR Small (rfdetr.RFDETRSmallConfig)'
    uses_ema=True

    def __init__(self, recipe):
        self.recipe=recipe
        self.ema_args=dict(decay=recipe['ema_decay'],warmups=recipe['ema_tau'])
        self.clip_grad_norm=recipe['clip_grad_norm']
        self.last_input_shape=None
        self.load_report=None

    def configs(self):
        from rfdetr.config import RFDETRSmallConfig, TrainConfig
        r=self.recipe
        mc=RFDETRSmallConfig(num_classes=8,resolution=1280,positional_encoding_size=80,num_queries=300,num_select=500,
                             pretrain_weights=str(WEIGHTS),device='cuda' if torch.cuda.is_available() else 'cpu')
        tc=TrainConfig(dataset_dir=str(ROOT),output_dir=str(ROOT/'.cache/skin_multicondition_v1/rfdetr_unused_output'),
                       lr=r['lr'],lr_encoder=r['lr_encoder'],weight_decay=r['weight_decay'],
                       lr_vit_layer_decay=r['lr_vit_layer_decay'],lr_component_decay=r['lr_component_decay'],
                       drop_path=r['drop_path'],clip_max_norm=r['clip_grad_norm'],use_ema=False,tensorboard=False)
        return mc,tc

    def build(self, pretrained=True):
        from rfdetr.models import build_model_from_config, build_criterion_from_config, load_pretrain_weights
        mc,tc=self.configs()
        model=build_model_from_config(mc,tc)
        if pretrained:
            before={k:v.detach().clone() for k,v in model.state_dict().items()}
            names=load_pretrain_weights(model,mc,trust=False)
            after=model.state_dict()
            changed=[k for k in after if k in before and (before[k].shape!=after[k].shape or not torch.equal(before[k],after[k]))]
            self.load_report=dict(loader='rfdetr.models.load_pretrain_weights(trust=False)',tensors=len(after),
                                  tensors_changed_by_load=len(changed),unchanged=sorted(k for k in after if k not in changed)[:50],
                                  checkpoint_class_names=list(names)[:10] if names else names)
        self.criterion,self.postprocess=build_criterion_from_config(mc,tc)
        self.mc,self.tc=mc,tc
        return model

    def set_train_mode(self, model):
        self.criterion.train()

    def optimizer(self, model, lr):
        from rfdetr._namespace import _namespace_from_configs
        from rfdetr.models import MODEL_DEFAULTS
        get_param_dict=_official_get_param_dict()
        if not math.isclose(lr,self.recipe['lr']):
            raise ValueError('lr must come from the recipe (recipe B scales lr and lr_encoder together)')
        groups=get_param_dict(_namespace_from_configs(self.mc,self.tc,MODEL_DEFAULTS),model)
        return torch.optim.AdamW(groups,lr=lr,weight_decay=self.recipe['weight_decay'])

    def lr_lambda(self, step, steps_per_epoch, epochs):
        return 1.0

    def _samples(self, x):
        from rfdetr.utilities.tensors import NestedTensor
        x=(x-MEAN.to(x.device))/STD.to(x.device)
        return NestedTensor(x,torch.zeros(x.shape[0],*x.shape[-2:],dtype=torch.bool,device=x.device))

    def losses(self, model, images, targets):
        import torchvision
        x=torch.stack(images)
        h,w=x.shape[-2:]
        scale=torch.tensor([w,h,w,h],dtype=torch.float32,device=x.device)
        tg=[dict(boxes=torchvision.ops.box_convert(t['boxes'],'xyxy','cxcywh')/scale,labels=t['labels']) for t in targets]
        outputs=model(self._samples(x),tg)
        loss_dict=self.criterion(outputs,tg)
        wd=self.criterion.weight_dict
        return {k:loss_dict[k]*wd[k] for k in loss_dict if k in wd}

    def predict(self, model, image):
        h,w=image.shape[-2:]
        H,W=math.ceil(h/32)*32,math.ceil(w/32)*32
        x=F.pad(image,(0,W-w,0,H-h),value=114/255)[None]
        self.last_input_shape=list(x.shape)
        out=model(self._samples(x))
        # Logit index 8 (num_classes+1 convention) is never a target; drop it before top-k.
        out=dict(pred_logits=out['pred_logits'][...,:8],pred_boxes=out['pred_boxes'])
        res=self.postprocess(out,torch.tensor([[H,W]],device=x.device))[0]
        labels=res['labels']
        if len(labels) and (labels.min()<0 or labels.max()>7):
            raise ValueError('RF-DETR label outside canonical 0..7')
        return res['boxes'].float().cpu().numpy(),res['scores'].float().cpu().tolist(),labels.cpu().tolist()

    def provenance(self):
        return dict(framework='rfdetr',rfdetr=version('rfdetr'),transformers=version('transformers'),
                    config='RFDETRSmallConfig(num_classes=8, resolution=1280, positional_encoding_size=80, num_queries=300, num_select=500)',
                    weights=str(WEIGHTS.relative_to(ROOT)),url=WEIGHTS_URL,weights_md5='fb37061c1af7bace359c91b723a8d5c1',
                    weights_sha256='d81979a9213a2109345158ce9232668df4c1ae52e9b8db3f2ec0a8cbad959b33',
                    pretraining='RF-DETR Small COCO checkpoint; DINOv2 backbone (upstream pretraining incl. Objects365 per RF-DETR authors, not re-verified)',
                    load_report=self.load_report,postprocess='sigmoid top-500 over 300 queries x 8 classes, no NMS',
                    environment='.cache/skin_multicondition_v1/envs/rfdetr')
