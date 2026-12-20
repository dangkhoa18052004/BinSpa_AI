"""Historical RF-DETR recipe, with fresh canonical classification heads.

The installed official loader truncates COCO logits when reducing class count.
Reset classification only using the model constructor's initialization, rather
than treating the first COCO rows as skin classes. Box heads/backbone stay COCO.
No changes to the installed package or historical adapter.
"""
import copy
import math
import torch
from scripts.skin_multicondition_v1.adapters.rfdetr import RfdetrSmallAdapter

class Adapter(RfdetrSmallAdapter):
    def __init__(self, recipe, seedvalue=2026):
        super().__init__(recipe)
        self.seedvalue = int(seedvalue)

    def build(self, pretrained=True):
        model = super().build(pretrained)
        if pretrained:
            torch.manual_seed(self.seedvalue)
            head = torch.nn.Linear(model.class_embed.in_features, 9)
            torch.nn.init.constant_(head.bias, -math.log(99))
            reset = []
            with torch.no_grad():
                for name, module in [('class_embed', model.class_embed)] + [
                    (f'transformer.enc_out_class_embed.{i}', m)
                    for i, m in enumerate(model.transformer.enc_out_class_embed)
                ]:
                    module.load_state_dict(head.state_dict())
                    reset.extend([name+'.weight', name+'.bias'])
            self.load_report.update(classification_reset=reset, canonical_targets=list(range(8)),
                unused_negative_logit=8, initialization=f'seed{self.seedvalue} Linear default weight + prior .01 bias; same initial head copied to 13 encoder groups',
                coco_class_semantics_transferred=False)
        return model
