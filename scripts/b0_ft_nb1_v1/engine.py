"""FT1 training state. The ONLY algorithmic change vs NB1: initial weights = full B0 state (strict, 708/708) instead of
COCO->8-class transfer. Optimizer/scheduler/scaler/criterion/EMA are new, exactly as NB1. window()/end_epoch() are NB1's code
(inherited unchanged). save()/restore() are re-implemented only to write FT1 paths/hashes."""
import copy
import random
import numpy as np
import torch
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.torch_utils import ModelEMA
from scripts.nb1_parent_context_v1 import engine as nb1e
from scripts.nb1_parent_context_v1.engine import param_groups, lr_factor, rng_state, restore_rng, pure, train_args, LR0
from .common import *


def b0_payload():
    ck = torch.load(B0, map_location='cpu', weights_only=False)
    key = 'ema' if ck.get('ema') is not None else 'model'
    return ck, key, ck[key]


def build_model(device='cuda'):
    """Same construction as NB1 (seed 2026, DetectionModel(pretrained yaml, nc=8)), then B0 state loaded strict=True."""
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    assert sha(B0) == B0_SHA
    pre = torch.load(PRETRAINED, map_location='cpu', weights_only=False)
    cfg = copy.deepcopy((pre.get('ema') or pre['model']).yaml)
    model = DetectionModel(cfg, nc=8, verbose=False)
    ck, key, src = b0_payload()
    ssd = src.state_dict()
    tgt_keys = list(model.state_dict())
    shape_ok = [k for k in tgt_keys if k in ssd and tuple(ssd[k].shape) == tuple(model.state_dict()[k].shape)]
    res = model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ssd.items()}, strict=True)
    after = model.state_dict()
    eq = {k: bool(torch.equal(after[k], ssd[k].float() if ssd[k].is_floating_point() else ssd[k])) for k in ssd}
    bn = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    model.names = dict(enumerate(LABELS))
    model.args = train_args()
    model.set_head_attr(max_det=2000)
    for p in model.parameters():
        p.requires_grad_(True)
    head, shead = model.model[-1], src.model[-1]
    report = dict(
        source=str(B0), source_sha256=B0_SHA, payload=key, payload_note='checkpoint "model" is None; "ema" holds the served weights' if ck.get('model') is None else '',
        source_dtype=str(next(src.parameters()).dtype), source_tensors=len(ssd), target_tensors=len(tgt_keys), key_order_equal=list(ssd) == tgt_keys,
        shape_match=len(shape_ok), strict_missing=list(res.missing_keys), strict_unexpected=list(res.unexpected_keys),
        exact_equal_after_cast=sum(eq.values()), not_equal=[k for k, v in eq.items() if not v], cast='FP16 source -> FP32 trainable (exact; FP16 values representable in FP32)',
        BN_layers=len(bn), BN_buffers_equal=all(eq[k] for k in ssd if k.endswith(('running_mean', 'running_var', 'num_batches_tracked'))),
        BN_num_batches_tracked_total=int(sum(int(m.num_batches_tracked) for m in bn)),
        heads=dict(type=type(head).__name__, has_one2one=hasattr(head, 'one2one_cv3'), nc=head.nc, reg_max=head.reg_max, stride=head.stride.tolist(), source_stride=shead.stride.tolist(),
                   one2one_tensors=sum(k.startswith('model.23.one2one') for k in ssd), one2many_cls_tensors=sum(k.startswith('model.23.cv3') for k in ssd),
                   reinitialized_head_tensors=[], end2end_model_attr=bool(model.end2end), source_end2end_attr=bool(getattr(src, 'end2end', False))),
        class_map=dict(model=model.names, source=src.names, equal=dict(model.names) == dict(src.names), coco_category='internal k = COCO category_id k+1'),
        yaml_equal_except_nc={k: v for k, v in cfg.items() if src.yaml.get(k) != v and k != 'nc'} == {},
        not_inherited_from_B0=['optimizer', 'scaler', 'updates', 'epoch', 'train_args (epochs/lr/data)', 'criterion state', 'EMA updates'],
        construction='seed 2026; DetectionModel(pretrained yaml, nc=8) as NB1; load_state_dict(B0 ema fp32, strict=True); names/args/max_det as NB1; all params trainable',
        init_seed=SEED)
    return model.to(device).train(), report


class FT1Engine(nb1e.Engine):
    def __init__(self, device='cuda'):
        self.model, self.init_report = build_model(device)
        self.criterion = self.model.init_criterion()
        groups, self.group_sizes = param_groups(self.model)
        self.optimizer = torch.optim.AdamW(groups, lr=LR0, betas=(.9, .999), eps=1e-8)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=lr_factor)
        self.scaler = torch.amp.GradScaler('cuda', init_scale=1024, growth_interval=1000000)
        self.ema = ModelEMA(self.model)
        self.steps = 0
        self.epoch = 0
        self.retries = 0
        self.attempted_windows = 0
        self.consecutive = 0
        self.optimizer.zero_grad(set_to_none=True)

    def save(self, path, position, extra=None):
        state = dict(model=pure(self.model), ema=pure(self.ema.ema), ema_updates=self.ema.updates, optimizer=self.optimizer.state_dict(), scheduler=self.scheduler.state_dict(),
                     scaler=self.scaler.state_dict(), criterion={k: getattr(self.criterion, k) for k in ['updates', 'o2m', 'o2o']}, rng=rng_state(), steps=self.steps, epoch=self.epoch,
                     position=position, retries=self.retries, attempted_windows=self.attempted_windows, protocol_sha256=sha(CF/'protocol.json'), order_sha256=sha(CF/'sample_order.jsonl'),
                     init_sha256=B0_SHA, train_args=vars(self.model.args), version=__import__('ultralytics').__version__, extra=extra or {})
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix('.tmp')
        torch.save(state, tmp)
        tmp.replace(path)

    def restore(self, path):
        ck = torch.load(path, map_location='cpu', weights_only=False)
        assert ck['protocol_sha256'] == sha(CF/'protocol.json') and ck['order_sha256'] == sha(CF/'sample_order.jsonl') and ck['init_sha256'] == B0_SHA
        self.model.load_state_dict(ck['model'].state_dict())
        self.ema.ema.load_state_dict(ck['ema'].state_dict())
        self.ema.updates = ck['ema_updates']
        self.optimizer.load_state_dict(ck['optimizer'])
        self.scheduler.load_state_dict(ck['scheduler'])
        self.scaler.load_state_dict(ck['scaler'])
        for k, v in ck['criterion'].items():
            setattr(self.criterion, k, v)
        self.steps, self.epoch, self.retries, self.attempted_windows = ck['steps'], ck['epoch'], ck['retries'], ck['attempted_windows']
        restore_rng(ck['rng'])
        self.optimizer.zero_grad(set_to_none=True)
        return ck['position'], ck['extra']


export = nb1e.export
