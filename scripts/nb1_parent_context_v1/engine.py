"""NB1 training state: COCO -> 8-class init, native E2ELoss, AdamW grouping, 60-epoch linear LR, AMP window retry, EMA per optimizer step."""
import copy
import random
import numpy as np
import torch
from ultralytics.cfg import get_cfg
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.torch_utils import ModelEMA
from .common import *

LR0 = 2e-4
LRF = .01
WD = 5e-4


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all())


def restore_rng(r):
    random.setstate(r['python'])
    np.random.set_state(r['numpy'])
    torch.set_rng_state(r['torch'].cpu())
    torch.cuda.set_rng_state_all([x.cpu() for x in r['cuda']])


def pure(model):
    out = copy.deepcopy(model).cpu().float()
    if hasattr(out, 'criterion'):
        delattr(out, 'criterion')
    for m in out.modules():
        assert not m._forward_hooks and not m._forward_pre_hooks
    return out


def train_args():
    return get_cfg(overrides=dict(epochs=EPOCHS, batch=MICRO, nbs=8, imgsz=1280, lr0=LR0, lrf=LRF, weight_decay=WD, momentum=.9, optimizer='AdamW', warmup_epochs=0., warmup_bias_lr=0.,
                                  mosaic=0., mixup=0., copy_paste=0., degrees=0., translate=.05, scale=.2, shear=0., perspective=0., flipud=0., fliplr=.5,
                                  hsv_h=.015, hsv_s=.3, hsv_v=.2, seed=SEED, deterministic=True, amp=True, close_mosaic=0, max_det=2000))


def build_model(device='cuda'):
    """Standard local pretrained path: DetectionModel(ckpt yaml, nc=8) then native .load(). Returns model and transfer report."""
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    ck = torch.load(PRETRAINED, map_location='cpu', weights_only=False)
    src = (ck.get('ema') or ck['model']).float()
    cfg = copy.deepcopy(src.yaml)
    model = DetectionModel(cfg, nc=8, verbose=False)
    tgt = model.state_dict()
    csd = src.state_dict()
    model.load(ck, verbose=False)
    after = model.state_dict()
    transferred = [k for k in tgt if k in csd and csd[k].shape == tgt[k].shape]
    shape_mismatch = [k for k in tgt if k in csd and csd[k].shape != tgt[k].shape]
    missing = [k for k in tgt if k not in csd]
    unexpected = [k for k in csd if k not in tgt]
    equal = all(torch.equal(after[k].float(), csd[k].float()) for k in transferred)
    model.names = dict(enumerate(LABELS))
    model.args = train_args()
    model.set_head_attr(max_det=2000)
    for p in model.parameters():
        p.requires_grad_(True)
    head = model.model[-1]
    report = dict(pretrained=str(PRETRAINED), pretrained_sha256=sha(PRETRAINED), source_nc=src.yaml['nc'], target_nc=head.nc, source_names=len(src.names),
                  transferred=len(transferred), total_target_tensors=len(tgt), shape_mismatch_reinitialized=shape_mismatch, missing_in_source=missing, unexpected_in_source=unexpected,
                  transferred_values_equal=equal, end2end=bool(model.end2end), head_type=type(head).__name__, has_one2one=hasattr(head, 'one2one_cv3'),
                  name_remap='target names were placeholders at load time => no COCO class row mapped by name or index', init_seed=SEED)
    return model.to(device).train(), report


def param_groups(model):
    decay, nodecay, bias = [], [], []
    names = dict(decay=[], nodecay=[], bias=[])
    for n, p in model.named_parameters():
        if n.endswith('.bias'):
            bias.append(p)
            names['bias'].append(n)
        elif p.ndim < 2:
            nodecay.append(p)
            names['nodecay'].append(n)
        else:
            decay.append(p)
            names['decay'].append(n)
    return [dict(params=decay, weight_decay=WD), dict(params=nodecay, weight_decay=0.), dict(params=bias, weight_decay=0.)], {k: len(v) for k, v in names.items()}


def lr_factor(e):
    return 1-e/(EPOCHS-1)*(1-LRF)


class Engine:
    def __init__(self, device='cuda'):
        self.model, self.init_report = build_model(device)
        self.criterion = self.model.init_criterion()
        groups, self.group_sizes = param_groups(self.model)
        self.optimizer = torch.optim.AdamW(groups, lr=LR0, betas=(.9, .999), eps=1e-8)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=lr_factor)
        self.scaler = torch.amp.GradScaler('cuda', init_scale=1024, growth_interval=1000000)
        self.ema = ModelEMA(self.model)
        self.steps = 0          # successful optimizer updates
        self.epoch = 0          # completed epochs
        self.retries = 0
        self.attempted_windows = 0
        self.consecutive = 0
        self.optimizer.zero_grad(set_to_none=True)

    def effective(self):
        return dict(groups=[dict(n=len(g['params']), lr=g['lr'], initial_lr=g.get('initial_lr'), weight_decay=g['weight_decay'], betas=g['betas'], eps=g['eps']) for g in self.optimizer.param_groups],
                    group_sizes=self.group_sizes, wd_scale=MICRO*ACCUM/8, scaler=dict(scale=self.scaler.get_scale(), growth_interval=self.scaler.get_growth_interval()),
                    criterion=dict(updates=self.criterion.updates, o2m=self.criterion.o2m, o2o=self.criterion.o2o, epochs=self.criterion.one2one.hyp.epochs),
                    hyp=dict(box=self.model.args.box, cls=self.model.args.cls, dfl=self.model.args.dfl), EMA=dict(decay_tau=getattr(self.ema, 'tau', None), updates=self.ema.updates))

    def window(self, batches):
        """One 8-input accumulation window (4 microbatches). Retries the whole window after an AMP skip. Returns telemetry."""
        assert len(batches) == ACCUM
        attempts = 0
        while True:
            attempts += 1
            self.attempted_windows += 1
            self.model.train()
            self.optimizer.zero_grad(set_to_none=True)
            losses, items, gts = [], [], 0
            for b in batches:
                with torch.autocast('cuda', dtype=torch.float16):
                    preds = self.model(b['img'])
                    loss, it = self.criterion(preds, b)
                    loss = loss.sum()
                if not torch.isfinite(loss):
                    raise FloatingPointError('TECHNICAL_FAILURE nonfinite loss')
                self.scaler.scale(loss).backward()
                losses.append(float(loss.detach()))
                items.append({k: float(v.detach().float().mean()) for k, v in it.items()} if isinstance(it, dict) else dict(zip(['box', 'cls', 'l1'], it.detach().float().cpu().tolist())))
                gts += len(b['cls'])
            self.scaler.unscale_(self.optimizer)
            norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 10.)
            before = self.scaler.get_scale()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            if self.scaler.get_scale() < before:
                self.retries += 1
                self.consecutive += 1
                if self.consecutive >= 5:
                    raise FloatingPointError('TECHNICAL_FAILURE 5 consecutive AMP retries')
                continue
            if not torch.isfinite(norm):
                raise FloatingPointError('TECHNICAL_FAILURE nonfinite gradient without scaler skip')
            self.consecutive = 0
            self.optimizer.zero_grad(set_to_none=True)
            self.steps += 1
            self.ema.update(self.model)
            comp = {k: float(np.mean([i[k] for i in items])) for k in items[0]}
            return dict(step=self.steps, attempts=attempts, loss_sum=sum(losses), loss_per_image=sum(losses)/(MICRO*ACCUM), preclip_grad_norm=float(norm), scale=self.scaler.get_scale(),
                        o2o_components=comp, GT=gts, lr=self.optimizer.param_groups[0]['lr'])

    def end_epoch(self):
        assert self.steps == (self.epoch+1)*95, (self.steps, self.epoch)
        self.criterion.update()
        self.scheduler.step()
        self.epoch += 1

    def save(self, path, position, extra=None):
        state = dict(model=pure(self.model), ema=pure(self.ema.ema), ema_updates=self.ema.updates, optimizer=self.optimizer.state_dict(), scheduler=self.scheduler.state_dict(),
                     scaler=self.scaler.state_dict(), criterion={k: getattr(self.criterion, k) for k in ['updates', 'o2m', 'o2o']}, rng=rng_state(), steps=self.steps, epoch=self.epoch,
                     position=position, retries=self.retries, attempted_windows=self.attempted_windows, protocol_sha256=sha(CN/'protocol.json'), order_sha256=sha(CN/'sample_order.jsonl'),
                     pretrained_sha256=PRETRAINED_SHA, train_args=vars(self.model.args), version=__import__('ultralytics').__version__, extra=extra or {})
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix('.tmp')
        torch.save(state, tmp)
        tmp.replace(path)

    def restore(self, path):
        ck = torch.load(path, map_location='cpu', weights_only=False)
        assert ck['protocol_sha256'] == sha(CN/'protocol.json') and ck['order_sha256'] == sha(CN/'sample_order.jsonl') and ck['pretrained_sha256'] == PRETRAINED_SHA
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


def export(model, path, epoch):
    """Native Ultralytics-loadable checkpoint (FP16 model, no optimizer)."""
    m = pure(model).half()
    torch.save(dict(model=m, ema=None, train_args=vars(model.args), epoch=epoch, version=__import__('ultralytics').__version__), path)
