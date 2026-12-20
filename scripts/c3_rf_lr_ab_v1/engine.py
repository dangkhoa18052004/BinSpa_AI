"""Arm engine: unchanged seed-stability Engine body (window/batch = NB2 numerics), own config dir and state metadata.

Only the arm config path differs; seed is fixed at 2026 for both arms. The optimizer is built by the unchanged
historical adapter from recipe['lr'] / recipe['lr_encoder'] through the official get_param_dict.
"""
import hashlib
import torch
from scripts.c3_s1t1_seed_stability_v1.engine import Engine as SeedEngine, seed, rng, restore_rng, cpu, ModelEMA, Inputs
from scripts.c3_s1t1_seed_stability_v1.adapter import Adapter
from .common import *

SEED = 2026


def tensor_hash(state):
    h = hashlib.sha256()
    for k, v in sorted(state.items()):
        h.update(k.encode()); h.update(str(v.dtype).encode()); h.update(str(list(v.shape)).encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class ArmEngine(SeedEngine):
    def __init__(self, arm, pretrained=True):
        assert arm in ('A', 'B')
        self.arm = arm; self.seedvalue = SEED; self.cf = CF/f'arm_{arm}'
        seed(SEED)
        self.config = read_json(self.cf/'effective_config.json')
        assert self.config['seed'] == SEED
        self.adapter = Adapter(self.config['recipe'], SEED)
        self.model = self.adapter.build(pretrained).cuda()
        seed(SEED)  # package import/build can change global TF32 flags (historical order)
        self.optimizer = self.adapter.optimizer(self.model, self.config['recipe']['lr'])
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lambda _: 1.)
        self.scaler = torch.amp.GradScaler('cuda')
        self.ema = ModelEMA(self.model, decay=.993, warmups=100)
        self.position = 0; self.calls = 0; self.successful = 0; self.skips = 0
        self.order = read_jsonl(self.cf/'sample_order.jsonl')
        self.pool = read_jsonl(self.cf/'pool_manifest.jsonl')
        self.inputs = Inputs(self.pool, self.order, limit_GiB=2.)  # I/O only; warm() raises it as RAM permits
        self.optimizer.zero_grad(set_to_none=True)

    def state(self):
        s = super().state(); s.update(kind=VERSION, arm=self.arm)
        return s

    def restore(self, path):
        ck = torch.load(path, map_location='cpu', weights_only=False)
        assert ck['kind'] == VERSION and ck['arm'] == self.arm and ck['seed'] == SEED
        for key, f in [('pool_sha256', 'pool_manifest.jsonl'), ('order_sha256', 'sample_order.jsonl'), ('config_sha256', 'effective_config.json')]:
            assert ck[key] == sha(self.cf/f)
        self.model.load_state_dict(ck['model'], strict=True); self.ema.module.load_state_dict(ck['ema'], strict=True)
        self.ema.updates = ck['ema_updates']; self.optimizer.load_state_dict(ck['optimizer']); self.scheduler.load_state_dict(ck['scheduler']); self.scaler.load_state_dict(ck['scaler'])
        for k in ['position', 'calls', 'successful', 'skips']: setattr(self, k, ck[k])
        restore_rng(ck['rng']); self.optimizer.zero_grad(set_to_none=True)
        return ck

    def group_table(self):
        """Per-group LR / weight decay / parameter identity, from the live optimizer."""
        names = {id(p): n for n, p in self.model.named_parameters()}
        return [dict(index=i, lr=g['lr'], initial_lr=g.get('initial_lr'), weight_decay=g['weight_decay'], n_params=len(g['params']),
                     params_digest=hashlib.sha256('|'.join(names[id(p)] for p in g['params']).encode()).hexdigest())
                for i, g in enumerate(self.optimizer.param_groups)]
