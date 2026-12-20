"""Training engine: unchanged C3 window/loss/optimizer/EMA; only the start weights (and a threaded loader for stage 1) differ."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from .common import *
from scripts.c3_rf_lr_ab_v1.engine import ArmEngine, tensor_hash, cpu
from scripts.c3_s1t1_seed_stability_v1.engine import Engine as SeedEngine, seed, restore_rng, ModelEMA, Inputs
from scripts.c3_s1t1_seed_stability_v1.adapter import Adapter
from scripts.nb1_parent_context_v1.data import ViewCache, resize_view, letterbox, augment
from scripts.skin_multicondition_v1.recall_recovery import read_bgr


class Prefetch:
    """Stage 1 does not fit in RAM: decode/augment ahead in threads. Every input is a pure function of its order row."""
    def __init__(self, pool, order, workers=8, ahead=32):
        self.rows = {r['id']: r for r in pool}; self.order = order; self.ahead = ahead
        self.ex = ThreadPoolExecutor(workers); self.jobs = {}

    def make(self, o):
        row = self.rows[o['view_id']]; img, scale = resize_view(read_bgr(row['source']), row['window']); lb, pad = letterbox(img)
        b, ids = ViewCache.boxes(None, row, scale, pad)
        a = augment(dict(img=lb, boxes=b, ids=ids), row['kind'], o['augmentation_seed'])
        cls = {x['annotation_id']: x['class_id'] for x in row['annotations']}
        a['cls'] = np.array([cls[int(i)] for i in a['ids']], dtype=np.int64)
        return a

    def cpu_batch(self, entries):
        last = entries[-1]['index']
        for o in self.order[entries[0]['index']:last+1+self.ahead]:
            if o['index'] not in self.jobs: self.jobs[o['index']] = self.ex.submit(self.make, o)
        return [self.jobs.pop(o['index']).result() for o in entries]


class StageEngine(ArmEngine):
    """stage: 'stage1' | 'arm_B'. init_from: stage-1 EMA checkpoint for arm_B (None = C3's own COCO init, used by QA)."""
    def __init__(self, stage, init_from=None, pretrained=True):
        assert stage in ('stage1', 'arm_B')
        self.arm = stage; self.seedvalue = SEED; self.cf = CF/stage; seed(SEED)
        self.config = read_json(self.cf/'effective_config.json')
        self.adapter = Adapter(self.config['recipe'], SEED); model = self.adapter.build(pretrained); self.transfer = None
        if pretrained: assert tensor_hash(model.state_dict()) == INIT_STATE_SHA, 'COCO init differs from C3 init'
        if init_from:
            src = torch.load(init_from, map_location='cpu', weights_only=False); assert src['stage'] == 'stage1' and src['weights_kind'] == 'EMA'
            own = model.state_dict(); assert own.keys() == src['model'].keys()
            heads = [k for k in own if k.startswith(HEAD_PREFIXES)]; assert len(heads) == 28, len(heads)
            before = {k: own[k].clone() for k in heads}
            model.load_state_dict({k: (own[k] if k in before else v) for k, v in src['model'].items()}, strict=True)
            now_ = model.state_dict(); assert all(torch.equal(now_[k], before[k]) for k in heads)
            assert all(torch.equal(now_[k], src['model'][k]) for k in now_ if k not in before)
            self.transfer = dict(source=str(Path(init_from).relative_to(ROOT).as_posix()), source_sha256=sha(init_from), copied=len(own)-len(heads), fresh_heads=len(heads),
                                 start_state_sha256=tensor_hash(now_))
        self.model = model.cuda(); seed(SEED)
        self.optimizer = self.adapter.optimizer(self.model, self.config['recipe']['lr'])
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lambda _: 1.); self.scaler = torch.amp.GradScaler('cuda')
        self.ema = ModelEMA(self.model, decay=.993, warmups=100)
        self.position = self.calls = self.successful = self.skips = 0
        self.order = read_jsonl(self.cf/'sample_order.jsonl'); self.pool = read_jsonl(self.cf/'pool_manifest.jsonl')
        self.inputs = Prefetch(self.pool, self.order) if stage == 'stage1' else Inputs(self.pool, self.order, limit_GiB=2.)
        self.optimizer.zero_grad(set_to_none=True)
