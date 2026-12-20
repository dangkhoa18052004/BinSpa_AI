"""FT2 training state = FT1 engine unchanged (B0 full-weight init, strict 708/708; fresh optimizer/scheduler/scaler/criterion/EMA as NB1).
FT1Engine.__init__/build_model/window/end_epoch are imported (same code objects); only save()/restore() are re-implemented so that
checkpoints carry and verify FT2 protocol/order hashes and are written under runs/ft2_shifted_context_v1."""
import torch
from scripts.b0_ft_nb1_v1.engine import FT1Engine, build_model, b0_payload, export  # noqa: F401 (re-exported)
from scripts.nb1_parent_context_v1.engine import pure, rng_state, restore_rng
from .common import *


class FT2Engine(FT1Engine):
    def save(self, path, position, extra=None):
        state = dict(model=pure(self.model), ema=pure(self.ema.ema), ema_updates=self.ema.updates, optimizer=self.optimizer.state_dict(), scheduler=self.scheduler.state_dict(),
                     scaler=self.scaler.state_dict(), criterion={k: getattr(self.criterion, k) for k in ['updates', 'o2m', 'o2o']}, rng=rng_state(), steps=self.steps, epoch=self.epoch,
                     position=position, retries=self.retries, attempted_windows=self.attempted_windows, protocol_sha256=sha(CF/'protocol.json'), order_sha256=sha(CF/'sample_order.jsonl'),
                     pool_sha256=sha(CF/'pool_manifest.jsonl'), init_sha256=B0_SHA, run=VERSION, train_args=vars(self.model.args), version=__import__('ultralytics').__version__, extra=extra or {})
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix('.tmp')
        torch.save(state, tmp)
        tmp.replace(path)

    def restore(self, path):
        ck = torch.load(path, map_location='cpu', weights_only=False)
        assert ck.get('run') == VERSION, 'only an FT2 checkpoint can be resumed'
        assert ck['protocol_sha256'] == sha(CF/'protocol.json') and ck['order_sha256'] == sha(CF/'sample_order.jsonl') and ck['pool_sha256'] == sha(CF/'pool_manifest.jsonl') and ck['init_sha256'] == B0_SHA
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
