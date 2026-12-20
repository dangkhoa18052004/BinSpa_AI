"""GPU: train the 9-option crop classifier for a fixed number of epochs. Run again to resume from the last finished epoch. --qa: short check only."""
import argparse
import math
import random
from collections import Counter
import cv2
import numpy as np
import torch
from torch import nn
from torchvision.transforms import v2
from .common import *
from scripts.skin_multicondition_v1.train_classifier import MEAN, STD, param_groups, HEADS
import torchvision


def rows():
    out = [(str(CROPS/'train'/f"{r['crop_id']}.jpg"), r['label']) for p in ('gt_jitter', 'oof_proposal') for r in read_jsonl(CROPS/f'{p}.jsonl') if r['status'] == 'used' and r['split'] == 'train']
    return out+[(str(BG/'train'/f"{r['crop_id']}.jpg"), 8) for r in read_jsonl(BG/'background.jsonl')]


def build(pretrained):
    m = torchvision.models.swin_t(weights='IMAGENET1K_V1' if pretrained else None); m.head = nn.Linear(m.head.in_features, 9); return m


class Crops(torch.utils.data.Dataset):
    def __init__(self, r): self.r = r; self.jit = v2.ColorJitter(.2, .2, .1, .02)
    def __len__(self): return len(self.r)
    def __getitem__(self, i):
        path, y = self.r[i]; img = cv2.imread(path, cv2.IMREAD_COLOR); x = torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).contiguous()
        if random.random() < .5: x = x.flip(2)
        if random.random() < .5: x = x.flip(1)
        return self.jit(torch.rot90(x, random.randrange(4), (1, 2))), y


def worker(_):
    s = torch.initial_seed() % 2**32; random.seed(s); np.random.seed(s); cv2.setNumThreads(1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--qa', action='store_true'); a = ap.parse_args(); protocol_check()
    T = TRAIN; run = UF/('qa' if a.qa else 'train'); run.mkdir(parents=True, exist_ok=True); last = run/'last.pt'; final = run/'final_EMA.pt'; assert not final.exists(), 'already finished'
    r = rows(); freq = Counter(y for _, y in r); print({CLASSES[k]: v for k, v in sorted(freq.items())}, flush=True); n = 20 if a.qa else len(r)//T['batch']; epochs = 2 if a.qa else T['epochs']
    w = torch.tensor([freq[y]**-.5 for _, y in r], dtype=torch.double); total, warm = epochs*n, T['warmup_epochs']*n
    with session('qa' if a.qa else 'train', 'GPU') as check:
        torch.manual_seed(SEED); model = build(not last.exists()).cuda(); ema = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(T['EMA_decay']))
        opt = torch.optim.AdamW(param_groups(model, T['weight_decay']), lr=T['lr']); scaler = torch.amp.GradScaler('cuda'); crit = nn.CrossEntropyLoss(label_smoothing=T['label_smoothing'])
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: .01+.99*s/warm if s < warm else .01+.99*.5*(1+math.cos(math.pi*(s-warm)/max(1, total-warm)))); start = 0; hist = []
        if last.exists():
            c = torch.load(last, map_location='cpu', weights_only=False); model.load_state_dict(c['model']); ema.load_state_dict(c['ema']); opt.load_state_dict(c['opt']); sched.load_state_dict(c['sched']); scaler.load_state_dict(c['scaler']); start, hist = c['epoch'], c['hist']; print('resume after epoch', start, flush=True)
        mean, std = MEAN.cuda(), STD.cuda()
        for ep in range(start, epochs):
            g = torch.Generator().manual_seed(SEED*1000+ep); torch.manual_seed(SEED*1000+ep)
            idx = torch.multinomial(w, n*T['batch'], replacement=True, generator=g).tolist()
            dl = torch.utils.data.DataLoader(Crops(r), batch_size=T['batch'], sampler=idx, num_workers=5, worker_init_fn=worker, generator=g, pin_memory=True, drop_last=True)
            model.train(); t = time.perf_counter(); ls = ok = 0; bg = np.zeros(4)
            for i, (x, y) in enumerate(dl):
                x = (x.cuda(non_blocking=True).float()/255-mean)/std; y = y.cuda(non_blocking=True)
                with torch.autocast('cuda', dtype=torch.float16): z = model(x); loss = crit(z, y)
                assert torch.isfinite(loss); opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step(); ema.update_parameters(model)
                ls += loss.item(); ok += (z.argmax(1) == y).float().mean().item()
                if i % 100 == 99: check(); write_json(run/'progress.json', dict(at=now(), epoch=ep+(i+1)/n, epochs=epochs, loss=ls/(i+1), eta_hours=(time.perf_counter()-t)/(i+1)*(total-ep*n-i-1)/3600))
            assert i+1 == n; hist.append(dict(epoch=ep+1, loss=ls/n, train_accuracy=ok/n, seconds=time.perf_counter()-t, peak_GB=torch.cuda.max_memory_reserved()/2**30)); print(hist[-1], flush=True)
            torch.save(dict(model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(), epoch=ep+1, hist=hist), run/'last.tmp'); (run/'last.tmp').replace(last)
        assert len(hist) == epochs
        torch.save(dict(model={k: v.cpu() for k, v in ema.module.state_dict().items()}, arch='swin_t', labels=CLASSES, weights_kind='EMA', epoch=epochs, seed=SEED), run/'final.tmp'); (run/'final.tmp').replace(final)
        write_json(RF/('QA_TRAIN.json' if a.qa else 'TRAINING.json'), dict(at=now(), status='COMPLETE', history=hist, crops={CLASSES[k]: v for k, v in freq.items()}, checkpoint=final.relative_to(ROOT).as_posix(), checkpoint_sha256=sha(final)))


if __name__ == '__main__': main()
