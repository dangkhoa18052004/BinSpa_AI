"""A/B fine-tune trainer = B0's original trainer (scripts/skin_multicondition_v1/train_recovery.py: RecoveryTrainer, ParentSampler,
TileAwareDataset; Ultralytics 8.4.173) with ONLY these changes (AMENDMENT.md):
  1. full/context branch from the arm manifest 'kind' (A2.1) instead of Path(stem).startswith('tile_'); identical for old views;
  2. ParentSampler built from the ARM manifest (the original get_dataloader always read the fixed RR manifest);
  3. label files resolved to this round's own label dirs (byte-identical copies) so Ultralytics caches are written only here;
  4. per-epoch validation disabled (validate() is a no-op returning fitness None), patience disabled, no best.pt;
  5. logging only: consumed sample order + batch digest, optimizer steps / AMP skips / grad norm / EMA updates / LR / E2ELoss gains /
     loss finiteness / time / VRAM / disk; EMA-only snapshots at epochs 10/20;
  6. epoch-boundary resume snapshot that also carries pending accumulated gradients and the step cadence, and restores the
     loader generator AFTER the persistent iterator exists (see RUNBOOK; verified in preflight before any main run).
Init = B0 detector.pt EMA payload through Ultralytics' normal fine-tune path; optimizer/EMA/scaler/sampler fresh.

  python -m scripts.c2_b0_context_ab_v1.trainer --cell A42 [--mode main|dry --name X --stop-after N --resume]
"""
import argparse
import copy
import hashlib
import os
import random
import time
import traceback
from collections import Counter
import numpy as np
import torch
import yaml
from ultralytics import YOLO
from ultralytics.data.build import InfiniteDataLoader
from ultralytics.engine.trainer import BaseTrainer
from ultralytics.utils.torch_utils import unwrap_model
from scripts.skin_multicondition_v1.train_recovery import RecoveryTrainer, ParentSampler, TileAwareDataset
from scripts.skin_multicondition_v1.adapters.yolo import CommonTrainer
from .common import *
from . import prefetch

AB = {}
SNAPSHOT_EPOCHS = (10, 20)


def arm_paths(arm):
    d = UF/'data'/arm
    return dict(dir=d, manifest=d/'manifest.jsonl', data=d/'data.yaml')


def label_map(arm):
    d = UF/'data'/arm
    rows = read_jsonl(d/'manifest.jsonl')
    m = {os.path.normcase(os.path.normpath(r['image'])): r['label'] for r in rows}
    for p in (d/'val.txt').read_text(encoding='utf-8').split():
        m[os.path.normcase(os.path.normpath(p))] = str(d/'labels/val'/(Path(p).stem+'.txt'))
    return m


def install_label_map(mapping):
    """Ultralytics derives label paths by replacing /images/ with /labels/; that would put label caches into historical dataset
    folders. Map every image of this arm to this round's label copy; unknown images fail closed (KeyError)."""
    import ultralytics.data.dataset as dsmod

    def mapped(im_files):
        return [mapping[os.path.normcase(os.path.normpath(f))] for f in im_files]
    dsmod.img2label_paths = mapped


class ManifestTileAwareDataset(TileAwareDataset):
    """A2.1: branch chosen from manifest kind. Old views: same branch as the stem rule (verified on all views)."""
    def __init__(self, dataset, hyp, kind_by_stem):
        super().__init__(dataset, hyp)
        self.kind_of = [kind_by_stem[Path(f).stem] for f in dataset.im_files]
        self.prefetcher = None
        assert set(self.kind_of) <= {'full', 'tile'}

    def __getitem__(self, index):
        pf = self.prefetcher
        if pf is not None:
            pf.advance(index)
        try:
            if self.kind_of[index] == 'tile':
                return self.tile_transforms(self.dataset.get_image_and_label(index))
            return self.dataset[index]
        finally:
            if pf is not None:
                pf.done()


class RecordingParentSampler(ParentSampler):
    """Unchanged ParentSampler draws; the realised epoch order is kept for the exposure log."""
    def __init__(self, files, rows, generator):
        super().__init__(files, rows, generator)
        self.realised = []

    def __iter__(self):
        ids = list(super().__iter__())
        self.realised.append(ids)
        return iter(ids)


class ABTrainer(RecoveryTrainer):
    def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode='train'):
        if mode != 'train':
            return CommonTrainer.get_dataloader(self, dataset_path, batch_size, rank, mode)
        rows = AB['rows']
        ds = ManifestTileAwareDataset(self.build_dataset(dataset_path, mode, batch_size), self.args, {r['id']: r['kind'] for r in rows})
        generator = torch.Generator().manual_seed(self.args.seed)
        sampler = RecordingParentSampler(ds.im_files, rows, generator)
        if AB.get('prefetch', True):   # PL1: I/O-only decode prefetch, identical arrays, no RNG
            ds.prefetcher = prefetch.Prefetcher(ds.im_files, sampler, ds.cv2_flag)
            prefetch.install(ds.prefetcher)
        self.ab_prefetcher = ds.prefetcher
        self.ab_files = [Path(f).stem for f in ds.im_files]
        self.ab_label_files = list(ds.label_files)
        return InfiniteDataLoader(ds, batch_size=batch_size, sampler=sampler, num_workers=0, collate_fn=ds.collate_fn,
                                  generator=generator, pin_memory=True)

    # ---------------------------------------------------------------- logging hooks
    def _ab_init(self):
        if getattr(self, 'ab_ready', False):
            return
        self.ab_ready = True
        self.ab_micro = 0
        self.ab_last_step_micro = 0
        self.ab_epoch = dict()
        self.ab_cadence_fix = None
        self.ab_t0 = time.time()

    def _epoch_reset(self):
        self.ab_epoch = dict(micro=0, inputs=Counter(), stems=[], digests=[], steps=0, skipped=0, grad_norms=[], loss_sum=0., loss_n=0,
                             loss_nonfinite=0, items=Counter(), scale=[], t=time.time())

    def preprocess_batch(self, batch):
        self._ab_init()
        self.ab_micro += 1
        e = self.ab_epoch
        stems = [Path(f).stem for f in batch['im_file']]
        e['micro'] += 1
        e['stems'] += stems
        for s in stems:
            e['inputs'][AB['kind'][s]] += 1
        e['digests'].append(hashlib.sha256(batch['img'][:, :, ::4, ::4].contiguous().numpy().tobytes()).hexdigest()[:16])
        return super().preprocess_batch(batch)

    def optimizer_step(self):
        cap = {}
        orig = torch.nn.utils.clip_grad_norm_

        def clip(*a, **k):
            cap['norm'] = float(orig(*a, **k))
            return cap['norm']
        s0 = float(self.scaler.get_scale())
        torch.nn.utils.clip_grad_norm_ = clip
        try:
            super().optimizer_step()
        finally:
            torch.nn.utils.clip_grad_norm_ = orig
        s1 = float(self.scaler.get_scale())
        e = self.ab_epoch
        skipped = s1 < s0  # GradScaler lowers the scale exactly when it skips optimizer.step on inf/nan grads
        e['steps'] += 1
        e['skipped'] += skipped
        e['grad_norms'].append(cap.get('norm', float('nan')))
        e['scale'].append(s1)
        self.ab_last_step_micro = self.ab_micro
        if self.ab_cadence_fix is not None:   # first step after a resume: back to the normal accumulate
            self.accumulate = self.ab_cadence_fix
            self.ab_cadence_fix = None

    # ---------------------------------------------------------------- validation disabled
    def validate(self):
        self.ab_validate_calls = getattr(self, 'ab_validate_calls', 0)+1
        return self.metrics, None

    # ---------------------------------------------------------------- checkpointing
    def save_model(self):
        BaseTrainer.save_model(self)
        best = self.wdir/'best.pt'
        if best.exists():
            best.unlink()  # no validation: best.pt would merely duplicate last.pt and suggest a selection that never happened
        ep = self.epoch+1
        pending = self.ab_micro-self.ab_last_step_micro
        ck = torch.load(self.last, map_location='cpu', weights_only=False)
        ck['model'] = copy.deepcopy(unwrap_model(self.model)).float().cpu()
        if hasattr(ck['model'], 'criterion'):
            ck['model'].criterion = None
        ck['ema'] = copy.deepcopy(self.ema.ema).float().cpu()
        ck['optimizer'] = copy.deepcopy(self.optimizer.state_dict())
        ck['scheduler'] = self.scheduler.state_dict()
        ck['rng'] = dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all(),
                         loader=self.train_loader.generator.get_state())
        ck['ab'] = dict(cell=AB['cell'], arm=AB['arm'], seed=self.args.seed, manifest_sha256=AB['manifest_sha256'], run_name=AB['name'],
                        micro=self.ab_micro, last_step_micro=self.ab_last_step_micro, pending_micro=pending, accumulate=self.accumulate,
                        grads={n: p.grad.detach().cpu().clone() for n, p in unwrap_model(self.model).named_parameters() if p.grad is not None} if pending else {},
                        sampler_epochs=len(self.train_loader.sampler.realised) if hasattr(self.train_loader, 'sampler') else None,
                        criterion=dict(updates=unwrap_model(self.model).criterion.updates, o2m=unwrap_model(self.model).criterion.o2m))
        ck['resume_kind'] = 'c2_b0_context_ab_v1_epoch_boundary_with_pending_grads'
        rp = AB['resume_path']   # main: one shared rolling slot (PL3, disk budget); dry: per run
        rp.parent.mkdir(parents=True, exist_ok=True)
        tmp = rp.with_suffix('.tmp')
        torch.save(ck, tmp)
        tmp.replace(rp)
        write_json(rp.with_name(rp.stem+'_owner.json'), dict(at=now(), run=AB['name'], cell=AB['cell'], epoch=ep, sha256=None))
        if ep in SNAPSHOT_EPOCHS:
            torch.save(dict(ema=copy.deepcopy(self.ema.ema).half().cpu(), updates=self.ema.updates, epoch=ep, cell=AB['cell']), self.wdir/f'epoch{ep}_ema.pt')
        if ep in AB.get('extra_snapshots', ()):   # dry-run only: fp32 live + EMA for determinism / resume comparison
            torch.save(dict(model=ck['model'], ema=ck['ema'], updates=self.ema.updates, epoch=ep), self.wdir/f'dry_epoch{ep}_fp32.pt')
        self._log_epoch(ep, pending)
        return True

    def _log_epoch(self, ep, pending):
        e = self.ab_epoch
        crit = unwrap_model(self.model).criterion
        gn = [g for g in e['grad_norms'] if np.isfinite(g)]
        ema_finite = all(bool(torch.isfinite(v).all()) for v in self.ema.ema.state_dict().values() if v.is_floating_point())
        live_finite = all(bool(torch.isfinite(v).all()) for v in unwrap_model(self.model).state_dict().values() if v.is_floating_point())
        row = dict(at=now(), epoch=ep, microbatches=e['micro'], inputs=dict(e['inputs']), inputs_total=sum(e['inputs'].values()),
                   optimizer_steps=e['steps'], amp_skipped_steps=e['skipped'], successful_steps=e['steps']-e['skipped'],
                   cumulative_micro=self.ab_micro,
                   pending_microbatches_at_epoch_end=pending, ema_updates=self.ema.updates,
                   lr={f'pg{i}': g['lr'] for i, g in enumerate(self.optimizer.param_groups)},
                   e2e_o2m_after_update=crit.o2m, e2e_o2o_after_update=crit.o2o, e2e_updates=crit.updates,
                   loss_items={k: float(v) for k, v in (self.tloss or {}).items()},
                   loss_mean=e['loss_sum']/max(e['loss_n'], 1), loss_nonfinite=e['loss_nonfinite'],
                   grad_norm=dict(min=min(gn) if gn else None, median=float(np.median(gn)) if gn else None, max=max(gn) if gn else None,
                                  nonfinite=len(e['grad_norms'])-len(gn), clipped_gt10=sum(g > 10 for g in gn)),
                   scaler_scale_end=float(self.scaler.get_scale()), ema_finite=ema_finite, live_finite=live_finite,
                   epoch_seconds=time.time()-e['t'], peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
                   peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30, storage=storage(),
                   validate_calls=getattr(self, 'ab_validate_calls', 0),
                   prefetch=self.ab_prefetcher.stats() if getattr(self, 'ab_prefetcher', None) else None)
        with open(AB['run_dir']/'epoch_log.jsonl', 'a', encoding='utf-8') as f:
            f.write(json.dumps(row, default=float)+'\n')
        with open(AB['run_dir']/'sample_order.jsonl', 'a', encoding='utf-8') as f:
            f.write(json.dumps(dict(epoch=ep, stems=e['stems'], batch_digests=e['digests']))+'\n')
        print(now(), AB['cell'], 'epoch', ep, 'steps', e['steps'], 'skipped', e['skipped'], 'ema', self.ema.updates, 'lr', row['lr']['pg0'],
              'o2m', round(crit.o2m, 4), 'loss', round(row['loss_mean'], 4), 'sec', round(row['epoch_seconds'], 1), flush=True)

    # ---------------------------------------------------------------- resume
    def resume_training(self, ckpt):
        BaseTrainer.resume_training(self, ckpt)   # optimizer/scaler/EMA/updates/criterion schedule/start_epoch
        if ckpt is None or not self.resume:
            return
        assert ckpt.get('resume_kind') == 'c2_b0_context_ab_v1_epoch_boundary_with_pending_grads', 'resume requires this round\'s snapshot'
        ab = ckpt['ab']
        assert ab['cell'] == AB['cell'] and ab['seed'] == self.args.seed and ab['manifest_sha256'] == AB['manifest_sha256'] and ab['run_name'] == AB['name']
        unwrap_model(self.model).load_state_dict(ckpt['model'].float().state_dict(), strict=True)
        self.ema.ema.load_state_dict(ckpt['ema'].float().state_dict(), strict=True)
        self.scheduler.load_state_dict(ckpt['scheduler'])
        self.ab_pending_restore = dict(rng=ckpt['rng'], ab=ab)


def cb_epoch_start(trainer):
    trainer._ab_init()
    trainer._epoch_reset()
    pr = getattr(trainer, 'ab_pending_restore', None)
    if pr is None:
        return
    trainer.ab_pending_restore = None
    ab, rng = pr['ab'], pr['rng']
    loader = trainer.train_loader
    if loader.iterator is None:   # the persistent iterator draws its base seed from the loader generator: create it first
        loader.iterator = loader._get_iterator()
    loader.generator.set_state(rng['loader'].cpu())
    random.setstate(rng['python'])
    np.random.set_state(rng['numpy'])
    torch.set_rng_state(rng['torch'].cpu())
    torch.cuda.set_rng_state_all([x.cpu() for x in rng['cuda']])
    model = unwrap_model(trainer.model)
    params = dict(model.named_parameters())
    for n, g in ab['grads'].items():
        params[n].grad = g.to(params[n].device)
    trainer.ab_micro = ab['micro']
    trainer.ab_last_step_micro = ab['last_step_micro']
    # Ultralytics resets its local last_opt_step to -1 on (re)start; the step fires when ni + 1 >= accumulate.
    # Next step must come after (accumulate - pending) more microbatches, i.e. at ni = micro + accumulate - pending - 1.
    acc = ab['accumulate']
    target_ni = ab['micro']+acc-ab['pending_micro']-1
    trainer.accumulate = target_ni+1
    trainer.ab_cadence_fix = acc
    write_json(AB['run_dir']/f'resume_evidence_epoch{trainer.epoch+1}.json',
               dict(at=now(), start_epoch=trainer.epoch+1, restored=['live_model', 'ema', 'ema_updates', 'optimizer', 'scaler', 'scheduler', 'criterion_schedule',
                                                                     'rng_python', 'rng_numpy', 'rng_torch', 'rng_cuda', 'loader_generator_after_iterator', 'pending_grads', 'step_cadence'],
                    pending_micro=ab['pending_micro'], grads_restored=len(ab['grads']), micro=ab['micro'], first_step_at_ni=target_ni,
                    ema_updates=trainer.ema.updates, criterion_updates=unwrap_model(trainer.model).criterion.updates,
                    lr=[g['lr'] for g in trainer.optimizer.param_groups]))


def cb_train_start(trainer):
    """Dry-run only: export the step-0 live model (before any update) for the step0 reproduction check."""
    if AB.get('save_step0') and not trainer.resume:
        m = copy.deepcopy(unwrap_model(trainer.model)).half().cpu()
        if hasattr(m, 'criterion'):
            m.criterion = None
        torch.save(dict(model=m, ema=None, train_args=vars(trainer.args), epoch=-1, version=__import__('ultralytics').__version__),
                   AB['run_dir']/'step0_model.pt')


def cb_batch_end(trainer):
    e = trainer.ab_epoch
    loss = trainer.loss
    if loss is not None:
        v = float(loss.detach())
        if np.isfinite(v):
            e['loss_sum'] += v
            e['loss_n'] += 1
        else:
            e['loss_nonfinite'] += 1


def cb_model_save(trainer):
    stop = AB.get('stop_after')
    if stop and trainer.epoch+1 == stop:
        raise KeyboardInterrupt(f'planned stop after epoch {stop} (dry-run / resume check)')


def settings_for(cell, name, project, epochs=EPOCHS):
    arm, seed = cell[0], int(cell[1:])
    s = dict(yaml.safe_load((ROOT/'configs/skin_multicondition_v1/benchmark.yaml').read_text())['yolo_recipe_A'])
    s.update(data=str(arm_paths(arm)['data']), project=str(project), name=name, exist_ok=True, device='0', seed=seed, epochs=epochs,
             patience=0, lr0=5e-5, plots=False, workers=0, max_det=2000, batch=2, nbs=8, save=True, val=False, save_period=-1)
    return s


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--cell', required=True)
    ap.add_argument('--mode', choices=['main', 'dry'], default='main')
    ap.add_argument('--name', default=None)
    ap.add_argument('--stop-after', type=int, default=None)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--snap', type=int, nargs='*', default=[])
    ap.add_argument('--attempt', type=int, default=1)
    ap.add_argument('--no-prefetch', action='store_true')
    a = ap.parse_args(argv)
    cell = a.cell
    assert cell[0] in ARMS and int(cell[1:]) in SEEDS
    if a.mode == 'main':
        assert_locked()
        assert a.stop_after is None and a.name is None
        name, project = run_id(cell)+(f'_attempt{a.attempt}' if a.attempt > 1 else ''), UF/'train'
    else:
        assert a.name and a.name.startswith('dry_')
        name, project = a.name, UF/'dryrun'
    rdir = project/name
    arm = cell[0]
    paths = arm_paths(arm)
    rows = read_jsonl(paths['manifest'])
    AB.clear()
    AB.update(cell=cell, arm=arm, name=name, run_dir=rdir, rows=rows, kind={r['id']: r['kind'] for r in rows}, manifest_sha256=sha(paths['manifest']),
              resume_path=(UF/'resume_slot'/'resume.pt') if a.mode == 'main' else rdir/'weights'/'resume.pt', stop_after=a.stop_after, extra_snapshots=tuple(a.snap) if a.mode == 'dry' else (), save_step0=a.mode == 'dry', prefetch=not a.no_prefetch)
    install_label_map(label_map(arm))
    man_p = rdir/'run_manifest.json'
    if a.resume:
        m = read_json(man_p)
        assert m['status'] in ('INTERRUPTED', 'FAILED', 'RUNNING', 'STOPPED_PLANNED')
        own = read_json(AB['resume_path'].with_name(AB['resume_path'].stem+'_owner.json'))
        assert own['run'] == name, f'resume slot belongs to {own}'
        m['resume_history'].append(dict(at=now(), resume_sha256=sha(AB['resume_path']), slot_owner=own))
    else:
        assert not rdir.exists(), 'never overwrite a run'
        rdir.mkdir(parents=True)
        st = settings_for(cell, name, project)
        m = dict(run=name, cell=cell, arm=arm, seed=int(cell[1:]), mode=a.mode, status='INITIALIZING', at=now(), settings=st,
                 init=dict(path=rel(B0), sha256=sha(B0)), manifest_sha256=AB['manifest_sha256'], data_yaml_sha256=sha(paths['data']),
                 code={rel(p): sha(p) for p in sorted(CODE.glob('*.py'))}, protocol_lock_sha256=sha(LOCK) if LOCK.exists() else None,
                 resume_history=[], exceptions=[])
    m.update(status='RUNNING', pid=os.getpid())
    write_json(man_p, m)
    start = time.perf_counter()
    try:
        with gpu_lock(name), session('gpu', f'train_{name}'+('_resume' if a.resume else '')):
            torch.cuda.reset_peak_memory_stats()
            model = YOLO(str(AB['resume_path']) if a.resume else str(B0))
            model.add_callback('on_train_start', cb_train_start)
            model.add_callback('on_train_epoch_start', cb_epoch_start)
            model.add_callback('on_train_batch_end', cb_batch_end)
            model.add_callback('on_model_save', cb_model_save)
            if a.resume:
                model.train(trainer=ABTrainer, resume=str(AB['resume_path']))
            else:
                model.train(trainer=ABTrainer, **m['settings'])
        log = read_jsonl(rdir/'epoch_log.jsonl')
        m.update(status='COMPLETE', epochs_logged=len(log), optimizer_steps=sum(r['optimizer_steps'] for r in log),
                 amp_skipped=sum(r['amp_skipped_steps'] for r in log), ema_updates=log[-1]['ema_updates'],
                 inputs={k: sum(r['inputs'].get(k, 0) for r in log) for k in ('full', 'tile')},
                 last_pt_sha256=sha(rdir/'weights/last.pt'), peak_reserved_GiB=max(r['peak_reserved_GiB'] for r in log))
    except KeyboardInterrupt as e:
        m['status'] = 'STOPPED_PLANNED' if 'planned stop' in str(e) else 'INTERRUPTED'
        if m['status'] == 'INTERRUPTED':
            raise
    except Exception:
        m['status'] = 'FAILED'
        m['exceptions'].append(dict(at=now(), traceback=traceback.format_exc()))
        raise
    finally:
        m['wall_seconds'] = m.get('wall_seconds', 0)+time.perf_counter()-start
        m['updated_at'] = now()
        write_json(man_p, m)
        print('RUN STATE', name, m['status'], flush=True)


if __name__ == '__main__':
    main()
