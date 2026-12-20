"""FT-03: build the B0 initialization (CPU) with fresh optimizer/scheduler/scaler/criterion/EMA; report tensor mapping and effective config."""
import json
import torch
from .common import *
from .engine import FT1Engine


def main():
    quiet_ultralytics()
    protected_check()
    task('FT-03', 'IN_PROGRESS', 'B0 init')
    with session('cpu', 'FT-03_init'):
        eng = FT1Engine(device='cpu')
        r = eng.init_report
        ema_eq = all(torch.equal(a, b) for a, b in zip(eng.ema.ema.state_dict().values(), eng.model.state_dict().values()))
        names = dict(decay=[], nodecay=[], bias=[])
        for n, p in eng.model.named_parameters():
            names['bias' if n.endswith('.bias') else 'nodecay' if p.ndim < 2 else 'decay'].append(n)
        nb1_eff = read_json(NB1R/'training_checks.json')['effective_optimizer']
        eff = json.loads(json.dumps(eng.effective()))  # tuples -> lists, same representation as NB1 json
        eff_cmp = dict(groups_equal_NB1=[{k: g[k] for k in ['n', 'lr', 'weight_decay', 'betas', 'eps']} for g in eff['groups']] == [{k: g[k] for k in ['n', 'lr', 'weight_decay', 'betas', 'eps']} for g in nb1_eff['groups']],
                       criterion_equal_NB1=eff['criterion'] == nb1_eff['criterion'], scaler_equal_NB1=eff['scaler'] == nb1_eff['scaler'], hyp_equal_NB1=eff['hyp'] == nb1_eff.get('hyp', eff['hyp']))
        reset = dict(optimizer_state_entries=len(eng.optimizer.state), steps=eng.steps, epoch=eng.epoch, scheduler_last_epoch=eng.scheduler.last_epoch, scaler_scale=eng.scaler.get_scale(),
                     criterion=eff['criterion'], EMA_updates=eng.ema.updates, EMA_equals_init=ema_eq, args_epochs=eng.model.args.epochs, args_lr0=eng.model.args.lr0)
        write_json(RF/'init_report.json', dict(at=now(), **r, parameter_groups={k: len(v) for k, v in names.items()}, parameter_names=names, trainable=all(p.requires_grad for p in eng.model.parameters()),
                                               BN_frozen_or_reset=False, reset_state=reset))
        write_json(RF/'effective_config.json', dict(at=now(), effective=eff, NB1_effective=nb1_eff, comparison=eff_cmp, train_args={k: v for k, v in vars(eng.model.args).items() if k in
                                                    ['epochs', 'batch', 'nbs', 'imgsz', 'lr0', 'lrf', 'weight_decay', 'momentum', 'optimizer', 'warmup_epochs', 'mosaic', 'mixup', 'copy_paste', 'degrees', 'translate', 'scale', 'shear', 'perspective', 'flipud', 'fliplr', 'hsv_h', 'hsv_s', 'hsv_v', 'seed', 'amp', 'box', 'cls', 'dfl', 'max_det']}))
    ok = (r['source_tensors'] == r['target_tensors'] == r['exact_equal_after_cast'] == 708 and not r['strict_missing'] and not r['strict_unexpected'] and r['BN_layers'] == 114 and r['BN_buffers_equal']
          and r['heads']['has_one2one'] and r['heads']['nc'] == 8 and r['class_map']['equal'] and r['yaml_equal_except_nc'] and ema_eq and reset['optimizer_state_entries'] == 0
          and {k: len(v) for k, v in names.items()} == dict(decay=126, nodecay=114, bias=126) and all(eff_cmp.values()))
    task('FT-03', 'DONE' if ok else 'BLOCKED', f"init_report.json ({r['exact_equal_after_cast']}/708 exact, BN {r['BN_layers']}, one2one {r['heads']['has_one2one']}), effective_config.json (= NB1: {all(eff_cmp.values())})")
    print('INIT', ok, r['exact_equal_after_cast'], r['not_equal'][:3], eff_cmp, reset, flush=True)
    assert ok


if __name__ == '__main__':
    main()
