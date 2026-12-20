"""F2-03: build the B0 initialization (CPU) with fresh optimizer/scheduler/scaler/criterion/EMA; tensor mapping and effective config vs FT1."""
import json
import torch
from .common import *
from .engine import FT2Engine


def main():
    quiet_ultralytics()
    protected_check()
    task('F2-03', 'IN_PROGRESS', 'B0 init')
    with session('cpu', 'F2-03_init'):
        eng = FT2Engine(device='cpu')
        r = eng.init_report
        ema_eq = all(torch.equal(a, b) for a, b in zip(eng.ema.ema.state_dict().values(), eng.model.state_dict().values()))
        names = dict(decay=[], nodecay=[], bias=[])
        for n, p in eng.model.named_parameters():
            names['bias' if n.endswith('.bias') else 'nodecay' if p.ndim < 2 else 'decay'].append(n)
        ft1_eff = read_json(FT1R/'effective_config.json')['effective']
        ft1_init = read_json(FT1R/'init_report.json')
        eff = json.loads(json.dumps(eng.effective()))  # tuples -> lists (JSON representation)
        eff_cmp = dict(effective_equal_FT1=eff == ft1_eff, parameter_names_equal_FT1=names == ft1_init['parameter_names'],
                       init_report_equal_FT1={k: json.loads(json.dumps(r[k])) == ft1_init[k] for k in ['source_sha256', 'payload', 'source_tensors', 'exact_equal_after_cast', 'not_equal', 'BN_layers', 'BN_buffers_equal', 'heads', 'class_map']})
        reset = dict(optimizer_state_entries=len(eng.optimizer.state), steps=eng.steps, epoch=eng.epoch, scheduler_last_epoch=eng.scheduler.last_epoch, scaler_scale=eng.scaler.get_scale(),
                     criterion=eff['criterion'], EMA_updates=eng.ema.updates, EMA_equals_init=ema_eq, args_epochs=eng.model.args.epochs, args_lr0=eng.model.args.lr0,
                     restored_from='nothing (no B0/FT1 optimizer, scaler, EMA or step counters loaded)')
        write_json(RF/'init_report.json', dict(at=now(), **r, parameter_groups={k: len(v) for k, v in names.items()}, parameter_names=names, trainable=all(p.requires_grad for p in eng.model.parameters()),
                                               BN_frozen_or_reset=False, reset_state=reset))
        write_json(RF/'effective_config.json', dict(at=now(), effective=eff, FT1_effective=ft1_eff, comparison=eff_cmp, train_args={k: v for k, v in vars(eng.model.args).items() if k in
                                                    ['epochs', 'batch', 'nbs', 'imgsz', 'lr0', 'lrf', 'weight_decay', 'momentum', 'optimizer', 'warmup_epochs', 'mosaic', 'mixup', 'copy_paste', 'degrees', 'translate', 'scale', 'shear', 'perspective', 'flipud', 'fliplr', 'hsv_h', 'hsv_s', 'hsv_v', 'seed', 'amp', 'box', 'cls', 'dfl', 'max_det']}))
    ok = (r['source_tensors'] == r['target_tensors'] == r['exact_equal_after_cast'] == 708 and not r['strict_missing'] and not r['strict_unexpected'] and r['BN_layers'] == 114 and r['BN_buffers_equal']
          and r['heads']['has_one2one'] and r['heads']['nc'] == 8 and r['class_map']['equal'] and r['yaml_equal_except_nc'] and ema_eq and reset['optimizer_state_entries'] == 0 and eng.steps == 0
          and eng.ema.updates == 0 and {k: len(v) for k, v in names.items()} == dict(decay=126, nodecay=114, bias=126) and eff_cmp['effective_equal_FT1'] and eff_cmp['parameter_names_equal_FT1']
          and all(eff_cmp['init_report_equal_FT1'].values()))
    task('F2-03', 'DONE' if ok else 'BLOCKED', f"init_report.json ({r['exact_equal_after_cast']}/708 exact, BN {r['BN_layers']}, one2one {r['heads']['has_one2one']}, fresh state), effective_config.json (= FT1: {eff_cmp['effective_equal_FT1']})")
    print('INIT', ok, r['exact_equal_after_cast'], r['not_equal'][:3], eff_cmp, reset, flush=True)
    assert ok


if __name__ == '__main__':
    main()
