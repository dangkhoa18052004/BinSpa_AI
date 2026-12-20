"""Part 3: training step accounting from existing logs (no checkpoint loaded, nothing re-run).
  python -m scripts.c2_operating_point_audit_v1.steps"""
import csv
import inspect
from .common import *

WORDING = [
    ('configs/c2_b0_context_ab_v1/protocol.json', 'optimizer_updates_expected', '"optimizer_updates_expected": 1425 counts optimizer_step() calls, not successful parameter updates'),
    ('reports/c2_b0_context_ab_v1/AMENDMENT.md', 'số update ≠ 1.425', 'TECHNICAL_FAILURE row: "số update" = optimizer_step() calls'),
    ('reports/c2_b0_context_ab_v1/NEXT_ACTION.md', '1.425 update', 'recipe described as "1.425 update"'),
    ('reports/c2_post_lineage_development_v1/FINAL_REPORT.md', '1.425 update', 'recipe RR-B described as "1.425 update"'),
    ('reports/c2_post_lineage_development_v1/HISTORICAL_EXPERIMENT_COMPARISON.md', '1.425 update', 'recipe rows describe "1.425 update"'),
    ('reports/c2_post_lineage_development_v1/NEXT_EXPERIMENT_DESIGN.md', '1.425 update', '"khoảng 1.425 update" / "thiếu 1.425 update"'),
    ('reports/c2_b0_context_ab_v1/FINAL_REPORT.md', '1.425 bước optimizer, 1.425 EMA update', 'correct wording ("bước optimizer"); AMP skips stated separately'),
]


def main():
    with session('steps'):
        assert_locked()
        rows, per_epoch = [], []
        summ = {}
        with open(ABR/'run_summary.csv', encoding='utf-8') as f:
            for r in csv.DictReader(f):
                summ[r['cell']] = r
        for c in ['A42', 'B42', 'B43', 'A43', 'A44', 'B44']:
            rdir = AB/'train'/f'c2_b0_context_ab_v1_{c}'
            log = read_jsonl(rdir/'epoch_log.jsonl')
            man = read_json(rdir/'run_manifest.json')
            ver = read_json(AB/'predictions'/c/'inference_qa.json')['verify']
            calls = sum(r['optimizer_steps'] for r in log)
            skip = sum(r['amp_skipped_steps'] for r in log)
            succ = sum(r['successful_steps'] for r in log)
            nonfin = sum(r['grad_norm']['nonfinite'] for r in log)
            scales = [r['scaler_scale_end'] for r in log]
            skip_epochs = {r['epoch']: r['amp_skipped_steps'] for r in log if r['amp_skipped_steps']}
            micro = sum(r['microbatches'] for r in log)
            rows.append(dict(cell=c, arm=c[0], seed=int(c[1:]), epochs=len(log), microbatches=micro, inputs=sum(r['inputs_total'] for r in log),
                             accumulate=4, optimizer_step_calls=calls, amp_skipped=skip, successful_parameter_updates=succ,
                             ema_updates_log=log[-1]['ema_updates'], ema_updates_last_pt_AB_round=ver['ema_updates'],
                             ema_updates_after_skipped_call=skip, grad_norm_nonfinite_calls=nonfin, skip_equals_nonfinite=skip == nonfin,
                             skip_epochs=';'.join(f'{k}:{v}' for k, v in skip_epochs.items()),
                             scaler_scale_start=65536.0, scaler_scale_end=scales[-1], scale_never_increases=all(scales[i] >= scales[i+1] for i in range(len(scales)-1)),
                             e2e_updates=log[-1]['e2e_updates'], run_summary_optimizer_steps=int(summ[c]['optimizer_steps']), run_summary_amp_skipped=int(summ[c]['amp_skipped']),
                             consistent=(calls == int(summ[c]['optimizer_steps']) == ver['optimizer_steps'] and skip == int(summ[c]['amp_skipped']) == ver['amp_skipped']
                                         and calls-skip == succ and log[-1]['ema_updates'] == ver['ema_updates'] == calls and micro == calls*4)))
            for r in log:
                per_epoch.append(dict(cell=c, epoch=r['epoch'], optimizer_step_calls=r['optimizer_steps'], amp_skipped=r['amp_skipped_steps'],
                                      successful=r['successful_steps'], ema_updates_cum=r['ema_updates'], nonfinite=r['grad_norm']['nonfinite'], scale_end=r['scaler_scale_end']))
        write_csv(RF/'step_accounting.csv', rows)
        write_csv(RF/'step_accounting_by_epoch.csv', per_epoch)
        from ultralytics.engine.trainer import BaseTrainer
        src = inspect.getsource(BaseTrainer.optimizer_step)
        code_facts = dict(ultralytics_optimizer_step=src, ema_update_unconditional='self.ema.update(self.model)' in src and 'if self.ema:' in src,
                          skip_detector='scripts/c2_b0_context_ab_v1/trainer.py: skipped = scale after < scale before (GradScaler backoff); growth_interval 2000 > 1425 calls')
        notes = []
        for path, needle, what in WORDING:
            txt = (ROOT/path).read_text(encoding='utf-8')
            notes.append(dict(file=path, phrase=needle, found=needle in txt, note=what, edited=False))
        write_json(RF/'step_accounting_notes.json', dict(at=now(), code=code_facts, wording=notes,
                                                         interpretation=['1425 = optimizer_step() calls per run; successful parameter updates = 1425 - AMP skipped (1421 or 1422)',
                                                                         'EMA.update runs after every call, including skipped ones (EMA then decays toward unchanged live weights)',
                                                                         'epochs with skips per run: ' + '; '.join(f"{r['cell']} -> {r['skip_epochs']}" for r in rows),
                                                                         'scaler_scale_start = torch GradScaler default init (65536); scale_end after epoch 1 = 65536 / 2**skips checks this',
                                                                         'no evidence links AMP skips to the nodule loss and none is claimed',
                                                                         'historical reports are not edited']))
        print('STEPS', [(r['cell'], r['optimizer_step_calls'], r['amp_skipped'], r['successful_parameter_updates'], r['ema_updates_log'], r['consistent']) for r in rows])


if __name__ == '__main__':
    main()
