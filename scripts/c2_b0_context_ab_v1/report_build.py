"""Technical summaries (CPU): training_checks.json, run_summary.csv, effective_config_diff.json, evidence_inventory.json.
  python -m scripts.c2_b0_context_ab_v1.report_build"""
import numpy as np
import yaml
from .common import *

B0_RUN = ROOT/'runs/skin_multicondition_v1/skin_multicondition_v1_rr_ft_B_s42_full_20261112_01'


def main():
    with session('cpu', 'report_build'):
        st = read_json(UF/'runner_state.json')
        pg = read_json(RF/'preflight_gpu.json')
        runs, summ = {}, []
        for cell in ORDER:
            c = st['cells'][cell]
            rd = UF/'train'/c['run']
            m = read_json(rd/'run_manifest.json')
            log = read_jsonl(rd/'epoch_log.jsonl')
            qa = read_json(UF/'predictions'/cell/'inference_qa.json')
            gn = [r['grad_norm'] for r in log]
            runs[cell] = dict(run=c['run'], attempt=c['attempt'], status=m['status'], epochs=len(log),
                              microbatches=sum(r['microbatches'] for r in log), inputs={k: sum(r['inputs'].get(k, 0) for r in log) for k in ('full', 'tile')},
                              optimizer_steps=sum(r['optimizer_steps'] for r in log), amp_skipped_steps=sum(r['amp_skipped_steps'] for r in log),
                              successful_steps=sum(r['successful_steps'] for r in log), ema_updates_final=log[-1]['ema_updates'],
                              lr_first=log[0]['lr']['pg0'], lr_last=log[-1]['lr']['pg0'], lr_schedule_ok=all(abs(r['lr']['pg0']-5e-5*((1-(r['epoch']-1)/30)*.99+.01)) < 1e-12 for r in log),
                              o2m_final=log[-1]['e2e_o2m_after_update'], e2e_updates=log[-1]['e2e_updates'],
                              loss_nonfinite=sum(r['loss_nonfinite'] for r in log), grad_nonfinite=sum(g['nonfinite'] for g in gn),
                              grad_norm_median_range=[min(g['median'] for g in gn), max(g['median'] for g in gn)], grad_clipped_share=sum(g['clipped_gt10'] for g in gn)/max(1, sum(r['optimizer_steps'] for r in log)),
                              finite_all_epochs=all(r['ema_finite'] and r['live_finite'] for r in log), validate_calls=log[-1]['validate_calls'],
                              validate_noop_only_at_final_epoch=all(r['validate_calls'] == (1 if r['epoch'] == 30 else 0) for r in log),
                              epoch_seconds=dict(mean=float(np.mean([r['epoch_seconds'] for r in log])), max=max(r['epoch_seconds'] for r in log)),
                              wall_seconds=m.get('wall_seconds'), peak_reserved_GiB=max(r['peak_reserved_GiB'] for r in log),
                              prefetch_final=log[-1].get('prefetch'), resume_history=m.get('resume_history', []), last_pt_sha256=qa['verify']['last_pt_sha256'],
                              inference=dict(status=qa['status'], seconds=qa['seconds'], repeat_identical=qa['repeat_first_image_identical'], system_qa=qa['system_qa']))
            r = runs[cell]
            summ.append(dict(cell=cell, arm=cell[0], seed=int(cell[1:]), run=r['run'], status=r['status'], epochs=r['epochs'], inputs_full=r['inputs']['full'],
                             inputs_context=r['inputs']['tile'], optimizer_steps=r['optimizer_steps'], amp_skipped=r['amp_skipped_steps'], ema_updates=r['ema_updates_final'],
                             lr_last=r['lr_last'], o2m_final=r['o2m_final'], finite=r['finite_all_epochs'], epoch_s_mean=round(r['epoch_seconds']['mean'], 1),
                             wall_min=round((r['wall_seconds'] or 0)/60, 1), peak_VRAM_GiB=round(r['peak_reserved_GiB'], 2), inference=r['inference']['status'],
                             last_pt_sha256=r['last_pt_sha256'][:16]))
        write_csv(RF/'run_summary.csv', summ)
        write_json(RF/'training_checks.json', dict(
            at=now(), expected=dict(epochs=30, inputs={'full': 5700, 'tile': 5700}, optimizer_steps=1425, ema_updates=1425, e2e_updates=30, lr_last=5e-5*((1-29/30)*.99+.01)),
            runs=runs, all_runs_ok=all(r['optimizer_steps'] == 1425 and r['ema_updates_final'] == 1425 and r['inputs'] == {'full': 5700, 'tile': 5700} and r['finite_all_epochs']
                                       and r['e2e_updates'] == 30 and r['lr_schedule_ok'] and r['validate_noop_only_at_final_epoch'] for r in runs.values()),
            amp_note='optimizer_steps counts every optimizer_step() call (Ultralytics cadence, = EMA updates); amp_skipped_steps = GradScaler skipped the parameter update on inf/nan gradients (scale lowered); successful = steps - skipped',
            preflight=dict(step0=pg['step0'], reload=pg['reload'], counts_D1p=pg['counts_D1p'], prefetch_verdict=pg['prefetch_verdict'], resume_verdict=pg['resume_verdict'],
                           estimate=pg['estimate'], history=pg.get('history')),
            qa_cpu=read_json(RF/'qa_cpu.json'), qa_prefetch=read_json(RF/'qa_prefetch.json'), pool_qa=read_json(RF/'pool_qa.json'),
            runner_events=st['events'], gpu_hours=used('gpu')/3600, cpu_hours=used('cpu')/3600, storage=storage()))
        # effective config diff vs the run that produced B0
        b0a = yaml.safe_load((B0_RUN/'args.yaml').read_text())
        diffs = {}
        for cell in ORDER:
            a = yaml.safe_load((UF/'train'/st['cells'][cell]['run']/'args.yaml').read_text())
            diffs[cell] = {k: dict(B0_run=b0a.get(k), this_run=a.get(k)) for k in sorted(set(a) | set(b0a)) if a.get(k) != b0a.get(k)}
        common = {k: v for k, v in diffs['A42'].items() if all(k in diffs[c] and diffs[c][k]['this_run'] == v['this_run'] for c in ORDER)}
        write_json(RF/'effective_config_diff.json', dict(
            at=now(), reference=f'{rel(B0_RUN)}/args.yaml (run that produced B0, recipe RR-B, seed 42)',
            common_to_all_six_runs=common, per_run_extra={c: {k: v for k, v in d.items() if k not in common} for c, d in diffs.items()},
            code_level=dict(A1='full/context branch from manifest kind', A2='ParentSampler fed with the arm manifest', A3='label paths mapped to byte-identical copies in this round',
                            A7='validate() no-op (no per-epoch or final validation), no best.pt, epoch10/20 EMA snapshots', A8='resume snapshot with pending grads/cadence/RNG after iterator',
                            PL1='I/O prefetch of image decoding (identical arrays)', logging='sample order, digests, steps, AMP skips, grad norm, LR, o2m, VRAM'),
            arms=dict(A='RR pool 190 full + 928 tile', B='RR pool + 464 shift windows = 190 full + 1392 tile'),
            interpretation='weights (B0 EMA vs stage-A best), name/project/seed, val/patience/save_period and epochs-run differ by design; optimisation keys (lr0, lrf, optimizer, momentum, weight_decay, warmup, batch, nbs, imgsz, augmentation, amp, epochs schedule) must not appear in the diff'))
        # evidence inventory
        inv = []
        for p in sorted(list(RF.rglob('*'))+list(CF.rglob('*'))+list(CODE.glob('*.py'))):
            if p.is_file() and p.name != 'evidence_inventory.json':
                inv.append(dict(path=rel(p), sha256=sha(p), bytes=p.stat().st_size))
        for cell in ORDER:
            rd = UF/'train'/st['cells'][cell]['run']
            for f in ['run_manifest.json', 'epoch_log.jsonl', 'sample_order.jsonl', 'args.yaml', 'weights/last.pt', 'weights/epoch10_ema.pt', 'weights/epoch20_ema.pt']:
                if (rd/f).exists():
                    inv.append(dict(path=rel(rd/f), sha256=sha(rd/f), bytes=(rd/f).stat().st_size))
            for f in [UF/'predictions'/cell/'detector.jsonl', UF/'predictions'/f'C2-{cell}'/'system.jsonl']:
                inv.append(dict(path=rel(f), sha256=sha(f), bytes=f.stat().st_size))
        for a in ARMS:
            f = UF/'data'/a/'manifest.jsonl'
            inv.append(dict(path=rel(f), sha256=sha(f), bytes=f.stat().st_size))
        reused = [rel(p) for p in protected_files()]
        write_json(RF/'evidence_inventory.json', dict(at=now(), new=inv, reused_inputs=reused,
                                                      reused_checks=dict(lineage='c2_label_lineage_audit_v1 NO_TECHNICAL_DEFECT_FOUND (not redone)', pairs='c2_post_lineage_development_v1 _e1_pairs.json (S3 definition)',
                                                                         window_rules='ft2_coverage_design_v1 (464 shift windows, not re-optimised)', thresholds='B0_P0 and C2 threshold_search results reused, reproduction checked')))
        print('report_build done', flush=True)


if __name__ == '__main__':
    main()
