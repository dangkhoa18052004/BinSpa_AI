"""E2: threshold-free per-class AP trajectories of past B0-recipe runs (read-only reanalysis of stored artifacts).
RR s42/s43/s44: val_epoch_*.json written in-training by the same coco_metrics. V4 R0/R1: AP recomputed from stored predictions.jsonl.
Used only for the design's noise floor; never to select a checkpoint/epoch/seed.
python -m scripts.c2_post_lineage_development_v1.curves"""
import re
import numpy as np
from scripts.skin_multicondition_v1.evaluation.evaluator import validate_predictions, coco_metrics
from .common import *

KEYS = ['AP50_95', 'nodule', 'hypertrophic_scar']


def row(run, epoch, m, source, steps=None):
    return dict(run=run, epoch=epoch, optimizer_steps=steps, AP50_95=m['AP50_95'], AP50=m['AP50'],
                nodule_AP50_95=m['per_class']['nodule']['AP50_95'], hypertrophic_AP50_95=m['per_class']['hypertrophic_scar']['AP50_95'],
                nodule_AP50=m['per_class']['nodule']['AP50'], hypertrophic_AP50=m['per_class']['hypertrophic_scar']['AP50'], source=source)


def main():
    assert_locked()
    with cpu_session('E2_curves'):
        rows = []
        for s, run in RR_RUNS.items():
            man = read_json(run/'run_manifest.json')
            for f in sorted(run.glob('val_epoch_*.json'), key=lambda p: int(re.findall(r'\d+', p.stem)[0])):
                e = int(re.findall(r'\d+', f.stem)[0])
                r = row(f'RR_B_s{s}', e, read_json(f), 'in-training val_epoch json (EMA, deployment profile, cap500)', steps=round(e*47.5))
                r['selected_as_best'] = e == man['best_epoch']
                rows.append(r)
        coco = read_json(VAL)
        v4_status = {}
        for arm, run in V4_RUNS.items():
            for d in sorted(run.glob('val_epoch_*')):
                e = int(re.findall(r'\d+', d.name)[0])
                try:
                    res = validate_predictions(coco, read_jsonl(d/'predictions.jsonl'), 500)
                except Exception as ex:      # protocol: NOT_AVAILABLE if records do not validate
                    v4_status[f'{arm}_{e}'] = f'NOT_AVAILABLE: {ex!r}'[:200]
                    continue
                r = row(f'V4_{arm}_s42', e, coco_metrics(coco, res, 500), 'stored predictions.jsonl -> evaluator.coco_metrics cap500', steps=round(e*47.5))
                r['selected_as_best'] = e == 30
                rows.append(r)
        write_csv(RF/'historical_continuation_curves.csv', rows)
        summ = {}
        for run in sorted({r['run'] for r in rows}):
            rr = [r for r in rows if r['run'] == run]
            late = [r for r in rr if r['epoch'] >= 5]
            sel = [r for r in rr if r['selected_as_best']]
            d = dict(epochs=[r['epoch'] for r in rr])
            for k in ['AP50_95', 'nodule_AP50_95', 'hypertrophic_AP50_95']:
                v = np.array([r[k] for r in late])
                d[k] = dict(min=float(v.min()), max=float(v.max()), mean_epochs_ge5=float(v.mean()), sd_epochs_ge5=float(v.std(ddof=1)) if len(v) > 1 else None,
                            selected=sel[0][k] if sel else None,
                            selected_minus_mean_of_later=(sel[0][k]-float(np.mean([r[k] for r in rr if r['epoch'] > sel[0]['epoch']])))
                            if sel and any(r['epoch'] > sel[0]['epoch'] for r in rr) else None)
            summ[run] = d
        b0_like = [r for r in rows if r['run'].startswith('RR_B') and r['selected_as_best']]
        summ['RR_B_selected_across_seeds'] = {k: dict(values=[r[k] for r in b0_like], sd=float(np.std([r[k] for r in b0_like], ddof=1)))
                                              for k in ['AP50_95', 'nodule_AP50_95', 'hypertrophic_AP50_95']}
        write_json(RF/'historical_continuation_summary.json', dict(at=now(), runs=summ, v4_status=v4_status or 'all available',
                   note='SD over epochs >= 5 within a run mixes training drift and evaluation noise; the selected checkpoints were chosen on val40 (selection optimism).'))
        print('E2 done', {k: v.get('epochs') for k, v in summ.items() if 'epochs' in v})


if __name__ == '__main__':
    main()
