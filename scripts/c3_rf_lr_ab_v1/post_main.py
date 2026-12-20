"""CPU-only post-main checks for B against the A log (all 5700 calls) + training-curve comparison table."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import numpy as np
from .common import *


def rows(path):
    with open(path, encoding='utf8') as f:
        return [json.loads(l) for l in f]


def main():
    protocol_check()
    s = read_json(RF/'arm_B/training_summary.json'); assert s['status'] == 'COMPLETE'
    with session('post_main_checks', 'CPU'):
        a = rows(A_STEPS); b = rows(UF/'arm_B/train/steps.jsonl')
        assert len(a) == len(b) == TOTAL_CALLS, (len(a), len(b))
        calls_ok = [r['calls'] for r in b] == list(range(1, TOTAL_CALLS+1))
        inp = [i for i, (x, y) in enumerate(zip(a, b)) if x['order'] != y['order'] or x['exposure'] != y['exposure'] or x['augmentation'] != y['augmentation']]
        lr = [i for i, (x, y) in enumerate(zip(a, b)) if not all(q == 0.5*p for p, q in zip(x['lr'], y['lr']))]
        last = b[-1]
        chk = dict(calls_contiguous=calls_ok, order_aug_exposure_identical_all_calls=not inp, mismatched_calls=inp[:10],
                   lr_exactly_half_all_calls_all_groups=not lr, lr_mismatch_calls=lr[:10],
                   successful_plus_skips=last['successful']+last['AMP_skips'] == TOTAL_CALLS, EMA_updates_equal_calls=last['EMA_updates'] == TOTAL_CALLS,
                   finite_losses=all(np.isfinite(r['loss']) for r in b), summary_status=s['status'], checkpoint_sha256=s['checkpoint_sha256'],
                   checkpoint_hash_now=sha(ROOT/s['checkpoint']) == s['checkpoint_sha256'])
        chk['status'] = 'PASS' if all(v for k, v in chk.items() if isinstance(v, bool)) else 'FAIL'
        write_once(RF/'POST_MAIN_CHECKS.json', dict(at=now(), **chk, A_successful=a[-1]['successful'], A_skips=a[-1]['AMP_skips'],
                   B_successful=last['successful'], B_skips=last['AMP_skips']))
        # per-epoch curve comparison (training loss is optimisation evidence only, not validation quality)
        ep = []
        for e in range(60):
            sa, sb = a[e*95:(e+1)*95], b[e*95:(e+1)*95]
            ep.append(dict(epoch=e+1, A_mean_loss=float(np.mean([r['loss'] for r in sa])), B_mean_loss=float(np.mean([r['loss'] for r in sb])),
                           A_mean_grad_norm=float(np.nanmean([r['grad_norm'] if r['grad_norm'] is not None else np.nan for r in sa])),
                           B_mean_grad_norm=float(np.nanmean([r['grad_norm'] if r['grad_norm'] is not None else np.nan for r in sb])),
                           A_skips=sum(r['skipped'] for r in sa), B_skips=sum(r['skipped'] for r in sb),
                           A_mean_window_s=float(np.mean([r['seconds'] for r in sa])), B_mean_window_s=float(np.mean([r['seconds'] for r in sb]))))
        write_csv(RF/'TRAINING_CURVES_A_vs_B.csv', ep, list(ep[0]))
        comp = {}
        for k in a[0]['components']:
            comp[k] = dict(A_last_epoch=float(np.mean([r['components'][k] for r in a[-95:]])), B_last_epoch=float(np.mean([r['components'][k] for r in b[-95:]])))
        write_json(RF/'LOSS_COMPONENTS_LAST_EPOCH.json', comp)
        print('POST_MAIN', chk['status'], flush=True)


if __name__ == '__main__':
    main()
