"""CPU: filter fusion, C3 vs each seed, then the locked decision."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
from .bind import *
bind('summary')
import numpy as np
from scripts.c3_classifier_b_v1.common import *
import scripts.c3_classifier_b_v1.evaluate as E
from .bind import SEEDS, OLD_SEED, RUN, OLD_UF
H = E.H; KEYS = ('recall', 'small_recall', 'precision', 'FP_per_image', 'macro_F1')


def main():
    protocol_check(); ctx = H.Ctx(); recs = read_jsonl(C3_PRED)
    with session('summary', 'CPU') as check:
        A = E.arm(ctx, recs, 'C3'); a = A['score']['VAL40']['metrics']; assert (a['TP'], a['FP']) == (2022, 2215); pa = H.per_image(ctx, A['cache'], A['hm'])
        rows = [H.mrow('C3', 'C3', 'VAL40', 'refit', a, A['score']['VAL40']['AP'])]; per = [dict(arm='C3', class_id=k, **p) for k, p in enumerate(a['per_class'])]; seeds, pbs = {}, {}
        for s in (OLD_SEED, *SEEDS):
            f = (OLD_UF if s == OLD_SEED else RUN/f'seed_{s}')/'probs_B9.npz'; z = np.load(f); B = E.arm(ctx, E.fuse(recs, {k: z[k] for k in z.files}, 'filter'), f'filter_{s}'); check()
            b = B['score']['VAL40']['metrics']; pbs[s] = H.per_image(ctx, B['cache'], B['hm']); rows.append(H.mrow('C3', f'filter_{s}', 'VAL40', 'refit', b, B['score']['VAL40']['AP'])); per += [dict(arm=f'filter_{s}', class_id=k, **p) for k, p in enumerate(b['per_class'])]
            ok = all(b[k] > a[k] for k in ('recall', 'precision', 'macro_F1')) and b['small_recall'] >= a['small_recall']-.01
            seeds[s] = dict(counted=s != OLD_SEED, passed=bool(ok), TP=b['TP'], FP=b['FP'], delta={k: b[k]-a[k] for k in KEYS}, CI95={k: v['CI95'] for k, v in H.boot(ctx, pa, pbs[s])['metrics'].items() if k in KEYS}); print(s, seeds[s], flush=True)
        x, y = (pbs[s] for s in SEEDS); avg = {i: dict(x[i], c=(np.asarray(x[i]['c'], float)+np.asarray(y[i]['c'], float))/2) for i in x}
        pooled = {k: v for k, v in H.boot(ctx, pa, avg)['metrics'].items() if k in KEYS}; both = all(seeds[s]['passed'] for s in SEEDS)
        status = 'NOT_CONFIRMED' if not both else 'CONFIRMED' if pooled['macro_F1']['CI95'][0] > 0 else 'WEAK'
        write_csv(RF/'METRICS.csv', rows, list(rows[0])); write_csv(RF/'PER_CLASS.csv', per, list(per[0])); write_json(RF/'DECISION.json', dict(at=now(), status=status, seeds=seeds, pooled_new_seeds=pooled)); print(status, pooled, flush=True)


if __name__ == '__main__': main()
