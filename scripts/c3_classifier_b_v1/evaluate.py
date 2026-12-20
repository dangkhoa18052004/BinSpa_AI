"""CPU: C3 alone vs C3 + classifier, same matching, same refit threshold search, same gates. Usage: evaluate C4_B C2_A | evaluate B9"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import sys
import numpy as np
from .common import *
import scripts.c3_rf_lr_ab_v1.evaluate as H
assert H.RF == RF and H.UF == UF and H.c3search.RF == RF and H.hsearch.OUT == RF
NB7 = [0, 1, 2, 3, 5, 6, 7]


def fuse(recs, probs, how):
    out = []
    for r in recs:
        q = probs[str(r['image_id'])]; assert len(q) == len(r['predictions']) and np.isfinite(q).all(); pp = []
        for p, v in zip(r['predictions'], q):
            p = dict(p)
            if p['source'] == 'NB2':
                k = p['class_id']; s = p['detector_score']
                if how == 'rename': k = NB7[int(np.argmax(v[NB7]))]; p.update(class_id=k, label=LABELS[k])
                p['detector_score'] = float(np.sqrt(s*(1-v[8] if how == 'filter' else v[k])))
            pp.append(p)
        ix = H.merge_trace(pp)[2] if how == 'rename' else sorted(range(len(pp)), key=lambda i: -pp[i]['detector_score'])
        out.append(dict(r, predictions=[pp[i] for i in ix]))
    return out


def arm(ctx, recs, tag):
    c = H.Cache(ctx.coco, recs); res = H.fit_system(ctx, recs, c, tag); hm = H.held_map(ctx, res)
    return dict(recs=recs, cache=c, hm=hm, score=H.score(ctx, recs, c, hm), feasible=all(res[f['name']]['feasibility']['combined_feasible'] for f in ctx.folds))


def main():
    names = sys.argv[1:]; protocol_check(); ctx = H.Ctx(); recs = read_jsonl(C3_PRED)
    with session('evaluate_'+'_'.join(names), 'CPU') as check:
        A = arm(ctx, recs, 'C3'); m = A['score']['VAL40']['metrics']; assert (m['TP'], m['FP']) == (2022, 2215), 'C3 reference not reproduced'; print('C3 reproduced', flush=True)
        curveA = H.pr_curve(*H.events_light(ctx.coco, recs)); op = m['FP_per_image']; rows, per, dec = [], [], {}
        for n in names:
            z = np.load(UF/f'probs_{n}.npz'); probs = {k: z[k] for k in z.files}; assert sha(UF/f'probs_{n}.npz') == read_json(RF/f'PROBS_{n}.json')['sha256']
            for how in (['rescore', 'filter', 'rename'] if n == 'B9' else ['rescore', 'rename']):
                B = arm(ctx, fuse(recs, probs, how), f'{n}_{how}'); check(); a, b = A['score'], B['score']
                g = H.gates(a['VAL40']['metrics'], b['VAL40']['metrics'], a['VAL40']['AP']['AP50_95'], b['VAL40']['AP']['AP50_95'], a['VAL38']['metrics'], b['VAL38']['metrics'], B['feasible'])
                ci = H.boot(ctx, H.per_image(ctx, A['cache'], A['hm']), H.per_image(ctx, B['cache'], B['hm']))['metrics']; bud = H.at_budget(H.pr_curve(*H.events_light(ctx.coco, B['recs'])), op)
                dec[f'{n}_{how}'] = dict(role='PRIMARY' if (n, how) == ('B9', 'rescore') else 'exploratory', status=H.decide(g), gates=g, CI={k: ci[k] for k in ('recall', 'small_recall', 'precision', 'FP_per_image', 'macro_F1')}, recall_at_C3_FP=bud, C3_recall_at_same_FP=H.at_budget(curveA, op))
                for lab, X in ([('C3', A)] if not rows else [])+[(f'{n}_{how}', B)]:
                    for sc in ctx.scopes:
                        mm, ap = X['score'][sc]['metrics'], X['score'][sc]['AP']; rows.append(dict(H.mrow('C3', lab, sc, 'refit_fit35_held5', mm, ap))); per += [dict(arm=lab, scope=sc, class_id=k, **p) for k, p in enumerate(mm['per_class'])]
                mm = b['VAL40']['metrics']; print(n, how, dec[f'{n}_{how}']['status'], *(f'{k} {mm[k]:.4f} ({mm[k]-m[k]:+.4f})' for k in ('recall', 'small_recall', 'precision', 'FP_per_image', 'macro_F1')), 'TP/FP', mm['TP'], mm['FP'], 'AP50 %.4f' % b['VAL40']['AP']['AP50'], flush=True)
        tag = '_'.join(names); write_csv(RF/f'METRICS_{tag}.csv', rows, list(rows[0])); write_csv(RF/f'PER_CLASS_{tag}.csv', per, list(per[0])); write_json(RF/f'DECISION_{tag}.json', dict(at=now(), results=dec))


if __name__ == '__main__': main()
