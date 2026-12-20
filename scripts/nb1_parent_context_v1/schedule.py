"""NB1-03: full 60-epoch parent-balanced schedule (1 full + 3 context per parent per epoch), microbatch order, augmentation seeds."""
from collections import Counter, defaultdict
import numpy as np
from .common import *


def seed_of(epoch, position):
    return int(np.random.SeedSequence([SEED, epoch, position]).generate_state(1)[0])


def generate(pool):
    rng = np.random.default_rng(SEED)
    rows = {r['id']: r for r in pool}
    full = {r['parent_image_id']: r['id'] for r in pool if r['kind'] == 'full'}
    tiles = defaultdict(list)
    for r in pool:
        if r['kind'] == 'tile':
            tiles[r['parent_image_id']].append(r['id'])
    parents = sorted(full)
    assert len(parents) == 190
    tie = {t: int(i) for i, t in enumerate(rng.permutation(sorted(rows)))}  # seeded tie order over all views
    count = Counter()
    ctx_exposure = Counter()  # protected annotation -> context exposures
    prot = {t: [a['annotation_id'] for a in rows[t]['annotations'] if a['class_id'] in PROTECTED] for p in parents for t in tiles[p]}
    order = []
    repairs = 0
    for e in range(EPOCHS):
        picks = {}
        for p in parents:
            if not tiles[p]:
                picks[p] = [(full[p], 'FULL_FALLBACK_NO_SAFE_TILE')]*3
                continue
            chosen = []
            for s in range(3):
                cands = [t for t in tiles[p] if t not in chosen] if len(tiles[p]) >= 3 else list(tiles[p])
                def key(t):
                    pa = prot[t]
                    pk = (0, min(ctx_exposure[a] for a in pa)) if pa else (1, 0)
                    unseen = sum(ctx_exposure[a] == 0 for a in pa)
                    return (count[t], pk, -unseen, tie[t], t)
                t = min(cands, key=key)
                chosen.append(t)
                count[t] += 1
                for a in prot[t]:
                    ctx_exposure[a] += 1
            picks[p] = [(t, 'context') for t in chosen]
        passes = [list(rng.permutation(parents)) for _ in range(4)]
        for a, b in [(0, 1), (2, 3)]:
            for j in range(190):
                k = 1
                while passes[b][j] == passes[a][j]:
                    passes[b][j], passes[b][(j+k) % 190] = passes[b][(j+k) % 190], passes[b][j]
                    k += 1
                    repairs += 1
        for j in range(190):
            for slot in range(4):
                p = int(passes[slot][j])
                vid, tag = (full[p], 'full') if slot == 0 else picks[p][slot-1]
                pos = len(order) % 760
                order.append(dict(epoch=e+1, position=pos, microbatch=pos//2, update=pos//8, parent_id=p, slot=slot, view_id=vid, view_kind=rows[vid]['kind'],
                                  tag=tag, augmentation_seed=seed_of(e+1, pos), affine_candidate=rows[vid]['kind'] == 'full'))
    return order, repairs, count


def audit(pool, order, count):
    rows = {r['id']: r for r in pool}
    tr = read_json(DATA/'coco/train.json')
    anns = {a['id']: a for a in tr['annotations']}
    group = {r['parent_image_id']: r['group_id'] for r in pool}
    exp = {v: Counter() for v in ['full', 'context']}
    for o in order:
        v = 'full' if o['slot'] == 0 else 'context'
        for a in rows[o['view_id']]['annotations']:
            exp[v][a['annotation_id']] += 1
    out = []
    for v in ['full', 'context', 'all']:
        for k, lab in enumerate(LABELS):
            ids = [a for a in anns if anns[a]['category_id'] == k+1]
            e = [(exp['full'][a]+exp['context'][a]) if v == 'all' else exp[v][a] for a in ids]
            par, grp = Counter(), Counter()
            for a, x in zip(ids, e):
                par[anns[a]['image_id']] += x
                grp[group[anns[a]['image_id']]] += x
            tot = sum(e)
            out.append(dict(view=v, label=lab, GT=len(ids), unique_GT_seen=sum(x > 0 for x in e), exposures=tot, per_GT_median=float(np.median(e)), p10=float(np.quantile(e, .1)),
                            p90=float(np.quantile(e, .9)), max=int(max(e)), parents_seen=sum(x > 0 for x in par.values()), groups_seen=sum(x > 0 for x in grp.values()),
                            top5_parent_share=sum(sorted(par.values(), reverse=True)[:5])/tot if tot else None, max_group_share=max(grp.values())/tot if tot else None))
    # tile usage
    tiles = defaultdict(list)
    for r in pool:
        if r['kind'] == 'tile':
            tiles[r['parent_image_id']].append(r['id'])
    appear = defaultdict(list)
    for o in order:
        if o['view_kind'] == 'tile':
            appear[o['view_id']].append(o['epoch'])
    spread = [max(count[t] for t in ts)-min(count[t] for t in ts) for ts in tiles.values() if ts]
    gaps = [max(np.diff(sorted(set(v)))) if len(set(v)) > 1 else 0 for v in appear.values()]
    every_tile = all(count[r['id']] > 0 for r in pool if r['kind'] == 'tile')
    return out, dict(tile_usage_spread_within_parent_max=int(max(spread)), tile_usage_min=int(min(count[r['id']] for r in pool if r['kind'] == 'tile')),
                     tile_usage_max=int(max(count[r['id']] for r in pool if r['kind'] == 'tile')), max_gap_epochs=int(max(gaps)), median_gap_epochs=float(np.median(gaps)),
                     every_safe_tile_used=every_tile, fallback_inputs=sum(o['tag'] == 'FULL_FALLBACK_NO_SAFE_TILE' for o in order),
                     repeated_tile_within_epoch_inputs=sum(1 for e in range(1, EPOCHS+1) for p, c in Counter((o['parent_id'], o['view_id']) for o in order if o['epoch'] == e and o['slot'] > 0 and o['view_kind'] == 'tile').items() if c > 1))


def main():
    assert (CN/'pool_manifest.jsonl').exists() and not (CN/'sample_order.jsonl').exists()
    task('NB1-03', 'IN_PROGRESS', 'schedule')
    with session('cpu', 'NB1-03_schedule'):
        pool = read_jsonl(CN/'pool_manifest.jsonl')
        order, repairs, count = generate(pool)
        again, _, _ = generate(pool)
        assert order == again, 'schedule not reproducible'
        n = len(order)
        per_epoch = Counter(o['epoch'] for o in order)
        assert n == 45600 and all(v == 760 for v in per_epoch.values())
        assert all(Counter(o['parent_id'] for o in order if o['epoch'] == e) == Counter({p: 4 for p in {o['parent_id'] for o in order}}) for e in range(1, EPOCHS+1))
        assert sum(o['slot'] == 0 for o in order) == 11400 and sum(o['slot'] > 0 for o in order) == 34200
        mb = defaultdict(list)
        for i, o in enumerate(order):
            mb[i//2].append(o['parent_id'])
        same_parent_mb = sum(len(set(v)) < 2 for v in mb.values())
        jsonl(CN/'sample_order.jsonl', order)
        rows, summ = audit(pool, order, count)
        write_csv(RN/'sampling_audit.csv', rows, list(rows[0]))
        summ.update(inputs=n, microbatches=len(mb), updates=n//8, full_slots=11400, context_slots=34200, unique_parents=190,
                    unique_groups=len({r['group_id'] for r in pool}), same_parent_microbatches=same_parent_mb, collision_repairs=repairs, reproducible=True,
                    note='45,600 inputs are not 45,600 independent images: 190 parents, inferred groups are not patients.')
        write_json(RN/'sampling_summary.json', summ)
        write_json(RN/'sampling_lock.json', dict(at=now(), order_sha256=sha(CN/'sample_order.jsonl'), pool_sha256=sha(CN/'pool_manifest.jsonl'), protocol_sha256=sha(CN/'protocol.json'), seed=SEED, code=code_hashes(), **summ))
    task('NB1-03', 'DONE', f"45600 inputs, 5700 updates; 4 inputs/parent/epoch; same-parent microbatches {same_parent_mb}; every safe tile used {summ['every_safe_tile_used']}")
    print(summ, flush=True)


if __name__ == '__main__':
    main()
