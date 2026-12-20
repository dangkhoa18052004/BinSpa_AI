"""Seeded copy of scripts/nb1_parent_context_v1/schedule.py: seed_of/generate take an explicit seed instead of the module constant SEED=2026.
Tile-selection logic, protected tie-break, interleave, collision repair and per-input seed rule are textually unchanged (only SEED -> seed).
Proof obligation (prepare.py schedule): generate(pool, 2026) must reproduce configs/ft2_shifted_context_v1/sample_order.jsonl byte-for-byte."""
from collections import Counter, defaultdict
import numpy as np
from scripts.nb1_parent_context_v1.common import PROTECTED, EPOCHS


def seed_of(epoch, position, seed):
    return int(np.random.SeedSequence([seed, epoch, position]).generate_state(1)[0])


def generate(pool, seed):
    rng = np.random.default_rng(seed)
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
                                  tag=tag, augmentation_seed=seed_of(e+1, pos, seed), affine_candidate=rows[vid]['kind'] == 'full'))
    return order, repairs, count
