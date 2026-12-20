"""D-02 lock design rules (before any new pool exists); D-03 build the candidate pool = old 931 safe P0 tiles + shifted 1920 windows.
Train labels only. Same boundary policy as NB1 (any GT visible in (0, 0.5) rejects the whole window; GT >= 0.5 kept with clipped box)."""
import sys
from collections import Counter
import numpy as np
from .common import *
from scripts.skin_multicondition_v1.finetune_data import clipped_targets
from scripts.skin_multicondition_v1.error_analysis import gt_by_image

RULES = dict(
    version='shifted_context_v1', data='train190 labels only (datasets/skin_multicondition_v1/coco/train.json); no val/test labels; no model inference',
    window=dict(size=TILE, inside_image=True, padding=False, resize='unchanged NB1 data.py: long side 1280 ceil INTER_LINEAR + square letterbox 1280 pad 114, no affine for context'),
    keep_old=dict(rule='all 931 safe P0 tiles of the NB1 pool kept unchanged (same ids, windows, annotations); full views unchanged'),
    candidates=dict(grid='per parent: x0 in {0,64,128,...} U {W-1920}, y0 in {0,64,...} U {H-1920}; independent of GT positions', max_per_parent='grid size (<= ~1100 for 3448x4600)',
                    per_GT='a candidate can count for a GT only if the GT is fully inside (retained = 1); valid candidates per GT are reported, not capped further'),
    boundary=dict(rule='reject window if any train GT has visible fraction in (0, 0.5) (identical to NB1 clipped_targets policy); GT with visible >= 0.5 kept with clipped box; no per-label deletion, no ignore region'),
    border='windows never extend past the image; image borders do not cut GT', large_GT='GT with a side > 1920 cannot be a target (reported; expected 0)',
    duplicates='reject candidate if IoU >= 0.85 with any old safe tile or already selected window of the same parent (exact duplicates included)',
    target='GT not present (visible >= 0.5) in any old safe tile or already selected window of the parent',
    selection=dict(greedy='per parent, repeat: pick the valid candidate maximizing the lexicographic score (newly covered nodule+hypertrophic, newly covered atrophic+melasma, newly covered other classes, -clipped GT count in window), counting only GT fully inside the window',
                   tie_break='smallest (y0, x0)', stop='no candidate covers a new target GT, or 8 new windows for the parent, or 20 tiles total for the parent', empty='never add a window without new GT'),
    caps=dict(new_windows_per_parent=8, tiles_per_parent_total=20, reason='3 context slots x 60 epochs = 180 slots per parent: every tile >= 9 uses; bounded dilution'),
    schedule='scripts/nb1_parent_context_v1/schedule.generate unchanged (seed 2026; least-used rotation, protected-exposure tie-break; position-wise interleave; augmentation seed SeedSequence(2026, epoch, position)); budget 190 parents, 1 full + 3 context per parent per epoch, 60 epochs, 45,600 inputs, microbatch 2 x accumulation 4',
    promising_criteria=dict(protected='nodule and hypertrophic context-unique GT increase vs old', no_loss='no class and no tiny loses context-unique GT (annotation-level lost list empty)',
                            labels='clipped-GT fraction among tile annotations <= 1.25 x old', concentration='top-10 parent share of nodule/hypertrophic context exposures <= old + 0.10',
                            repetition='min tile use >= 9; full fallback parents not increased',
                            status=['DATA_DESIGN_PROMISING if all criteria hold', 'DATA_DESIGN_TRADEOFF if protected coverage increases but any other criterion fails (listed)', 'NO_FEASIBLE_IMPROVEMENT if nodule and hypertrophic do not increase']),
    not_done=['no training/dry-run/inference', 'no loss/ignore/augmentation change', 'no label edits', 'boundary policy not relaxed in this design'])


def lock_rules():
    assert not (CD/'design_rules.json').exists() and not (CD/'pool_manifest.jsonl').exists()
    write_json(CD/'design_rules.json', dict(at=now(), **RULES))
    write_json(RD/'design_lock.json', dict(at=now(), rules_sha256=sha(CD/'design_rules.json'), pool_exists=False, code={p.name: sha(p) for p in CODE.glob('*.py')}))
    task('D-02', 'DONE', f"configs/{VERSION}/design_rules.json sha {sha(CD/'design_rules.json')[:12]} (locked before pool)")


def axis(L):
    if L <= TILE:
        return [0]
    s = list(range(0, L-TILE+1, 64))
    if s[-1] != L-TILE:
        s.append(L-TILE)
    return s


def vis_matrix(wins, boxes):
    """visible fraction of each GT (N) in each window (M): M x N."""
    w = np.asarray(wins, float)[:, None, :]
    b = boxes[None, :, :]
    iw = np.clip(np.minimum(w[..., 2], b[..., 2])-np.maximum(w[..., 0], b[..., 0]), 0, None)
    ih = np.clip(np.minimum(w[..., 3], b[..., 3])-np.maximum(w[..., 1], b[..., 1]), 0, None)
    area = (b[..., 2]-b[..., 0])*(b[..., 3]-b[..., 1])
    return iw*ih/area


def iou(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float).reshape(-1, 4)
    iw = np.clip(np.minimum(a[2], b[:, 2])-np.maximum(a[0], b[:, 0]), 0, None)
    ih = np.clip(np.minimum(a[3], b[:, 3])-np.maximum(a[1], b[:, 1]), 0, None)
    inter = iw*ih
    return inter/((a[2]-a[0])*(a[3]-a[1])+(b[:, 2]-b[:, 0])*(b[:, 3]-b[:, 1])-inter)


def build():
    rules = read_json(CD/'design_rules.json')
    assert sha(CD/'design_rules.json') == read_json(RD/'design_lock.json')['rules_sha256']
    caps = rules['caps']
    tr = read_json(DATA/'coco/train.json')
    gts = gt_by_image(tr)
    old = read_jsonl(OLD_POOL)
    new_rows, trace = [], []
    per_gt_candidates = {}
    tier = lambda c: 0 if c in (4, 7) else 1 if c in (5, 6) else 2
    for im in sorted(tr['images'], key=lambda i: i['id']):
        pid, W, H = im['id'], im['width'], im['height']
        g = gts[pid]
        boxes = np.array([x['box'] for x in g], float)
        cls = np.array([x['cls'] for x in g])
        ids = np.array([x['ann_id'] for x in g])
        tiers = np.array([tier(c) for c in cls])
        large = [int(i) for i, b in zip(ids, boxes) if max(b[2]-b[0], b[3]-b[1]) > TILE]
        oldt = [r for r in old if r['parent_image_id'] == pid and r['kind'] == 'tile']
        kept_w = [r['window'] for r in oldt]
        covered = np.zeros(len(g), bool)
        if kept_w:
            covered |= (vis_matrix(kept_w, boxes) >= .5).any(0)
        cand = [(x0, y0, x0+min(TILE, W), y0+min(TILE, H)) for y0 in axis(H) for x0 in axis(W)]
        V = vis_matrix(cand, boxes)
        valid = ~((V > 0) & (V < .5)).any(1)
        intact = V >= 1-1e-9
        clipped = ((V >= .5) & (V < 1-1e-9)).sum(1)
        vi = np.where(valid)[0]
        for j, i in enumerate(ids):
            per_gt_candidates[int(i)] = int(intact[vi, j].sum())
        chosen = []
        ok = vi.copy()
        while len(chosen) < caps['new_windows_per_parent'] and len(kept_w)+len(chosen) < caps['tiles_per_parent_total'] and len(ok):
            newc = intact[ok] & ~covered[None, :]
            score = np.stack([newc[:, tiers == t].sum(1) for t in (0, 1, 2)], 1)
            total = score.sum(1)
            if total.max() == 0:
                break
            keys = [(-score[k, 0], -score[k, 1], -score[k, 2], int(clipped[ok[k]]), cand[ok[k]][1], cand[ok[k]][0]) for k in range(len(ok)) if total[k] > 0]
            idx = [k for k in range(len(ok)) if total[k] > 0]
            best = idx[min(range(len(idx)), key=lambda q: keys[q])]
            c = ok[best]
            win = cand[c]
            chosen.append(win)
            covered |= V[c] >= .5
            trace.append(dict(parent_id=pid, window=list(win), new_tier0=int(score[best, 0]), new_tier1=int(score[best, 1]), new_tier2=int(score[best, 2]), clipped=int(clipped[c])))
            allw = kept_w+chosen
            ok = np.array([k for k in ok if iou(cand[k], allw).max() < .85], dtype=int)
        for k, win in enumerate(chosen):
            rows, trunc = clipped_targets(g, win)
            assert not trunc and all(r['retained_fraction'] >= .5 for r in rows)
            new_rows.append(dict(id=f'shift_{pid}_{k}', kind='tile', origin='shifted_v1', window=list(win), annotations=rows, empty_unverified_negative=not rows,
                                 parent_image_id=pid, group_id=oldt[0]['group_id'] if oldt else next(r['group_id'] for r in old if r['parent_image_id'] == pid),
                                 source=next(r['source'] for r in old if r['parent_image_id'] == pid), source_sha256=next(r['source_sha256'] for r in old if r['parent_image_id'] == pid), width=W, height=H))
        if large:
            trace.append(dict(parent_id=pid, large_GT_not_targetable=large))
    pool = []
    for pid in sorted({r['parent_image_id'] for r in old}):
        pool += [dict(r, origin=r.get('origin', 'P0_grid' if r['kind'] == 'tile' else 'full')) for r in old if r['parent_image_id'] == pid]
        pool += [r for r in new_rows if r['parent_image_id'] == pid]
    return pool, trace, per_gt_candidates


def main():
    if sys.argv[1:] == ['rules']:
        lock_rules()
        return
    protected_check()
    task('D-03', 'IN_PROGRESS', 'pool')
    with session('D-03_pool'):
        pool, trace, pgc = build()
        jsonl(CD/'pool_manifest.jsonl', pool)
        jsonl(RD/'selection_trace.jsonl', trace)
        write_json(RD/'candidates_per_GT.json', dict(at=now(), valid_intact_candidates_per_GT=pgc, GT_with_zero_candidates=sum(v == 0 for v in pgc.values())))
        n_new = sum(r.get('origin') == 'shifted_v1' for r in pool)
        write_json(RD/'design_lock.json', dict(read_json(RD/'design_lock.json'), pool_sha256=sha(CD/'pool_manifest.jsonl'), pool_exists=True, new_windows=n_new, pool_built_at=now()))
    task('D-03', 'DONE', f"configs/{VERSION}/pool_manifest.jsonl: {len(pool)} views ({n_new} shifted windows added to 190 full + 931 P0 tiles)")
    print('POOL', len(pool), n_new, Counter(r['parent_image_id'] for r in pool if r.get('origin') == 'shifted_v1').most_common(3), flush=True)


if __name__ == '__main__':
    main()
