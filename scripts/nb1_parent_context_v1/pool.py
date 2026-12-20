"""NB1-02: full + safe tile1920 pool from train only (exact P0 windows), whole-tile rejection boundary policy."""
from collections import Counter, defaultdict
import numpy as np
from PIL import Image
from .common import *
from scripts.skin_multicondition_v1.recall_recovery import tile_windows
from scripts.skin_multicondition_v1.finetune_data import clipped_targets
from scripts.skin_multicondition_v1.error_analysis import gt_by_image, size_bin


def decoded_size(path):
    with Image.open(path) as im:
        w, h = im.size
        o = im.getexif().get(274, 1)
    return (h, w) if o in (5, 6, 7, 8) else (w, h)


def build():
    tr = read_json(DATA/'coco/train.json')
    gts = gt_by_image(tr)
    groups = {r['parent_image_id']: r['group_id'] for r in read_jsonl(ROOT/'reports/skin_multicondition_v4/virtual_pool.jsonl') if r['kind'] == 'full'}
    pool, excluded = [], []
    for im in sorted(tr['images'], key=lambda i: i['id']):
        pid = im['id']
        src = DATA/im['file_name']
        w, h = decoded_size(src)
        assert (w, h) == (im['width'], im['height']), f'decoded size mismatch {pid}'
        full_rows, bad = clipped_targets(gts[pid], (0, 0, w, h))
        assert not bad and len(full_rows) == len(gts[pid]) and all(abs(r['retained_fraction']-1) < 1e-9 for r in full_rows), f'source geometry issue {pid}'
        common_ = dict(parent_image_id=pid, group_id=groups[pid], source=str(src), source_sha256=sha(src), width=w, height=h)
        pool.append(dict(id=f'full_{pid}', kind='full', window=[0, 0, w, h], annotations=full_rows, empty_unverified_negative=not full_rows, **common_))
        for t, win in enumerate(tile_windows(w, h, 1920)):
            rows, trunc = clipped_targets(gts[pid], win)
            rid = f'tile_{pid}_{t}'
            if trunc:
                excluded.append(dict(id=rid, parent_image_id=pid, window=list(win), reason='GT visible fraction in (0,0.5): whole tile rejected',
                                     truncated=[dict(annotation_id=r['annotation_id'], class_id=r['class_id'], label=LABELS[r['class_id']], visible_fraction=r['retained_fraction']) for r in rows if r['annotation_id'] in trunc],
                                     other_GT_in_tile=len(rows)-len(trunc)))
                continue
            assert all(r['retained_fraction'] >= .5 for r in rows)
            pool.append(dict(id=rid, kind='tile', window=list(win), annotations=rows, empty_unverified_negative=not rows, **common_))
    return tr, gts, pool, excluded


def coverage(tr, pool, excluded):
    images = {i['id']: i for i in tr['images']}
    anns = {a['id']: a for a in tr['annotations']}
    full_ids = {r['annotation_id'] for p in pool if p['kind'] == 'full' for r in p['annotations']}
    tile_ids = {r['annotation_id'] for p in pool if p['kind'] == 'tile' for r in p['annotations']}
    tile_intact = {r['annotation_id'] for p in pool if p['kind'] == 'tile' for r in p['annotations'] if r['retained_fraction'] >= 1-1e-9}
    per = []
    for k, lab in enumerate(LABELS):
        ids = [a for a in anns if anns[a]['category_id'] == k+1]
        par = {anns[a]['image_id'] for a in ids}
        per.append(dict(label=lab, GT=len(ids), full_union_tile=len(set(ids) & (full_ids | tile_ids)), tile_only_GT=len(set(ids) & tile_ids), tile_intact_GT=len(set(ids) & tile_intact),
                        full_only_GT=len(set(ids)-tile_ids), parents=len(par), parents_in_tiles=len({anns[a]['image_id'] for a in set(ids) & tile_ids})))
    ntiles = Counter(p['parent_image_id'] for p in pool if p['kind'] == 'tile')
    allt = Counter(e['parent_image_id'] for e in excluded)
    for p in pool:
        if p['kind'] == 'tile':
            allt[p['parent_image_id']] += 1
    fallback = sorted(pid for pid in images if ntiles[pid] == 0)
    protected_full_only = sorted([dict(annotation_id=a, label=LABELS[anns[a]['category_id']-1], parent_id=anns[a]['image_id'],
                                       size=size_bin([anns[a]['bbox'][0], anns[a]['bbox'][1], anns[a]['bbox'][0]+anns[a]['bbox'][2], anns[a]['bbox'][1]+anns[a]['bbox'][3]], images[anns[a]['image_id']]))
                                  for a in anns if anns[a]['category_id']-1 in PROTECTED and a not in tile_ids], key=lambda r: r['annotation_id'])
    reasons = Counter(LABELS[t['class_id']] for e in excluded for t in e['truncated'])
    return dict(at=now(), parents=len(images), full_views=sum(p['kind'] == 'full' for p in pool), safe_tiles=sum(p['kind'] == 'tile' for p in pool),
                geometric_tiles=sum(allt.values()), excluded_tiles=len(excluded), empty_unverified_negative_tiles=sum(p['kind'] == 'tile' and p['empty_unverified_negative'] for p in pool),
                safe_tiles_per_parent=dict(min=min(ntiles[p] for p in images), median=float(np.median([ntiles[p] for p in images])), max=max(ntiles[p] for p in images),
                                           distribution=dict(sorted(Counter(ntiles[p] for p in images).items()))),
                parents_full_fallback=fallback, parents_pool_lt3=sorted(p for p in images if 0 < ntiles[p] < 3), pool_over_180_tiles=[p for p in images if ntiles[p] > 180],
                per_class=per, full_union_tile_coverage_100=all(r['full_union_tile'] == r['GT'] for r in per), protected_full_only=protected_full_only,
                protected_full_only_counts=dict(Counter(r['label'] for r in protected_full_only)), rejection_trigger_classes=dict(reasons),
                note='Coverage before augmentation; full coverage does not hide that tile-only coverage of protected classes is partial.')


def main():
    assert (CN/'protocol.json').exists() and not (CN/'pool_manifest.jsonl').exists()
    task('NB1-02', 'IN_PROGRESS', 'pool')
    with session('cpu', 'NB1-02_pool'):
        tr, gts, pool, excluded = build()
        cov = coverage(tr, pool, excluded)
        assert cov['full_union_tile_coverage_100'] and not cov['pool_over_180_tiles']
        jsonl(CN/'pool_manifest.jsonl', pool)
        jsonl(RN/'pool_manifest.jsonl', pool)
        jsonl(RN/'excluded_tiles.jsonl', excluded)
        cov['pool_sha256'] = sha(CN/'pool_manifest.jsonl')
        write_json(RN/'coverage.json', cov)
    task('NB1-02', 'DONE', f"{cov['safe_tiles']}/{cov['geometric_tiles']} safe tiles, {cov['excluded_tiles']} rejected whole; fallback parents {len(cov['parents_full_fallback'])}; full∪tile 100%")
    print({k: v for k, v in cov.items() if k not in ('per_class', 'protected_full_only')}, flush=True)
    for r in cov['per_class']:
        print(r, flush=True)


if __name__ == '__main__':
    main()
