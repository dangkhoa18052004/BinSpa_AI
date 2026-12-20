"""D-00 preflight/protected files; D-01 reproduce current NB1/FT1 coverage and export per-annotation table with reasons."""
from collections import Counter, defaultdict
from .common import *
from .coverage import train_index, per_annotation, summarize
from scripts.skin_multicondition_v1.recall_recovery import tile_windows


def preflight():
    for p in [RD, CD]:
        p.mkdir(parents=True, exist_ok=True)
    assert not (RD/'protected_files.json').exists()
    hashes = {}
    user = ['README.md', 'api/demo.html', 'scripts/evaluation_v2/display_policy.py', 'scripts/phase2/tiered_pipeline.py', 'tests/test_api_tiered.py']
    for root in [NB1C, NB1R, ROOT/'scripts/nb1_parent_context_v1', FT1R, ROOT/'configs/b0_ft_nb1_v1', ROOT/'scripts/b0_ft_nb1_v1', ROOT/'reports/b0_nb1_class_routing_v1',
                 ROOT/'configs/b0_nb1_class_routing_v1', ROOT/'reports/c1_verification_v1', ROOT/'models/candidates', ROOT/'api']:
        for p in root.rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts and p.suffix not in ('.tmp', '.lock', '.pyc') and str(p.relative_to(ROOT)).replace('\\', '/') not in user:
                hashes[str(p)] = sha(p)
    for p in [ROOT/'runs/b0_ft_nb1_v1/train/final_EMA.pt', ROOT/'runs/nb1_parent_context_v1/train/final_EMA.pt', DATA/'coco/train.json', DATA/'coco/val.json', DATA/'coco/test.json']:
        hashes[str(p)] = sha(p)
    write_json(RD/'protected_files.json', dict(at=now(), hashes=hashes, user_in_progress_not_asserted={str(ROOT/f): sha(ROOT/f) for f in user}))
    git = command(['git', 'status', '--porcelain'])['stdout'].splitlines()
    write_json(RD/'preflight.json', dict(at=now(), read=['reports/b0_ft_nb1_v1/FINAL_REPORT.md', 'reports/b0_ft_nb1_v1/NEXT_ACTION.md', 'reports/b0_ft_nb1_v1/coverage_audit.json',
                                                       'configs/nb1_parent_context_v1/{pool_manifest,sample_order}.jsonl', 'scripts/nb1_parent_context_v1/{pool,schedule,data,checks}.py',
                                                       'scripts/skin_multicondition_v1/{finetune_data.clipped_targets,recall_recovery.tile_windows}'],
                                         old_pool_sha256=sha(OLD_POOL), old_order_sha256=sha(OLD_ORDER), git_status=git, protected=len(hashes), training=False, inference=False, val_test_used=False,
                                         storage=storage(), limits=LIMITS))
    assert sha(OLD_POOL) == OLD_POOL_SHA and sha(OLD_ORDER) == OLD_ORDER_SHA
    task('D-00', 'DONE', f'preflight.json, protected_files.json ({len(hashes)}); old pool/order hashes verified')


def reasons(pool, ims, anns):
    """Why a GT has no context tile in the old pool (P0 geometric tiles, same boundary policy)."""
    excluded = {e['id']: e for e in read_jsonl(NB1R/'excluded_tiles.jsonl')}
    safe = {r['id'] for r in pool if r['kind'] == 'tile'}
    ntiles = Counter(r['parent_image_id'] for r in pool if r['kind'] == 'tile')
    out = {}
    for i, a in anns.items():
        im = ims[a['image_id']]
        x, y, w, h = a['bbox']
        b = [x, y, x+w, y+h]
        cont, rej, blockers = [], [], Counter()
        for t, (x0, y0, x1, y1) in enumerate(tile_windows(im['width'], im['height'], TILE)):
            cw, ch = min(b[2], x1)-max(b[0], x0), min(b[3], y1)-max(b[1], y0)
            if cw <= 0 or ch <= 0 or cw*ch/(w*h) < .5:
                continue
            tid = f"tile_{a['image_id']}_{t}"
            cont.append(tid)
            if tid in excluded:
                rej.append(tid)
                for tr in excluded[tid]['truncated']:
                    if tr['annotation_id'] != i:
                        blockers[tr['label']] += 1
                    else:
                        blockers['self_truncated_elsewhere'] += 0
        if ntiles[a['image_id']] == 0:
            r = 'parent_full_fallback_no_safe_tile'
        elif not cont:
            r = 'not_ge50pct_inside_any_P0_tile'
        elif len(rej) == len(cont):
            r = 'all_containing_P0_tiles_rejected_by_boundary_cut'
        else:
            r = 'in_safe_tile'
        out[i] = dict(reason=r, P0_tiles_containing=len(cont), P0_tiles_rejected=len(rej), blocking_classes=';'.join(f'{k}:{v}' for k, v in blockers.most_common() if v))
    return out


def main():
    preflight()
    task('D-01', 'IN_PROGRESS', 'reproduce')
    with session('D-01_reproduce'):
        pool, order = read_jsonl(OLD_POOL), read_jsonl(OLD_ORDER)
        tr, ims, anns, groups = train_index()
        per = per_annotation(pool, order, ims, anns, groups)
        rs = reasons(pool, ims, anns)
        rows, struct = summarize(per, pool, order)
        cov = read_json(NB1R/'coverage.json')
        excl = read_jsonl(NB1R/'excluded_tiles.jsonl')
        use = Counter(o['view_id'] for o in order if o['view_kind'] == 'tile')
        nod = next(r for r in rows if r['label'] == 'nodule')
        hyp = next(r for r in rows if r['label'] == 'hypertrophic_scar')
        checks = dict(nodule_context=(nod['context_unique'], nod['GT']), hypertrophic_context=(hyp['context_unique'], hyp['GT']), excluded_tiles=(len(excl), cov['geometric_tiles']),
                      tile_use_range=(min(use.values()), max(use.values())))
        ok = checks['nodule_context'] == (70, 143) and checks['hypertrophic_context'] == (263, 520) and checks['excluded_tiles'] == (869, 1800) and checks['tile_use_range'] == (15, 180)
        table = []
        for i in sorted(per):
            v = dict(per[i])
            v.update(rs[i])
            if v['seen_in_context']:
                v['reason'] = 'seen_in_context'
            table.append(v)
        write_csv(RD/'old_GT_coverage.csv', table, list(table[0]))
        write_json(RD/'old_coverage_reproduction.json', dict(at=now(), checks=checks, all_match_plan=ok, per_class=rows, structure=struct,
                                                             reasons_full_only=dict(Counter(f"{v['label']}|{v['reason']}" for v in table if v['status'] == 'full_only')),
                                                             note='context = tile views in context slots only; FULL_FALLBACK context inputs counted separately'))
    task('D-01', 'DONE' if ok else 'BLOCKED', f"old_coverage_reproduction.json (nodule {checks['nodule_context']}, hypertrophic {checks['hypertrophic_context']}, excluded {checks['excluded_tiles']}, tile use {checks['tile_use_range']}); old_GT_coverage.csv")
    print(checks, ok, flush=True)
    for r in rows:
        print(r['label'], r['context_unique'], r['GT'], r['full_only'], flush=True)


if __name__ == '__main__':
    main()
