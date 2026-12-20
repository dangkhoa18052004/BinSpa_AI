"""Pool preparation + parity QA (CPU). Arm A = RR pool unchanged (190 full + 928 tile1920, images read in place).
Arm B = A + the 464 shift_* windows of configs/ft2_shifted_context_v1/pool_manifest.jsonl, cropped pixel-exact from the source
JPEG (same reader as the RR pool builder) and written as PNG under runs/c2_b0_context_ab_v1/data/shift_images.
Labels of BOTH arms are written to this round's own label dirs (byte-identical to RR for old views) so that Ultralytics
label caches are created only here; historical dataset folders are never written.

  python -m scripts.c2_b0_context_ab_v1.prepare
"""
import os
from collections import Counter
import cv2
import numpy as np
from scripts.skin_multicondition_v1.recall_recovery import read_bgr
from scripts.skin_multicondition_v1.finetune_data import clipped_targets
from scripts.skin_multicondition_v1.error_analysis import gt_by_image
from .common import *

D = UF/'data'
SHIFT_DIR = D/'shift_images'


def label_text(row):
    x0, y0, x1, y1 = row['window']
    w, h = x1-x0, y1-y0
    lines = []
    for b in row['annotations']:
        x, y, xx, yy = b['tile_box']
        lines.append(f"{b['class_id']} {(x+xx)/2/w:.10f} {(y+yy)/2/h:.10f} {(xx-x)/w:.10f} {(yy-y)/h:.10f}")
    return '\n'.join(lines)+'\n'


def label_bytes(row):
    """RR labels were written with Path.write_text on Windows (newline translation -> CRLF); reproduce the exact bytes."""
    return label_text(row).replace('\n', '\r\n').encode()


def norm(p):
    return str(p).replace('/', os.sep)


def main():
    with session('cpu', 'prepare_pools'):
        assert sha(RR_POOL) == RR_POOL_SHA
        rr = read_jsonl(RR_POOL)
        ft2 = read_jsonl(FT2_POOL)
        coco = read_json(TRAIN)
        ims = {i['id']: i for i in coco['images']}
        gts = gt_by_image(coco)
        qa = dict(at=now(), RR_pool_sha256=sha(RR_POOL), FT2_pool_sha256=sha(FT2_POOL))
        kinds = Counter(r['kind'] for r in rr)
        qa['RR_counts'] = dict(kinds)
        assert kinds == {'full': 190, 'tile': 928}
        shift = [r for r in ft2 if r['id'].startswith('shift_')]
        assert len(shift) == 464 and all(r['kind'] == 'tile' and r.get('origin') == 'shifted_v1' for r in shift)
        # --- old views: RR tiles vs FT2 P0 tiles matched by (parent, window); IDs are numbered differently in the two
        # manifests (RR counts the full view as window 0), so ID equality is NOT used. The 3 extra P0 tiles are empty.
        fw = {(r['parent_image_id'], tuple(r['window'])): r for r in ft2 if r['id'].startswith('tile_')}
        rr_w = {(r['parent_image_id'], tuple(r['window'])) for r in rr if r['kind'] == 'tile'}
        tile_match = []
        for r in rr:
            if r['kind'] == 'tile':
                o = fw.get((r['parent_image_id'], tuple(r['window'])))
                tile_match.append(o is not None and [a['annotation_id'] for a in o['annotations']] == [a['annotation_id'] for a in r['annotations']])
        extra = [r for k, r in fw.items() if k not in rr_w]
        qa['old_tiles_equal_in_FT2_manifest_by_window'] = f'{sum(tile_match)}/{len(tile_match)}'
        qa['id_numbering_note'] = 'RR tile_<parent>_<n> counts the full view as n=0; FT2 P0 tile ids are offset by one. Matching by window.'
        qa['P0_extra_tiles_not_used'] = [dict(id=r['id'], annotations=len(r['annotations']), empty_unverified_negative=r.get('empty_unverified_negative')) for r in extra]
        assert all(tile_match) and len(extra) == 3 and all(not r['annotations'] for r in extra)
        # --- shift windows: label parity from coco train GT (boundary policy), source hash, pixel crop
        SHIFT_DIR.mkdir(parents=True, exist_ok=True)
        src_cache, label_ok, bound_ok, src_ok, pix_ok, ids_ok = {}, 0, 0, 0, 0, 0
        shift_rows = []
        by_parent = {}
        for r in shift:
            by_parent.setdefault(r['parent_image_id'], []).append(r)
        for pid, rows in sorted(by_parent.items()):
            im = ims[pid]
            src = DATA/im['file_name']
            assert norm(src) == norm(rows[0]['source'])
            if sha(src) == rows[0]['source_sha256']:
                src_ok += len(rows)
            img = read_bgr(src)
            assert [img.shape[1], img.shape[0]] == [im['width'], im['height']] == [rows[0]['width'], rows[0]['height']]
            for r in rows:
                x0, y0, x1, y1 = r['window']
                boxes, bad = clipped_targets(gts[pid], r['window'])
                same = [(b['annotation_id'], b['class_id'], [round(v, 6) for v in b['tile_box']]) for b in boxes] == \
                       [(a['annotation_id'], a['class_id'], [round(v, 6) for v in a['tile_box']]) for a in r['annotations']]
                label_ok += same
                bound_ok += (not bad) and bool(boxes) and all(a['retained_fraction'] >= .5 for a in r['annotations'])
                ids_ok += r['id'] == f"shift_{pid}_{r['id'].split('_')[-1]}"
                crop = np.ascontiguousarray(img[y0:y1, x0:x1])
                assert crop.shape[:2] == (y1-y0, x1-x0) == (1920, 1920)
                out = SHIFT_DIR/f"{r['id']}.png"
                if not out.exists():
                    cv2.imwrite(str(out), crop)
                back = cv2.imread(str(out))
                pix_ok += back is not None and back.shape == crop.shape and np.array_equal(back, crop)
                shift_rows.append(dict(id=r['id'], kind='tile', origin='shifted_v1', parent_image_id=pid, group_id=r['group_id'], window=r['window'],
                                       image=norm(out), annotations=r['annotations'], source_sha256=r['source_sha256'], png_sha256=sha(out)))
        qa['shift'] = dict(windows=len(shift), parents=len(by_parent), source_sha_ok=src_ok, labels_equal_recomputed_from_coco=label_ok,
                           boundary_policy_ok=bound_ok, id_pattern_ok=ids_ok, png_pixel_exact_vs_source_crop=pix_ok,
                           size=[1920, 1920], annotations=sum(len(r['annotations']) for r in shift),
                           class_counts=dict(Counter(LABELS[a['class_id']] for r in shift for a in r['annotations'])))
        assert src_ok == label_ok == bound_ok == pix_ok == ids_ok == 464
        # --- old views: RR PNG pixels == source crop (every view), labels regenerated == RR label bytes
        old_pix, old_lab = 0, 0
        for pid in sorted({r['parent_image_id'] for r in rr}):
            img = read_bgr(DATA/ims[pid]['file_name'])
            for r in [x for x in rr if x['parent_image_id'] == pid]:
                x0, y0, x1, y1 = r['window']
                old = cv2.imread(r['file'])
                old_pix += old is not None and np.array_equal(old, img[y0:y1, x0:x1])
                lab = Path(r['file'].replace(f'{os.sep}images{os.sep}', f'{os.sep}labels{os.sep}')).with_suffix('.txt')
                old_lab += lab.read_bytes() == label_bytes(r)
        qa['old_views'] = dict(views=len(rr), png_pixel_exact_vs_source_crop=old_pix, label_bytes_equal_regenerated=old_lab)
        assert old_pix == old_lab == len(rr)
        # --- arm manifests, label dirs, lists, data.yaml
        val = read_json(VAL)
        val_imgs = [norm(DATA/i['file_name']) for i in sorted(val['images'], key=lambda i: i['id'])]
        A = [dict(id=r['id'], kind=r['kind'], origin='RR', parent_image_id=r['parent_image_id'], group_id=r['group_id'], window=r['window'],
                  image=norm(r['file']), annotations=r['annotations'], source_sha256=r['source_sha256']) for r in rr]
        arms = dict(A=A, B=A+shift_rows)
        for arm, rows in arms.items():
            ad = D/arm
            (ad/'labels/train').mkdir(parents=True, exist_ok=True)
            (ad/'labels/val').mkdir(parents=True, exist_ok=True)
            for r in rows:
                lp = ad/'labels/train'/f"{r['id']}.txt"
                lp.write_text(label_text(r), encoding='utf-8', newline='\n')
                r['label'] = norm(lp)
            for p in val_imgs:
                src = DATA/'yolo/labels/val'/(Path(p).stem+'.txt')
                (ad/'labels/val'/src.name).write_bytes(src.read_bytes())
            jsonl(ad/'manifest.jsonl', rows)
            (ad/'train.txt').write_text('\n'.join(r['image'] for r in rows)+'\n', encoding='utf-8')
            (ad/'val.txt').write_text('\n'.join(val_imgs)+'\n', encoding='utf-8')
            import yaml
            (ad/'data.yaml').write_text(yaml.safe_dump(dict(path=str(ad), train=str(ad/'train.txt'), val=str(ad/'val.txt'), names=dict(enumerate(LABELS)), nc=8),
                                                       sort_keys=False), encoding='utf-8')
            cnt = Counter(r['kind'] for r in rows)
            qa[f'arm_{arm}'] = dict(views=len(rows), kinds=dict(cnt), origins=dict(Counter(r['origin'] for r in rows)),
                                    tile_parents=len({r['parent_image_id'] for r in rows if r['kind'] == 'tile'}),
                                    manifest_sha256=sha(ad/'manifest.jsonl'), train_txt_sha256=sha(ad/'train.txt'), data_yaml_sha256=sha(ad/'data.yaml'),
                                    label_dir_digest=dir_listing_digest(ad/'labels'))
        assert qa['arm_A']['kinds'] == {'full': 190, 'tile': 928} and qa['arm_B']['kinds'] == {'full': 190, 'tile': 1392}
        # RR train.txt order equals arm A order up to sorting (Ultralytics sorts im_files)
        rr_list = sorted(norm(x) for x in (RR_DIR/'train.txt').read_text().split())
        qa['arm_A_sorted_files_equal_RR_train_txt'] = sorted(r['image'] for r in A) == rr_list
        assert qa['arm_A_sorted_files_equal_RR_train_txt']
        qa['status'] = 'PASS'
        qa['storage'] = storage()
        write_json(RF/'pool_qa.json', qa)
        print('POOL QA PASS', qa['shift'], qa['old_views'], flush=True)


if __name__ == '__main__':
    main()
