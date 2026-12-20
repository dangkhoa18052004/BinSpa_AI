"""Audit author LabelMe, reconcile mirror, inherit split and export from one manifest.

Run: python -m scripts.skin_multicondition_v1.data.build
Refuses to overwrite an existing dataset. Source coordinates are encoded-image pixels;
non-identity EXIF is quarantined rather than silently rotating only one side.
"""
import base64
import csv
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image
from scipy.optimize import linear_sum_assignment

from ..common import ROOT, DATA, REPORT, CONFIG, LABELS, VERSION, now, sha, read_json, write_json, jsonl, write_csv, read_jsonl

AUTHOR = ROOT / 'data_raw/acnedet_author'
MIRROR = ROOT / 'data_raw/acnedet_roboflow/acnedet.v1i.coco/train'
MASTER = ROOT / 'datasets/acnedet_master_split.csv'


def polygon_box(points, width, height):
    p = np.asarray(points, dtype=float)
    if p.ndim != 2 or p.shape[1] != 2 or len(p) < 3 or not np.isfinite(p).all():
        raise ValueError('invalid polygon')
    raw = np.r_[p.min(0), p.max(0)]
    clipped = np.clip(raw, [0, 0, 0, 0], [width, height, width, height])
    if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
        raise ValueError('non-positive bounding box')
    return raw.tolist(), clipped.tolist()


def to_yolo(box, w, h):
    x1, y1, x2, y2 = box
    return [(x1+x2)/(2*w), (y1+y2)/(2*h), (x2-x1)/w, (y2-y1)/h]


def from_yolo(box, w, h):
    x, y, bw, bh = box
    return [(x-bw/2)*w, (y-bh/2)*h, (x+bw/2)*w, (y+bh/2)*h]


def phash(im):
    small = np.asarray(im.convert('L').resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
    freq = cv2.dct(small)[:8, :8].flatten()
    bits = freq > np.median(freq[1:])
    return int(''.join('1' if b else '0' for b in bits), 2)


def verify_split(rows):
    groups, hashes, ids = defaultdict(set), defaultdict(set), set()
    for r in rows:
        if r['split'] == 'excluded':
            continue
        if r['image_id'] in ids:
            raise ValueError('duplicate image id')
        ids.add(r['image_id'])
        groups[r['group_id']].add(r['split'])
        hashes[r['sha256']].add(r['split'])
    if any(len(s) > 1 for s in groups.values()):
        raise ValueError('cross-split inferred group')
    if any(len(s) > 1 for s in hashes.values()):
        raise ValueError('cross-split exact image duplicate')
    return {'group_overlap': 0, 'sha256_overlap': 0, 'groups': len(groups), 'group_verified': False}


def verify_exports(data=DATA):
    rows = [r for r in read_jsonl(data / 'manifest.jsonl') if r['split'] != 'excluded']
    errors, max_error, total = [], 0., 0
    for split in ('train', 'val', 'test'):
        coco = read_json(data / 'coco' / f'{split}.json')
        images = {r['id']: r for r in coco['images']}
        anns = defaultdict(list)
        for a in coco['annotations']:
            anns[a['image_id']].append(a)
        subset = [r for r in rows if r['split'] == split]
        assert set(images) == {r['image_id'] for r in subset}
        assert coco['categories'] == [{'id': i+1, 'name': n} for i, n in enumerate(LABELS)]
        assert {p.stem for p in (data / 'yolo/images' / split).glob('*.jpg')} == {str(r['image_id']) for r in subset}
        assert {p.stem for p in (data / 'yolo/labels' / split).glob('*.txt')} == {str(r['image_id']) for r in subset}
        for r in subset:
            assert sha(data / images[r['image_id']]['file_name']) == r['sha256']
            target = [a for a in r['annotations'] if a['class_id'] is not None]
            lines = (data / 'yolo/labels' / split / f"{r['image_id']}.txt").read_text().splitlines()
            assert len(lines) == len(target) == len(anns[r['image_id']])
            for a, line, c in zip(target, lines, anns[r['image_id']]):
                values = list(map(float, line.split()))
                assert int(values[0]) == a['class_id'] == c['category_id']-1
                xyxy = from_yolo(values[1:], r['width'], r['height'])
                x, y, w, h = c['bbox']
                error = max(np.max(np.abs(np.array(xyxy)-a['bbox_xyxy'])),
                            np.max(np.abs(np.array([x,y,x+w,y+h])-a['bbox_xyxy'])))
                max_error = max(max_error, float(error))
                if error > 1e-5:
                    errors.append(a['annotation_id'])
                total += 1
    assert not errors, errors[:10]
    return dict(images=len(rows), boxes=total, max_coordinate_error_pixels=max_error,
                label_round_trip=True, split=verify_split(rows), passed=True)


def main():
    if DATA.exists():
        raise SystemExit('Dataset exists; verify it or create a new version, never overwrite.')
    REPORT.mkdir(parents=True, exist_ok=True)
    master = list(csv.DictReader(MASTER.open(encoding='utf-8-sig')))
    split_by_id = {int(r['source_id']): r for r in master}
    assert len(split_by_id) == len(master) == 275
    mirror = read_json(MIRROR / '_annotations.coco.json')
    names = {a['id']: a['name'] for a in mirror['categories']}
    mirror_images = {int(i['file_name'].split('_')[0]): i for i in mirror['images']}
    assert set(split_by_id) == set(mirror_images)
    mirror_anns = defaultdict(list)
    for a in mirror['annotations']:
        mirror_anns[a['image_id']].append(a)
    issues, rows, mirror_comparisons, all_delta = [], [], [], []
    source_counts, baseline_counts = Counter(), Counter()
    issue_fields = ['source_id', 'annotation_id', 'severity', 'kind', 'detail', 'decision']

    def issue(sid, aid, severity, kind, detail, decision):
        issues.append(dict(zip(issue_fields, [sid, aid, severity, kind, detail, decision])))

    paths = sorted((AUTHOR / 'labelme').glob('*.json'), key=lambda p: int(p.stem))
    assert {int(p.stem) for p in paths} == set(split_by_id) | {40}
    for index, path in enumerate(paths):
        sid = int(path.stem)
        obj = read_json(path)
        ip = AUTHOR / 'images' / f'{sid}.jpg'
        with Image.open(ip) as im:
            im.load()
            w, h = im.size
            orientation = im.getexif().get(274, 1)
            fingerprint = phash(im)
        assert (w, h) == (obj['imageWidth'], obj['imageHeight']), f'dimension mismatch: {sid}'
        assert sha(ip) == hashlib.sha256(base64.b64decode(obj['imageData'])).hexdigest(), f'embedded bytes mismatch: {sid}'
        row = split_by_id.get(sid)
        if orientation != 1:
            issue(sid, '', 'blocking', 'exif_orientation', str(orientation), 'quarantine; resolve annotation coordinate system')
        anns = []
        seen = set()
        for j, shape in enumerate(obj['shapes']):
            label = shape['label']
            assert label in LABELS + ['nevus', 'other'], label
            assert shape['shape_type'] == 'polygon', (sid, j, shape['shape_type'])
            raw, box = polygon_box(shape['points'], w, h)
            aid = sid*10000+j+1
            source_counts[label] += 1
            if row:
                baseline_counts[label] += 1
            corrected = raw != box
            if corrected:
                issue(sid, aid, 'technical', 'clip_to_image', str(raw), 'clip in derived export only; retain original geometry')
            key = (label, *box)
            if key in seen:
                issue(sid, aid, 'blocking', 'duplicate_target' if label in LABELS else 'duplicate_non_target', str(box), 'review before YOLO silently deduplicates')
            seen.add(key)
            anns.append(dict(annotation_id=aid, source_shape_index=j, source_label=label,
                             class_id=LABELS.index(label) if label in LABELS else None,
                             bbox_xyxy=box, source_geometry={'type': 'polygon', 'points': shape['points'], 'bbox_xyxy': raw},
                             validation_status='clipped' if corrected else 'geometry_valid',
                             correction_reason='outside image bounds' if corrected else None,
                             label_trust='author_provided_not_independently_verified'))
        rec = dict(image_id=sid, source_id=str(sid), source_dataset='acnedet_author',
                   source_path=ip.relative_to(ROOT).as_posix(), sha256=sha(ip), width=w, height=h,
                   group_id=f"acnedet_inferred_{row['group']}" if row else None, group_verified=False,
                   split=row['split'] if row else 'excluded', annotation_path=path.relative_to(ROOT).as_posix(),
                   annotation_sha256=sha(path), annotation_completeness='source_provided_not_independently_verified',
                   label_trust='author_provided_not_independently_verified',
                   quarantine_reason=None if row else 'source_40_not_in_master_split_group_unverified',
                   exif_orientation=orientation, phash64=f'{fingerprint:016x}', geometry_source='author_polygon_minmax',
                   annotations=anns)
        rows.append(rec)
        if row:
            mi = mirror_images[sid]
            assert int(row['image_id']) == mi['id'] and row['file_name'] == mi['file_name']
            assert (int(row['width']), int(row['height'])) == (w, h) == (mi['width'], mi['height'])
            with Image.open(MIRROR / mi['file_name']) as im:
                im.load()
                distance = (fingerprint ^ phash(im)).bit_count()
            author_by_label, mirror_by_label = defaultdict(list), defaultdict(list)
            for a in anns:
                author_by_label[a['source_label']].append(a)
            for a in mirror_anns[mi['id']]:
                mirror_by_label[names[a['category_id']]].append(a)
            assert {k:len(v) for k,v in author_by_label.items()} == {k:len(v) for k,v in mirror_by_label.items()}
            image_delta = []
            for label, aa in author_by_label.items():
                ma = mirror_by_label[label]
                ab = np.array([a['source_geometry']['bbox_xyxy'] for a in aa])
                mb = np.array([[a['bbox'][0], a['bbox'][1], a['bbox'][0]+a['bbox'][2], a['bbox'][1]+a['bbox'][3]] for a in ma])
                costs = np.max(np.abs(ab[:, None]-mb[None, :]), axis=2)
                ai, bi = linear_sum_assignment(costs)
                for aidx, midx in zip(ai, bi):
                    d = float(costs[aidx, midx])
                    image_delta.append(d)
                    if d > 1:
                        issue(sid, aa[aidx]['annotation_id'], 'technical', 'mirror_box_disagreement',
                              f"mirror_annotation={ma[midx]['id']}; max_corner_delta={d:.6f}", 'author polygon is canonical; no coordinate mixing')
            all_delta.extend(image_delta)
            mirror_comparisons.append(dict(source_id=sid, phash_distance=distance,
                                           mirrored_image_sha256=sha(MIRROR / mi['file_name']),
                                           class_counts_equal=True, boxes=len(anns), max_corner_delta=max(image_delta, default=0)))
            if distance > 4:
                issue(sid, '', 'blocking', 'mirror_image_mismatch', str(distance), 'review source mapping')
        if index % 40 == 0:
            print(f'Audited {index+1}/{len(paths)}', flush=True)
    leakage = verify_split(rows)
    near = []
    for i, a in enumerate(rows):
        for b in rows[i+1:]:
            d = (int(a['phash64'],16)^int(b['phash64'],16)).bit_count()
            if d <= 4:
                near.append(dict(source_a=a['source_id'], source_b=b['source_id'], distance=d,
                                 split_a=a['split'], split_b=b['split'], group_a=a['group_id'], group_b=b['group_id'],
                                 decision='candidate only; requires visual comparison'))
    split_stats = {}
    for split in ('train', 'val', 'test'):
        subset = [r for r in rows if r['split']==split]
        target = [a for r in subset for a in r['annotations'] if a['class_id'] is not None]
        count = Counter(a['source_label'] for a in target)
        density = [sum(a['class_id'] is not None for a in r['annotations']) for r in subset]
        areas = [(a['bbox_xyxy'][2]-a['bbox_xyxy'][0])*(a['bbox_xyxy'][3]-a['bbox_xyxy'][1]) for a in target]
        split_stats[split] = dict(images=len(subset), boxes=len(target), class_counts=dict(count),
                                 images_per_class={n:sum(any(a['source_label']==n for a in r['annotations']) for r in subset) for n in LABELS},
                                 lesions_per_image={'min':min(density),'median':float(np.median(density)), 'p95':float(np.percentile(density,95)), 'max':max(density)},
                                 box_area_original_pixels={'min':min(areas),'median':float(np.median(areas)),'max':max(areas)},
                                 size_bins_original={'small_lt32sq':sum(a<32**2 for a in areas), 'medium_32sq_96sq':sum(32**2<=a<96**2 for a in areas),'large_ge96sq':sum(a>=96**2 for a in areas)})
    audit = dict(at=now(), version=VERSION, source_images=len(rows), source_shapes=sum(source_counts.values()),
                 source_counts=dict(source_counts), baseline_counts=dict(baseline_counts), splits=split_stats,
                 excluded=[40], leakage=leakage, near_duplicate_candidates=near,
                 mirror={'images':len(mirror_comparisons),'max_corner_delta':max(all_delta),
                         'p99_corner_delta':float(np.percentile(all_delta,99)), 'boxes_delta_gt1':sum(d>1 for d in all_delta)},
                 issues_by_kind=dict(Counter(i['kind'] for i in issues)),
                 completeness='No confirmed missing target from technical audit; completeness is NOT independently verified.',
                 non_target_policy='nevus/other retained in manifest, omitted from target exports; no verified negative dataset, no ignore-loss claim')
    write_json(REPORT / 'data_audit.json', audit)
    write_json(REPORT / 'mirror_comparison.json', mirror_comparisons)
    write_csv(REPORT / 'annotation_issues.csv', issues, issue_fields)
    write_csv(REPORT / 'source_register.csv', [
        dict(source='acnedet_author', role='canonical', images=276, path=str(AUTHOR), provenance='local author LabelMe archive; embedded bytes verified', license_status='not independently verified; research only'),
        dict(source='acnedet_mirror', role='crosscheck_only_same_cohort', images=275, path=str(MIRROR), provenance='local Roboflow COCO mirror', license_status='not a separate cohort'),
    ], ['source','role','images','path','provenance','license_status'])
    if any(i['severity']=='blocking' for i in issues):
        raise RuntimeError('Blocking source issues saved; resolve before export.')
    assert {k:v['images'] for k,v in split_stats.items()} == {'train':190,'val':40,'test':45}
    DATA.mkdir(parents=True)
    jsonl(DATA / 'manifest.jsonl', rows)
    for split in ('train', 'val', 'test'):
        images, annotations = [], []
        for r in (r for r in rows if r['split']==split):
            ip = DATA / 'yolo/images' / split / f"{r['image_id']}.jpg"
            lp = DATA / 'yolo/labels' / split / f"{r['image_id']}.txt"
            ip.parent.mkdir(parents=True, exist_ok=True)
            lp.parent.mkdir(parents=True, exist_ok=True)
            # Copies avoid an accidental write to a hardlink changing the original source.
            shutil.copy2(ROOT / r['source_path'], ip)
            lines = []
            for a in r['annotations']:
                if a['class_id'] is None:
                    continue
                x1,y1,x2,y2 = a['bbox_xyxy']
                lines.append(str(a['class_id'])+' '+' '.join(f'{v:.12f}' for v in to_yolo(a['bbox_xyxy'],r['width'],r['height'])))
                annotations.append(dict(id=a['annotation_id'], image_id=r['image_id'], category_id=a['class_id']+1,
                                        bbox=[x1,y1,x2-x1,y2-y1], area=(x2-x1)*(y2-y1), iscrowd=0))
            lp.write_text('\n'.join(lines)+'\n', encoding='utf-8')
            images.append(dict(id=r['image_id'], file_name=ip.relative_to(DATA).as_posix(), width=r['width'], height=r['height']))
        write_json(DATA / 'coco' / f'{split}.json', dict(info={'version':VERSION,'geometry':'author polygon bounding box'},
                   images=images, annotations=annotations, categories=[{'id':i+1,'name':n} for i,n in enumerate(LABELS)]))
    (DATA / 'data.yaml').write_text(yaml.safe_dump(dict(path=DATA.as_posix(), train='yolo/images/train',
                    val='yolo/images/val', test='yolo/images/test', names=dict(enumerate(LABELS)))), encoding='utf-8')
    checks = verify_exports()
    files = sorted(p for p in DATA.rglob('*') if p.is_file())
    hashes = {p.relative_to(DATA).as_posix():sha(p) for p in files}
    build = dict(at=now(), version=VERSION, master_split_sha256=sha(MASTER), labels_sha256=sha(CONFIG/'labels.yaml'),
                 manifest_sha256=sha(DATA/'manifest.jsonl'), files=hashes, checks=checks,
                 dataset_sha256=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest())
    write_json(DATA / 'build.json', build)
    write_json(REPORT / 'dataset_build.json', build)
    print(json.dumps({'audit':audit,'checks':checks}, indent=2))


if __name__ == '__main__':
    import json
    main()
