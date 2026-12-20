"""PIA-03: targeted train coverage/exposure audit and val protected-class transitions (P0 caches, pilot thresholds).

Train analysis describes the pilot manifest. Val analysis is descriptive only: it never selects windows, classes, ratios or labels.
"""
from collections import Counter, defaultdict
import numpy as np
from .common import *
from .stages import classify
from scripts.skin_multicondition_v4.cache import Cache
from scripts.skin_multicondition_v1.error_analysis import size_bin, gt_by_image

PILOT_NAME = {'B0': 'B0', 'C': 'candidate'}


def q(v):
    v = np.asarray(v, float)
    if not len(v):
        return dict(n=0)
    return dict(n=int(len(v)), median=float(np.median(v)), p10=float(np.quantile(v, .1)), p90=float(np.quantile(v, .9)), max=float(v.max()), mean=float(v.mean()))


def kish(weights):
    w = np.asarray([x for x in weights if x > 0], float)
    return float(w.sum()**2/(w**2).sum()) if len(w) else 0.


def candidates(window, boxes, centers_from):
    """Exact candidate enumeration of pilot prepare.detail (order of evaluation retained)."""
    ax, ay, axx, ayy = window
    cands = set()
    centers = [((ax+axx)/2, (ay+ayy)/2)]+[((b[0]+b[2])/2, (b[1]+b[3])/2) for b in centers_from if ax <= (b[0]+b[2])/2 <= axx and ay <= (b[1]+b[3])/2 <= ayy]
    for cx, cy in centers:
        for dx in [-256, 0, 256]:
            for dy in [-256, 0, 256]:
                cands.add((max(ax, min(int(round(cx-384))+dx, axx-768)), max(ay, min(int(round(cy-384))+dy, ayy-768))))
    cands.update([(ax, ay), (axx-768, ay), (ax, ayy-768), (axx-768, ayy-768)])
    return sorted(cands, key=lambda p: ((p[0]+384-(ax+axx)/2)**2+(p[1]+384-(ay+ayy)/2)**2, p))


def crop_eval(x, y, boxes, areas):
    width = np.maximum(0, np.minimum(boxes[:, 2], x+768)-np.maximum(boxes[:, 0], x))
    height = np.maximum(0, np.minimum(boxes[:, 3], y+768)-np.maximum(boxes[:, 1], y))
    frac = width*height/areas
    hit = (width > 0) & (height > 0)
    valid = hit.any() and not np.any(hit & (frac < .5)) and np.any(frac >= 1-1e-8)
    return valid, frac, hit


def train_audit():
    train = read_json(DATA/'coco/train.json')
    man = read_json(PILOT_C/'manifest.json')
    views = man['views']
    pairs = man['pairs']
    order = read_jsonl(PILOT_C/'order.jsonl')
    images = {im['id']: im for im in train['images']}
    gts = gt_by_image(train)
    anns = {a['id']: a for a in train['annotations']}
    group_of = {int(v['parent_image_id']): v['group_id'] for v in views}
    # 1) Exposure recomputed from the real successful-update schedule.
    exp = {v: Counter() for v in 'AB'}
    for s in order:
        for i, arm in zip(s['indices'], s['views']):
            for a in views[i]['annotations']:
                exp[arm][a['annotation_id']] += 1
    pilot = {(r['view'], r['label']): r for r in __import__('csv').DictReader(open(PILOT_R/'class_exposure.csv', encoding='utf8'))}
    actual = {(r['view'], r['label']): r for r in __import__('csv').DictReader(open(PILOT_R/'actual_class_exposure.csv', encoding='utf8')) if r['model'] == 'candidate'}
    rows = []
    per_parent = []
    for arm in 'AB':
        for k, label in enumerate(LABELS):
            ids = [a for a in anns if anns[a]['category_id'] == k+1]
            e = [exp[arm][a] for a in ids]
            covered = [a for a in ids if exp[arm][a] > 0]
            intact = {a['annotation_id'] for p in pairs for a in views[p[arm]]['annotations'] if a['class_id'] == k and a['retained_fraction'] >= 1-1e-8}
            parents = Counter()
            for a in ids:
                parents[anns[a]['image_id']] += exp[arm][a]
            groups = Counter()
            for a in ids:
                groups[group_of[anns[a]['image_id']]] += exp[arm][a]
            total = sum(e)
            top5 = sum(sorted(parents.values(), reverse=True)[:5])/total if total else None
            row = dict(view=arm, label=label, source_GT=len(ids), unique_GT_covered=len(covered), unique_GT_intact=len(intact),
                       parents_with_class=len({anns[a]['image_id'] for a in ids}), parents_covered=sum(v > 0 for v in parents.values()),
                       groups_covered=sum(v > 0 for v in groups.values()), GT_exposures_schedule=total,
                       pilot_reported_exposures=int(pilot[(arm, label)]['GT_exposures_20epochs']), match_pilot=total == int(pilot[(arm, label)]['GT_exposures_20epochs']),
                       candidate_actual_exposures_incl_retry=int(actual[(arm, label)]['actual_GT_exposures']),
                       per_GT_all_median=q(e).get('median'), per_GT_all_p10=q(e).get('p10'), per_GT_all_p90=q(e).get('p90'), per_GT_all_max=q(e).get('max'),
                       per_GT_covered_median=q([x for x in e if x]).get('median'), per_GT_covered_p90=q([x for x in e if x]).get('p90'),
                       effective_parents_kish=kish(parents.values()), effective_groups_kish=kish(groups.values()), top5_parent_share=top5)
            rows.append(row)
            for pid, v in sorted(parents.items()):
                per_parent.append(dict(view=arm, label=label, parent_id=pid, group_id=group_of[pid], GT=sum(anns[a]['image_id'] == pid for a in ids),
                                       GT_covered=sum(anns[a]['image_id'] == pid and exp[arm][a] > 0 for a in ids), exposures=v))
    # Parent repetition: number of A contexts per parent.
    contexts = Counter(p['parent_id'] for p in pairs)
    parent_rep = dict(contexts_per_parent=q(list(contexts.values())), parents=len(contexts), pairs=len(pairs),
                      note='More tiles per parent raise exposures but not the number of independent images/groups (190 parents, 34 inferred groups).')
    # Tiny definitions, reported separately.
    tiny = []
    for k, label in enumerate(LABELS):
        ids = [a for a in anns if anns[a]['category_id'] == k+1]
        ev = sum(size_bin(gts_box(anns[a]), images[anns[a]['image_id']]) == 'lt8px' for a in ids)
        tA = Counter()
        tB = Counter()
        for p in pairs:
            for arm, cnt in [('A', tA), ('B', tB)]:
                v = views[p[arm]]
                x0, y0, x1, y1 = v['window']
                s = 1280/max(x1-x0, y1-y0)
                for a in v['annotations']:
                    if a['class_id'] == k:
                        b = a['tile_box']
                        side = np.sqrt(max(b[2]-b[0], 0)*max(b[3]-b[1], 0))*s
                        cnt['lt8' if side < 8 else 'ge8'] += 1
        tiny.append(dict(label=label, GT=len(ids), evaluator_full1280_lt8px=int(ev), A_unique_views_lt8px_instances=tA['lt8'], A_instances=tA['lt8']+tA['ge8'],
                         B_unique_views_lt8px_instances=tB['lt8'], B_instances=tB['lt8']+tB['ge8']))
    # 2) Protected GT absent from B: why?
    reasons = []
    B_ids = {a['annotation_id'] for p in pairs for a in views[p['B']]['annotations']}
    for aid, a in sorted(anns.items()):
        k = a['category_id']-1
        if k not in PROTECTED or aid in B_ids:
            continue
        im = images[a['image_id']]
        box = gts_box(a)
        W, H = im['width'], im['height']
        bw, bh = box[2]-box[0], box[3]-box[1]
        parent_boxes = np.array([g['box'] for g in gts[a['image_id']]])
        areas = (parent_boxes[:, 2]-parent_boxes[:, 0])*(parent_boxes[:, 3]-parent_boxes[:, 1])
        me = [i for i, g in enumerate(gts[a['image_id']]) if g['ann_id'] == aid][0]
        ctx = []
        for p in pairs:
            if p['parent_id'] != a['image_id']:
                continue
            A = views[p['A']]
            inA = [x for x in A['annotations'] if x['annotation_id'] == aid]
            if not inA:
                continue
            cands = candidates(A['window'], parent_boxes, parent_boxes)
            containing = [(x, y) for x, y in cands if x <= box[0] and y <= box[1] and x+768 >= box[2] and y+768 >= box[3]]
            valid_containing = []
            neighbor_cut = 0
            for x, y in containing:
                ok, frac, hit = crop_eval(x, y, parent_boxes, areas)
                if ok:
                    valid_containing.append((x, y))
                elif np.any(hit & (frac < .5)):
                    neighbor_cut += 1
            chosen = views[p['B']]['window']
            # Verify the selection rule reproduces the manifest.
            first_valid = next(((x, y) for x, y in cands if crop_eval(x, y, parent_boxes, areas)[0]), None)
            assert first_valid is not None and [first_valid[0], first_valid[1], first_valid[0]+768, first_valid[1]+768] == chosen, 'detail rule not reproduced'
            ctx.append(dict(A=A['id'], A_kind=A['kind'], retained_in_A=inA[0]['retained_fraction'], candidates=len(cands), containing=len(containing),
                            valid_containing=len(valid_containing), neighbor_cut=neighbor_cut))
        if max(bw, bh) > 768:
            reason = 'larger_than_768_cannot_be_intact'
        elif any(c['valid_containing'] for c in ctx):
            reason = 'valid_crop_existed_but_one_detail_per_context_rule_chose_crop_nearest_context_center'
        elif any(c['containing'] for c in ctx):
            reason = 'every_containing_candidate_cut_a_neighbor_GT_below_0.5'
        else:
            reason = 'no_candidate_in_locked_set_contains_it_intact'
        reasons.append(dict(annotation_id=aid, parent_id=a['image_id'], group_id=group_of[a['image_id']], label=LABELS[k], box_w=bw, box_h=bh,
                            long_side=max(bw, bh), evaluator_size=size_bin(box, im), border_distance=float(min(box[0], box[1], W-box[2], H-box[3])),
                            A_contexts=len(ctx), A_tile_contexts=sum(c['A_kind'] == 'tile' for c in ctx), any_valid_containing=any(c['valid_containing'] for c in ctx),
                            any_containing=any(c['containing'] for c in ctx), reason=reason, A_exposures=exp['A'][aid]))
    return rows, per_parent, parent_rep, tiny, reasons


def gts_box(a):
    x, y, w, h = a['bbox']
    return [x, y, x+w, y+h]


def val_transitions():
    coco = read_json(DATA/'coco/val.json')
    folds = read_json(ROOT/'reports/skin_multicondition_v3_1/fold_manifest.json')
    gmap = {int(k): v for k, v in folds['group_mapping'].items()}
    tr = read_json(PILOT_R/'threshold_results.json')
    images = {im['id']: im for im in coco['images']}
    records = {w: {r['image_id']: r for r in read_jsonl(PILOT_R/'validation'/n/'predictions.jsonl')} for w, n in PILOT_NAME.items()}
    caches = {w: Cache(coco, list(records[w].values())) for w in PILOT_NAME}
    th = {('B0', 'full'): read_json(PILOT_R/'threshold_search/B0_full/result.json')['thresholds'],
          ('C', 'full'): read_json(PILOT_R/'threshold_search/candidate_full/result.json')['thresholds'],
          ('B0', 'held'): {int(k): v for k, v in tr['held_thresholds']['B0'].items()},
          ('C', 'held'): {int(k): v for k, v in tr['held_thresholds']['candidate'].items()}}
    rows = []
    for scope in ['held', 'full']:
        matched = {w: caches[w].matched_ids(th[(w, scope)]) for w in PILOT_NAME}
        for a in coco['annotations']:
            k = a['category_id']-1
            if k not in PROTECTED:
                continue
            g = dict(id=a['id'], cls=k, box=gts_box(a))
            iid = a['image_id']
            row = dict(scope=scope, annotation_id=a['id'], image_id=iid, group_id=gmap[iid], label=LABELS[k], size=size_bin(g['box'], images[iid]),
                       box_w=a['bbox'][2], box_h=a['bbox'][3])
            for w in PILOT_NAME:
                t = th[(w, scope)]
                t = t[iid] if isinstance(t, dict) else t
                stage, info, where = classify(g, records[w][iid]['predictions'], t, matched[w])
                bs = info['best_same']
                row.update({f'{w}_TP': g['id'] in matched[w], f'{w}_outcome': stage, f'{w}_stage': where, f'{w}_threshold': t[k],
                            f'{w}_best_same_IoU': bs['iou'] if bs else None, f'{w}_best_same_score': bs['score'] if bs else None,
                            f'{w}_best_other_IoU': info['best_other']['iou'] if info['best_other'] else None,
                            f'{w}_best_other_class': LABELS[info['best_other']['class_id']] if info['best_other'] else None})
            row['transition'] = {(True, True): 'both', (True, False): 'loss', (False, True): 'gain', (False, False): 'neither'}[(row['B0_TP'], row['C_TP'])]
            rows.append(row)
    # Tiny gains/losses (all classes) for the panel and summary.
    tiny = []
    for scope in ['held', 'full']:
        matched = {w: caches[w].matched_ids(th[(w, scope)]) for w in PILOT_NAME}
        for a in coco['annotations']:
            box = gts_box(a)
            if size_bin(box, images[a['image_id']]) != 'lt8px':
                continue
            b, c = a['id'] in matched['B0'], a['id'] in matched['C']
            tiny.append(dict(scope=scope, annotation_id=a['id'], image_id=a['image_id'], label=LABELS[a['category_id']-1], transition={(True, True): 'both', (True, False): 'loss', (False, True): 'gain', (False, False): 'neither'}[(b, c)]))
    return rows, tiny, th


def panel(rows, tiny, coco, th, out, title_prefix='P0'):
    """<=24 fixed cases: nodule losses, hypertrophic losses, tiny gains, controls; sorted by image id then annotation id."""
    from PIL import Image, ImageDraw
    from .engine import load_image
    held = [r for r in rows if r['scope'] == 'held']
    by = lambda rs: sorted(rs, key=lambda r: (r['image_id'], r['annotation_id']))
    groups = [('nodule_loss', by([r for r in held if r['label'] == 'nodule' and r['transition'] == 'loss']), 8),
              ('hypertrophic_loss', by([r for r in held if r['label'] == 'hypertrophic_scar' and r['transition'] == 'loss']), 6),
              ('tiny_gain', by([r for r in tiny if r['scope'] == 'held' and r['transition'] == 'gain']), 4),
              ('protected_gain', by([r for r in held if r['transition'] == 'gain' and r['label'] in ('nodule', 'hypertrophic_scar')]), 2),
              ('control_both_TP', by([r for r in held if r['transition'] == 'both' and r['label'] in ('nodule', 'hypertrophic_scar')]), 4)]
    chosen = []
    leftover = 0
    for name, rs, n in groups:
        take = rs[:n+leftover]
        leftover = n+leftover-len(take)
        chosen += [(name, r) for r in take]
    chosen = chosen[:24]
    ann = {a['id']: a for a in coco['annotations']}
    images = {im['id']: im for im in coco['images']}
    recs = {w: {r['image_id']: r for r in read_jsonl(PILOT_R/'validation'/n/'predictions.jsonl')} for w, n in PILOT_NAME.items()}
    tiles = []
    cache_img = {}
    for name, r in chosen:
        a = ann[r['annotation_id']]
        iid = a['image_id']
        if iid not in cache_img:
            cache_img = {iid: load_image(images[iid])[:, :, ::-1]}
        img = cache_img[iid]
        x, y, w, h = a['bbox']
        side = max(160, 3*max(w, h))
        cx, cy = x+w/2, y+h/2
        x0, y0 = int(max(0, cx-side/2)), int(max(0, cy-side/2))
        x1, y1 = int(min(img.shape[1], cx+side/2)), int(min(img.shape[0], cy+side/2))
        pair = []
        for wname in PILOT_NAME:
            t = th[(wname, 'held')][iid]
            pic = Image.fromarray(np.ascontiguousarray(img[y0:y1, x0:x1])).convert('RGB')
            s = 300/max(pic.size)
            pic = pic.resize((max(1, int(pic.size[0]*s)), max(1, int(pic.size[1]*s))))
            d = ImageDraw.Draw(pic)
            for p in recs[wname][iid]['predictions']:
                if p['detector_score'] < t[p['class_id']]:
                    continue
                b = p['bbox_xyxy']
                if b[2] < x0 or b[0] > x1 or b[3] < y0 or b[1] > y1:
                    continue
                col = 'red' if p['class_id'] == a['category_id']-1 else 'orange'
                d.rectangle([(b[0]-x0)*s, (b[1]-y0)*s, (b[2]-x0)*s, (b[3]-y0)*s], outline=col, width=1)
            d.rectangle([(x-x0)*s, (y-y0)*s, (x+w-x0)*s, (y+h-y0)*s], outline='lime', width=2)
            d.text((3, 3), f'{wname} {"TP" if r.get(wname+"_TP", r["transition"] in ("both", "loss" if wname == "B0" else "gain")) else "miss"}', fill='yellow')
            canvas = Image.new('RGB', (300, 300), '#111')
            canvas.paste(pic, (0, 0))
            pair.append(canvas)
        tiles.append((name, r, pair))
    sheet = Image.new('RGB', (4*610, 6*330), '#222')
    d = ImageDraw.Draw(sheet)
    for i, (name, r, pair) in enumerate(tiles):
        cx, cy = (i % 4)*610, (i//4)*330
        sheet.paste(pair[0], (cx, cy))
        sheet.paste(pair[1], (cx+305, cy))
        d.text((cx+3, cy+302), f"{name} img{r['image_id']} ann{r['annotation_id']} {r['label']}", fill='white')
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=90)
    return [dict(group=n, annotation_id=r['annotation_id'], image_id=r['image_id'], label=r['label'], transition=r['transition']) for n, r, _ in tiles]


def summary_md(rows, tiny_rows, parent_rep, reasons, trans, tiny_val, panel_cases):
    lines = ['# Targeted audit (PIA-03)', '', 'Nguồn: manifest/lịch pilot thực (`configs/full_train_lr_pilot_v1/{manifest.json,order.jsonl}`), COCO train/val, cache P0 pilot và ngưỡng pilot (full refit + held 8 fold). Không relabel, không dùng val để chọn window/lớp/tỉ lệ.', '',
             '## 1. Coverage và exposure train (A context, B detail768)', '',
             'Toàn bộ 20.814 GT vẫn có ở A; B thiếu một annotation **không** có nghĩa model chưa từng thấy lớp đó. Exposure tái tính từ `order.jsonl` (22.360 successful update) và khớp số pilot báo cáo; candidate không có AMP retry.', '',
             '| View | Lớp | GT nguồn | GT phủ | GT nguyên vẹn | Parent phủ | Group phủ | Exposure | Median/GT (mọi GT) | p90 | Kish parent | Top5 parent share |', '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['view']} | {r['label']} | {r['source_GT']} | {r['unique_GT_covered']} | {r['unique_GT_intact']} | {r['parents_covered']}/{r['parents_with_class']} | {r['groups_covered']} | {r['GT_exposures_schedule']} | {r['per_GT_all_median']:.0f} | {r['per_GT_all_p90']:.0f} | {r['effective_parents_kish']:.1f} | {r['top5_parent_share']:.3f} |")
    lines += ['', f"Context/parent: median {parent_rep['contexts_per_parent']['median']:.0f}, p90 {parent_rep['contexts_per_parent']['p90']:.0f}, max {parent_rep['contexts_per_parent']['max']:.0f} trên {parent_rep['parents']} parent. Nhiều tile làm tăng exposure nhưng không tăng số ảnh/nhóm độc lập (190 parent, 34 inferred group).", '',
              '### Tiny theo từng định nghĩa (không trộn)', '', '| Lớp | GT | <8px evaluator full1280 | <8px trong A (instance) | A instance | <8px trong B | B instance |', '|---|---:|---:|---:|---:|---:|---:|']
    for t in tiny_rows:
        lines.append(f"| {t['label']} | {t['GT']} | {t['evaluator_full1280_lt8px']} | {t['A_unique_views_lt8px_instances']} | {t['A_instances']} | {t['B_unique_views_lt8px_instances']} | {t['B_instances']} |")
    lines += ['', '### Nodule/sẹo có ở A nhưng không có ở B — lý do theo quy tắc chọn detail đã khóa', '',
              'Quy tắc pilot tái lập chính xác cho mọi pair (assert): một crop768 mỗi context, ứng viên = tâm context/tâm GT ±256 + 4 góc, chọn crop hợp lệ gần tâm context nhất; hợp lệ khi có ≥1 GT nguyên vẹn và không GT nào bị cắt <0,5.', '',
              '| Lớp | Không có ở B | Lớn hơn 768 | Có crop hợp lệ chứa nó nhưng rule chọn crop gần tâm | Mọi crop chứa nó cắt GT lân cận <0,5 | Không ứng viên nào chứa trọn | Median cạnh dài px | Median khoảng cách biên px |', '|---|---:|---:|---:|---:|---:|---:|---:|']
    for lab in ['nodule', 'atrophic_scar', 'hypertrophic_scar']:
        rs = [r for r in reasons if r['label'] == lab]
        c = Counter(r['reason'] for r in rs)
        lines.append(f"| {lab} | {len(rs)} | {c['larger_than_768_cannot_be_intact']} | {c['valid_crop_existed_but_one_detail_per_context_rule_chose_crop_nearest_context_center']} | {c['every_containing_candidate_cut_a_neighbor_GT_below_0.5']} | {c['no_candidate_in_locked_set_contains_it_intact']} | {np.median([r['long_side'] for r in rs]):.0f} | {np.median([r['border_distance'] for r in rs]):.0f} |")
    lines += ['', 'Diễn giải: đây là cơ chế sampling của pilot (một detail/context, ưu tiên gần tâm), mô tả được từ train; chưa chứng minh nhân quả với mất TP trên val.', '',
              '## 2. Tổn thương bảo vệ trên validation: B0/P0 vs C/P0', '',
              'Matching cache P0 cùng scope: full refit với full refit, held với held (phân tích chính = held). Đếm mọi GT nodule/atrophic/hypertrophic, không chọn 7/6 ID theo chênh lệch tổng.', '']
    for scope in ['held', 'full']:
        lines += [f'### Scope {scope}', '', '| Lớp | GT | both | loss (B0 TP→C miss) | gain | neither | Net |', '|---|---:|---:|---:|---:|---:|---:|']
        for lab in ['nodule', 'atrophic_scar', 'hypertrophic_scar']:
            rs = [r for r in trans if r['scope'] == scope and r['label'] == lab]
            c = Counter(r['transition'] for r in rs)
            lines.append(f"| {lab} | {len(rs)} | {c['both']} | {c['loss']} | {c['gain']} | {c['neither']} | {c['gain']-c['loss']:+d} |")
        lines += ['', 'Outcome của C trên các loss (không đếm chồng; thứ tự: score thấp, sai lớp, định vị, cạnh tranh matching/NMS, cap, thiếu proposal trong cache):', '',
                  '| Lớp | ' + ' | '.join(['score_low', 'wrong_class', 'localization', 'matching_competition_or_NMS', 'missing_proposal']) + ' |', '|---|' + '---:|'*5]
        for lab in ['nodule', 'atrophic_scar', 'hypertrophic_scar']:
            c = Counter(r['C_outcome'] for r in trans if r['scope'] == scope and r['label'] == lab and r['transition'] == 'loss')
            lines.append(f"| {lab} | " + ' | '.join(str(c[k]) for k in ['score_low', 'wrong_class', 'localization', 'matching_competition_or_NMS', 'missing_proposal']) + ' |')
        lines += ['', 'Outcome của B0 trên các gain của C:', '', '| Lớp | ' + ' | '.join(['score_low', 'wrong_class', 'localization', 'matching_competition_or_NMS', 'missing_proposal']) + ' |', '|---|' + '---:|'*5]
        for lab in ['nodule', 'atrophic_scar', 'hypertrophic_scar']:
            c = Counter(r['B0_outcome'] for r in trans if r['scope'] == scope and r['label'] == lab and r['transition'] == 'gain')
            lines.append(f"| {lab} | " + ' | '.join(str(c[k]) for k in ['score_low', 'wrong_class', 'localization', 'matching_competition_or_NMS', 'missing_proposal']) + ' |')
        tv = Counter(r['transition'] for r in tiny_val if r['scope'] == scope)
        lines += ['', f"Tiny (<8px evaluator) mọi lớp, scope {scope}: gain {tv['gain']}, loss {tv['loss']}, both {tv['both']}, neither {tv['neither']}.", '']
    lines += ['`missing_proposal` ở bước này = không có proposal cùng lớp IoU≥0,5 trong top500 cache; cache P0 không có premerge trace nên stage head/NMS/cap là **UNKNOWN** tại PIA-03 và được phân giải lại ở PIA-07 bằng pass trace của lần infer mới (chỉ khi P0 tái lập exact).', '',
              f'## 3. Panel', '', f'`panel/P0_protected_cases.jpg`: {len(panel_cases)} ca cố định (nodule loss → hypertrophic loss → tiny gain → protected gain → control), sort theo image/annotation id, ngưỡng held. Xanh lá = GT; đỏ = prediction cùng lớp trên ngưỡng; cam = lớp khác. Panel để kiểm tra kỹ thuật, không xác nhận lại chẩn đoán.', '',
              '## 4. Nhãn/ontology (chỉ dựa nguồn)', '', 'Mapping 0–7 khớp COCO category 1–8 và tên model (assert trong Predictor). Không gộp lớp, không đổi nodule→cyst, sẹo→keloid, nám→thâm. Không xóa FP vùng không nhãn và không sửa GT bằng prediction. Annotation completeness là source-provided, chưa được đánh giá độc lập.']
    return '\n'.join(lines)+'\n'


def ontology_checks():
    tr = read_json(DATA/'coco/train.json')
    va = read_json(DATA/'coco/val.json')
    out = dict(categories_train=[c['name'] for c in sorted(tr['categories'], key=lambda c: c['id'])], categories_val=[c['name'] for c in sorted(va['categories'], key=lambda c: c['id'])])
    out['mapping_ok'] = out['categories_train'] == LABELS == out['categories_val']
    for name, d in [('train', tr), ('val', va)]:
        ims = {im['id']: im for im in d['images']}
        bad = [a['id'] for a in d['annotations'] if a['bbox'][2] <= 0 or a['bbox'][3] <= 0 or a['bbox'][0] < -1 or a['bbox'][1] < -1 or a['bbox'][0]+a['bbox'][2] > ims[a['image_id']]['width']+1 or a['bbox'][1]+a['bbox'][3] > ims[a['image_id']]['height']+1]
        dup = Counter((a['image_id'], a['category_id'], tuple(round(v, 2) for v in a['bbox'])) for a in d['annotations'])
        near = 0
        by = defaultdict(list)
        for a in d['annotations']:
            by[(a['image_id'], a['category_id'])].append(gts_box(a))
        from scripts.skin_multicondition_v1.evaluation.evaluator import iou
        cross = 0
        byimg = defaultdict(list)
        for a in d['annotations']:
            byimg[a['image_id']].append(a)
        for boxes in by.values():
            if len(boxes) > 1:
                o = iou(boxes, boxes)
                np.fill_diagonal(o, 0)
                near += int((np.triu(o) >= .9).sum())
        for iid, al in byimg.items():
            if len(al) > 1:
                o = iou([gts_box(a) for a in al], [gts_box(a) for a in al])
                cl = np.array([a['category_id'] for a in al])
                diff = cl[:, None] != cl[None, :]
                cross += int((np.triu(o*diff, 1) >= .9).sum())
        out[name] = dict(images=len(d['images']), annotations=len(d['annotations']), invalid_geometry=len(bad), invalid_ids=bad[:20],
                         exact_duplicates=sum(v-1 for v in dup.values() if v > 1), same_class_IoU_ge_0_9_pairs=near, cross_class_IoU_ge_0_9_pairs=cross)
    out['note'] = 'Technical checks only; cross-class near-duplicates are flagged for source review, not relabeled.'
    return out


def main():
    task('PIA-03', 'IN_PROGRESS', 'train coverage + val transitions')
    protected_check()
    with session('cpu', 'PIA-03_targeted_audit'):
        rows, per_parent, parent_rep, tiny_rows, reasons = train_audit()
        assert all(r['match_pilot'] for r in rows), 'schedule exposure does not match pilot report'
        write_csv(RP/'coverage_by_class_parent.csv', per_parent, list(per_parent[0]))
        write_csv(RP/'coverage_by_class.csv', rows, list(rows[0]))
        write_csv(RP/'protected_absent_from_B.csv', reasons, list(reasons[0]))
        write_csv(RP/'tiny_definitions.csv', tiny_rows, list(tiny_rows[0]))
        trans, tiny_val, th = val_transitions()
        write_csv(RP/'protected_transitions.csv', trans, list(trans[0]))
        write_csv(RP/'tiny_transitions_P0.csv', tiny_val, list(tiny_val[0]))
        coco = read_json(DATA/'coco/val.json')
        cases = panel(trans, tiny_val, coco, th, RP/'panel/P0_protected_cases.jpg')
        onto = ontology_checks()
        write_json(RP/'targeted_audit.json', dict(at=now(), parent_repetition=parent_rep, panel_cases=cases, ontology=onto,
                                                  absent_from_B_reasons={lab: dict(Counter(r['reason'] for r in reasons if r['label'] == lab)) for lab in ['nodule', 'atrophic_scar', 'hypertrophic_scar']},
                                                  exposure_matches_pilot=True, val_used_for_selection=False, relabel=False))
        (RP/'TARGETED_AUDIT.md').write_text(summary_md(rows, tiny_rows, parent_rep, reasons, trans, tiny_val, cases)+
                                             f"\nKiểm tra kỹ thuật nhãn: mapping_ok={onto['mapping_ok']}; train invalid_geometry={onto['train']['invalid_geometry']}, exact_dup={onto['train']['exact_duplicates']}, same-class IoU≥0,9={onto['train']['same_class_IoU_ge_0_9_pairs']}, cross-class IoU≥0,9={onto['train']['cross_class_IoU_ge_0_9_pairs']}; val invalid_geometry={onto['val']['invalid_geometry']}, exact_dup={onto['val']['exact_duplicates']}, same-class IoU≥0,9={onto['val']['same_class_IoU_ge_0_9_pairs']}, cross-class IoU≥0,9={onto['val']['cross_class_IoU_ge_0_9_pairs']}. Các cặp cross-class gần trùng là nghi vấn cần review nguồn, không tự sửa.\n", encoding='utf-8')
    task('PIA-03', 'IN_PROGRESS', 'artifacts written; panel visual review pending')
    print('AUDIT DONE', len(trans), len(reasons), flush=True)


if __name__ == '__main__':
    main()
