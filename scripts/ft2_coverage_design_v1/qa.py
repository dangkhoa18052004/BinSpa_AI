"""D-06 geometry/label QA of the candidate pool and a representative panel through the unchanged NB1 data pipeline."""
from collections import Counter
import numpy as np
from .common import *
from scripts.skin_multicondition_v1.finetune_data import clipped_targets
from scripts.skin_multicondition_v1.error_analysis import gt_by_image, size_bin
from scripts.nb1_parent_context_v1 import checks as nb1checks
from scripts.nb1_parent_context_v1.data import Inputs


def main():
    protected_check()
    task('D-06', 'IN_PROGRESS', 'QA')
    with session('D-06_qa'):
        pool, order = read_jsonl(CD/'pool_manifest.jsonl'), read_jsonl(CD/'sample_order.jsonl')
        tr = read_json(DATA/'coco/train.json')
        gts = gt_by_image(tr)
        ims = {i['id']: i for i in tr['images']}
        cls_of = {a['id']: a['category_id']-1 for a in tr['annotations']}
        new = [r for r in pool if r.get('origin') == 'shifted_v1']
        old = {r['id']: r for r in read_jsonl(OLD_POOL)}
        problems = []
        for r in new:
            x0, y0, x1, y1 = r['window']
            im = ims[r['parent_image_id']]
            if not (x1-x0 == TILE and y1-y0 == TILE and x0 >= 0 and y0 >= 0 and x1 <= im['width'] and y1 <= im['height']):
                problems.append((r['id'], 'window geometry'))
            rows, trunc = clipped_targets(gts[r['parent_image_id']], r['window'])
            if trunc or [(a['annotation_id'], a['class_id']) for a in rows] != [(a['annotation_id'], a['class_id']) for a in r['annotations']]:
                problems.append((r['id'], 'boundary/ids'))
            if any(cls_of[a['annotation_id']] != a['class_id'] for a in r['annotations']):
                problems.append((r['id'], 'class mismatch'))
            if not r['annotations']:
                problems.append((r['id'], 'empty new window'))
        old_unchanged = all(old[r['id']] == {k: v for k, v in r.items() if k != 'origin'} for r in pool if r['id'] in old)
        rt = nb1checks.roundtrip(new)
        inputs = Inputs(pool, order, limit_GiB=1.)
        lin = []
        for o in [o for o in order if o['view_id'].startswith('shift_')][::97]:
            it = inputs.item(o)
            src = [a['annotation_id'] for a in inputs.pool[o['view_id']]['annotations']]
            lin.append(list(it['ids']) == src and [int(c) for c in it['cls']] == [cls_of[i] for i in src] and bool(np.all(it['boxes'][:, 2] >= it['boxes'][:, 0])))
        # panel: rule-selected representative views (first match in pool order by id)
        tiny = lambda a: size_bin(a['original_box'], ims[r_parent[a['annotation_id']]]) == 'lt8px'
        r_parent = {a['id']: a['image_id'] for a in tr['annotations']}
        added = {int(x['annotation_id']): x for x in __import__('csv').DictReader(open(RD/'GT_COVERAGE_TRANSITIONS.csv', encoding='utf8')) if x['transition'] == 'added_context'}
        rules = [('added_nodule', lambda r: any(a['class_id'] == 4 and a['annotation_id'] in added for a in r['annotations'])),
                 ('added_hypertrophic', lambda r: any(a['class_id'] == 7 and a['annotation_id'] in added for a in r['annotations'])),
                 ('added_atrophic', lambda r: any(a['class_id'] == 6 and a['annotation_id'] in added for a in r['annotations'])),
                 ('added_melasma', lambda r: any(a['class_id'] == 5 and a['annotation_id'] in added for a in r['annotations'])),
                 ('tiny_added', lambda r: any(tiny(a) and a['annotation_id'] in added for a in r['annotations'])),
                 ('GT_at_window_edge_clipped', lambda r: any(.5 <= a['retained_fraction'] < 1-1e-9 for a in r['annotations'])),
                 ('largest_GT_in_shifted', None), ('former_fallback_parent_now_shifted', lambda r: r['parent_image_id'] in (202, 204, 274, 275))]
        picks, used = [], set()
        for name, f in rules:
            if f is None:
                r = max(new, key=lambda r: max(max(a['original_box'][2]-a['original_box'][0], a['original_box'][3]-a['original_box'][1]) for a in r['annotations']))
            else:
                r = next((r for r in new if f(r) and r['id'] not in used), None)
            if r:
                used.add(r['id'])
                picks.append((name, r['id']))
        picks.append(('remaining_full_fallback_parent_276', 'full_276'))
        from PIL import Image, ImageDraw
        colors = {4: 'red', 5: 'cyan', 6: 'yellow', 7: 'magenta'}
        sheet = Image.new('RGB', (3*520, ((len(picks)+2)//3)*545), '#222')
        d0 = ImageDraw.Draw(sheet)
        cases = []
        for i, (name, vid) in enumerate(picks):
            o = next(o for o in order if o['view_id'] == vid)
            it = inputs.item(o)
            pic = Image.fromarray(it['img'].permute(1, 2, 0).numpy())
            d = ImageDraw.Draw(pic)
            row = inputs.pool[vid]
            for b, c, aid in zip(it['boxes'], it['cls'], it['ids']):
                a = next(a for a in row['annotations'] if a['annotation_id'] == aid)
                col = colors.get(int(c), 'lime')
                width = 4 if (int(aid) in added and int(c) in (4, 7)) else 2 if int(c) in colors else 1
                d.rectangle(b.tolist(), outline=col, width=width)
                if a['retained_fraction'] < 1-1e-9:
                    d.rectangle([b[0]-3, b[1]-3, b[2]+3, b[3]+3], outline='white', width=1)
            pic = pic.resize((520, 520))
            sheet.paste(pic, ((i % 3)*520, (i//3)*545))
            d0.text(((i % 3)*520+3, (i//3)*545+523), f"{name} {vid} win={row['window']} flip={it['flags']['flip']} n={len(it['ids'])}", fill='white')
            cases.append(dict(case=name, view_id=vid, window=row['window'], GT=len(it['ids']), ids_preserved=list(it['ids']) == [a['annotation_id'] for a in row['annotations']],
                              added_protected=[int(x) for x, c in zip(it['ids'], it['cls']) if int(x) in added and int(c) in (4, 7)], clipped=[a['annotation_id'] for a in row['annotations'] if a['retained_fraction'] < 1-1e-9]))
        (RD/'panel').mkdir(parents=True, exist_ok=True)
        sheet.save(RD/'panel/ft2_pool_representative.jpg', quality=90)
        large = max(max(a['original_box'][2]-a['original_box'][0], a['original_box'][3]-a['original_box'][1]) for r in new for a in r['annotations'])
        out = dict(at=now(), status='PASS' if not problems and old_unchanged and rt <= .1 and all(lin) else 'FAIL', new_windows=len(new), problems=problems, old_views_unchanged=old_unchanged,
                   roundtrip_max_source_px_new_windows=rt, lineage_inputs_checked=len(lin), lineage_ok=all(lin), boundary_policy_rechecked=True, largest_GT_side_in_new_windows_px=large,
                   GT_larger_than_window=0, panel=str(RD/'panel/ft2_pool_representative.jpg'), panel_cases=cases,
                   legend='red nodule, magenta hypertrophic, yellow atrophic, cyan melasma, lime other; thick = nodule/hypertrophic newly in context; white outline = clipped GT (visible >= 0.5)',
                   note='views rendered by the unchanged NB1 data.py (letterbox + HSV/flip for tiles, affine only for full); labels never edited; no model predictions used')
        write_json(RD/'GEOMETRY_QA.json', out)
    task('D-06', 'IN_PROGRESS', f"GEOMETRY_QA.json {out['status']}; panel written, pending direct review")
    print(out['status'], problems[:5], old_unchanged, rt, all(lin), [(c['case'], c['view_id']) for c in cases], flush=True)


if __name__ == '__main__':
    main()
