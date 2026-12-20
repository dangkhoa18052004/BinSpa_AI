"""R-05: annotation-ID loss/gain tables (focus tiny/nodule/melasma/scars), same-region multi-class boxes, gate margins, fixed-rule panel."""
import csv
from collections import Counter
import numpy as np
from .common import *
from scripts.skin_multicondition_v1.evaluation.evaluator import iou
from scripts.skin_multicondition_v4.cache import Cache

FOCUS = ['nodule', 'melasma', 'atrophic_scar', 'hypertrophic_scar']


def multiclass(recs, th, source_of):
    """Above-threshold boxes of different classes overlapping IoU>=.5 in the same image (no GT used)."""
    c = Counter()
    for r in recs:
        t = th[r['image_id']] if isinstance(th, dict) else th
        ps = [p for p in r['predictions'] if p['detector_score'] >= t[p['class_id']]]
        if len(ps) < 2:
            continue
        o = iou([p['bbox_xyxy'] for p in ps], [p['bbox_xyxy'] for p in ps])
        for i in range(len(ps)):
            for j in range(i+1, len(ps)):
                if ps[i]['class_id'] != ps[j]['class_id'] and o[i, j] >= .5:
                    c['pairs'] += 1
                    c['|'.join(sorted([source_of(ps[i]), source_of(ps[j])]))] += 1
                    c['|'.join(sorted([LABELS[ps[i]['class_id']], LABELS[ps[j]['class_id']]]))] += 1
    return dict(c)


def panel(tr, out):
    from PIL import Image, ImageDraw
    from scripts.post_pilot_inference_audit_v1.engine import load_image
    coco = read_json(DATA/'coco/val.json')
    held = [r for r in tr if r['scope'] == 'merged_held40']
    by = lambda rs: sorted(rs, key=lambda r: (int(r['image_id']), int(r['annotation_id'])))
    L, G = 'B0_TP_system_lost', 'B0_missed_system_gained'
    spec = [('nodule_lost', lambda r: r['label'] == 'nodule' and r['transition'] == L, 3), ('melasma_lost', lambda r: r['label'] == 'melasma' and r['transition'] == L, 3),
            ('hypertrophic_lost', lambda r: r['label'] == 'hypertrophic_scar' and r['transition'] == L, 3), ('atrophic_lost', lambda r: r['label'] == 'atrophic_scar' and r['transition'] == L, 3),
            ('tiny_lost', lambda r: r['size'] == 'lt8px' and r['transition'] == L, 3), ('nodule_gained', lambda r: r['label'] == 'nodule' and r['transition'] == G, 2),
            ('hypertrophic_gained', lambda r: r['label'] == 'hypertrophic_scar' and r['transition'] == G, 2), ('tiny_gained', lambda r: r['size'] == 'lt8px' and r['transition'] == G, 3),
            ('open_comedo_or_papule_lost', lambda r: r['routed_to'] == 'NB1' and r['size'] != 'lt8px' and r['transition'] == L, 2),
            ('open_comedo_or_papule_gained', lambda r: r['routed_to'] == 'NB1' and r['size'] != 'lt8px' and r['transition'] == G, 2)]
    chosen, carry = [], 0
    for name, f, n in spec:
        rs = by([r for r in held if f(r)])[:n+carry]
        carry = n+carry-len(rs)
        chosen += [(name, r) for r in rs]
    chosen = chosen[:24]
    ss = read_json(RR/'threshold_search/summary.json')
    th = dict(B0={int(k): v for k, v in ss['B0_held'].items()}, SYS={int(k): v for k, v in ss['SYS_held'].items()})
    recs = dict(B0={r['image_id']: r for r in read_jsonl(PILOT_R/'validation/B0/predictions.jsonl')}, SYS={r['image_id']: r for r in read_jsonl(RR/'predictions/predictions.jsonl')})
    ann = {a['id']: a for a in coco['annotations']}
    ims = {i['id']: i for i in coco['images']}
    sheet = Image.new('RGB', (4*610, 6*330), '#222')
    d0 = ImageDraw.Draw(sheet)
    cache, cases = {}, []
    for i, (name, r) in enumerate(chosen):
        a = ann[int(r['annotation_id'])]
        iid = a['image_id']
        if iid not in cache:
            cache = {iid: load_image(ims[iid])[:, :, ::-1]}
        img = cache[iid]
        x, y, w, h = a['bbox']
        side = max(160, 3*max(w, h))
        cx, cy = x+w/2, y+h/2
        x0, y0 = int(max(0, cx-side/2)), int(max(0, cy-side/2))
        x1, y1 = int(min(img.shape[1], cx+side/2)), int(min(img.shape[0], cy+side/2))
        for j, k in enumerate(['B0', 'SYS']):
            t = th[k][iid]
            pic = Image.fromarray(np.ascontiguousarray(img[y0:y1, x0:x1])).convert('RGB')
            s = 300/max(pic.size)
            pic = pic.resize((max(1, int(pic.size[0]*s)), max(1, int(pic.size[1]*s))))
            d = ImageDraw.Draw(pic)
            for q in recs[k][iid]['predictions']:
                if q['detector_score'] < t[q['class_id']]:
                    continue
                b = q['bbox_xyxy']
                if b[2] < x0 or b[0] > x1 or b[3] < y0 or b[1] > y1:
                    continue
                col = ('magenta' if q.get('source') == 'NB1' else 'red') if q['class_id'] == a['category_id']-1 else 'orange'
                d.rectangle([(b[0]-x0)*s, (b[1]-y0)*s, (b[2]-x0)*s, (b[3]-y0)*s], outline=col, width=1)
            d.rectangle([(x-x0)*s, (y-y0)*s, (x+w-x0)*s, (y+h-y0)*s], outline='lime', width=2)
            d.text((3, 3), f"{'B0' if k == 'B0' else 'B0+NB1'} {'TP' if r[k+'_TP'] == 'True' else 'miss'}", fill='yellow')
            canvas = Image.new('RGB', (300, 300), '#111')
            canvas.paste(pic, (0, 0))
            sheet.paste(canvas, ((i % 4)*610+j*305, (i//4)*330))
        d0.text(((i % 4)*610+3, (i//4)*330+302), f"{name} img{iid} ann{a['id']} {r['label']} {r['size']}", fill='white')
        cases.append(dict(group=name, annotation_id=a['id'], image_id=iid, label=r['label'], size=r['size'], transition=r['transition']))
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=90)
    return cases


def main():
    task('R-05', 'IN_PROGRESS', 'analysis')
    with session('cpu', 'R-05_analysis'):
        tr = list(csv.DictReader(open(RR/'GT_transitions.csv', encoding='utf8')))
        focus = [r for r in tr if r['transition'] in ('B0_TP_system_lost', 'B0_missed_system_gained') and (r['label'] in FOCUS or r['size'] == 'lt8px')]
        write_csv(RR/'focus_lost_gained_by_id.csv', focus, list(focus[0]))
        ss = read_json(RR/'threshold_search/summary.json')
        b0r = read_jsonl(PILOT_R/'validation/B0/predictions.jsonl')
        syr = read_jsonl(RR/'predictions/predictions.jsonl')
        mc = {}
        for scope, tb, ts in [('merged_held40', {int(k): v for k, v in ss['B0_held'].items()}, {int(k): v for k, v in ss['SYS_held'].items()}), ('full40_refit', ss['B0_full'], ss['SYS_full'])]:
            mc[scope] = dict(B0=multiclass(b0r, tb, lambda p: 'B0'), SYSTEM=multiclass(syr, ts, lambda p: p['source']))
        g = read_json(RR/'gates.json')['SYSTEM']
        comp = {(r['model'], r['scope']): r for r in csv.DictReader(open(RR/'comparison.csv', encoding='utf8'))}
        pc = {(r['model'], r['scope'], r['label']): r for r in csv.DictReader(open(RR/'per_class.csv', encoding='utf8'))}
        dep = comp[('B0', 'full40_fixed')]
        hs = comp[('B0+NB1_routed', 'merged_held40')]
        margins = dict(recall_gain=dict(required=float(dep['recall'])+.02, observed=float(hs['recall'])),
                       FP_per_image=dict(required_max=float(dep['FP_per_image'])*.95, observed=float(hs['FP_per_image'])),
                       recall_nodule=dict(required=float(pc[('B0', 'full40_fixed', 'nodule')]['recall']), observed=float(pc[('B0+NB1_routed', 'merged_held40', 'nodule')]['recall']),
                                          note='B0 itself scores 17/32 under merged-held vs 18/32 at deployed thresholds; system 17/32 held'))
        cases = panel(tr, RR/'panel/system_vs_B0_changes.jpg')
        write_json(RR/'analysis.json', dict(at=now(), focus_rows=len(focus), focus_counts={f"{r['scope']}|{r['label']}|{r['transition']}": c for r, c in [] } or dict(Counter(f"{r['scope']}|{r['label'] if r['label'] in FOCUS else 'other'}{'|tiny' if r['size'] == 'lt8px' else ''}|{r['transition']}" for r in focus)),
                                            same_region_multiclass=mc, held_vs_deployed_margins=margins, panel_cases=cases))
    task('R-05', 'IN_PROGRESS', 'analysis written; panel pending direct review')
    print(margins, mc, flush=True)


if __name__ == '__main__':
    main()
