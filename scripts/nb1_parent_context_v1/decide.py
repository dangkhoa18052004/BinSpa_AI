"""NB1-10: change panel (held scope, fixed rule) and the plan section-10 decision. No seed43/44, no RF-DETR run, no deploy."""
import csv
import numpy as np
from .common import *


def panel(out):
    from PIL import Image, ImageDraw
    from scripts.post_pilot_inference_audit_v1.engine import load_image
    coco = read_json(DATA/'coco/val.json')
    tr = [r for r in csv.DictReader(open(RN/'GT_transitions.csv', encoding='utf8')) if r['scope'] == 'merged_held40']
    by = lambda rs: sorted(rs, key=lambda r: (int(r['image_id']), int(r['annotation_id'])))
    spec = [('nodule_loss', lambda r: r['label'] == 'nodule' and r['transition'] == 'loss', 4), ('nodule_gain', lambda r: r['label'] == 'nodule' and r['transition'] == 'gain', 4),
            ('hypertrophic_loss', lambda r: r['label'] == 'hypertrophic_scar' and r['transition'] == 'loss', 3), ('hypertrophic_gain', lambda r: r['label'] == 'hypertrophic_scar' and r['transition'] == 'gain', 3),
            ('atrophic_loss', lambda r: r['label'] == 'atrophic_scar' and r['transition'] == 'loss', 3), ('atrophic_gain', lambda r: r['label'] == 'atrophic_scar' and r['transition'] == 'gain', 3),
            ('tiny_loss', lambda r: r['size'] == 'lt8px' and r['transition'] == 'loss', 2), ('tiny_gain', lambda r: r['size'] == 'lt8px' and r['transition'] == 'gain', 2)]
    chosen, carry = [], 0
    for name, f, n in spec:
        rs = by([r for r in tr if f(r)])[:n+carry]
        carry = n+carry-len(rs)
        chosen += [(name, r) for r in rs]
    chosen = chosen[:24]
    ss = read_json(RN/'threshold_search/summary.json')
    th = dict(NB1={int(k): v for k, v in ss['NB1_held'].items()}, B0={int(k): v for k, v in read_json(ROOT/'reports/post_pilot_inference_audit_v1/threshold_search/summary.json')['held_thresholds']['B0_P0'].items()})
    recs = dict(B0={r['image_id']: r for r in read_jsonl(PILOT_R/'validation/B0/predictions.jsonl')}, NB1={r['image_id']: r for r in read_jsonl(RN/'validation/NB1/predictions.jsonl')})
    ann = {a['id']: a for a in coco['annotations']}
    ims = {i['id']: i for i in coco['images']}
    sheet = Image.new('RGB', (4*610, 6*330), '#222')
    d0 = ImageDraw.Draw(sheet)
    cache = {}
    cases = []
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
        for j, k in enumerate(['B0', 'NB1']):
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
                d.rectangle([(b[0]-x0)*s, (b[1]-y0)*s, (b[2]-x0)*s, (b[3]-y0)*s], outline='red' if q['class_id'] == a['category_id']-1 else 'orange', width=1)
            d.rectangle([(x-x0)*s, (y-y0)*s, (x+w-x0)*s, (y+h-y0)*s], outline='lime', width=2)
            d.text((3, 3), f"{k} {'TP' if r[k+'_TP'] == 'True' else 'miss'}", fill='yellow')
            canvas = Image.new('RGB', (300, 300), '#111')
            canvas.paste(pic, (0, 0))
            sheet.paste(canvas, ((i % 4)*610+j*305, (i//4)*330))
        d0.text(((i % 4)*610+3, (i//4)*330+302), f"{name} img{iid} ann{a['id']} {r['label']} {r['size']}", fill='white')
        cases.append(dict(group=name, annotation_id=a['id'], image_id=iid, label=r['label'], size=r['size'], transition=r['transition']))
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=90)
    return cases


def main():
    task('NB1-10', 'IN_PROGRESS', 'panel + decision')
    with session('cpu', 'NB1-10_decide'):
        cases = panel(RN/'panel/NB1_vs_B0_changes.jpg')
        g = read_json(RN/'gates.json')['NB1']
        comp = {(r['model'], r['scope']): r for r in csv.DictReader(open(RN/'comparison.csv', encoding='utf8'))}
        hb, hn = comp[('B0', 'merged_held40')], comp[('NB1_EMA60', 'merged_held40')]
        improved = float(hn['recall']) > float(hb['recall']) or float(hn['small_recall']) > float(hb['small_recall'])
        ex = read_json(RN/'export_verification.json')
        technical_ok = ex['EMA']['matches_last_checkpoint_fp16'] and read_json(UN/'train/run_manifest.json')['status'] == 'COMPLETE'
        if not technical_ok:
            row, action, quality = 'technical error', 'FIX_AND_REPRODUCE_AFFECTED_PART', 'INCOMPLETE'
        elif g['passes']:
            row, action, quality = 'NB1 passes all gates', 'PLAN_SEED43_44_CONFIRMATION_WITH_LOCKED_PROTOCOL', 'QUALIFIED_FOR_CONFIRMATION'
        elif improved:
            row, action, quality = 'recall/tiny up but protected/P/FP/AP fail', 'KEEP_B0_REPORT_TRADEOFF_NO_RESCUE', 'NOT_QUALIFIED'
        else:
            row, action, quality = 'NB1 not improved, no execution error', 'CLOSE_NB1_PROPOSE_RFDETR_SMALL_V1_REEVALUATION', 'NOT_QUALIFIED'
        failed = {k: g[k]['failed'] for k in ['full_vs_deployed', 'full_vs_B0_refit', 'held_vs_deployed', 'held_vs_B0_refit']}
        d = dict(at=now(), execution='COMPLETE' if technical_ok else 'TECHNICAL_FAILURE', quality=quality, decision_row=row, next_action=action, gate_failures=failed,
                 unsupported_protected=g['unsupported_protected'], held=dict(B0={k: float(hb[k]) for k in ['recall', 'small_recall', 'precision', 'FP_per_image', 'AP500']},
                 NB1={k: float(hn[k]) for k in ['recall', 'small_recall', 'precision', 'FP_per_image', 'AP500']}), recall_or_tiny_improved=improved,
                 seed43_44_started=False, RFDETR_run=False, deployed=False, serving_changed=False, B0_kept=quality != 'QUALIFIED_FOR_CONFIRMATION' or True,
                 limits='Development validation 40 images reused; 8 inferred groups (not patients); one seed; annotation trust not independently verified.')
        write_json(RN/'decision.json', d)
        nxt = {'PLAN_SEED43_44_CONFIRMATION_WITH_LOCKED_PROTOCOL': 'Lập vòng xác nhận seed 43/44 với đúng protocol/manifest/recipe đã khóa, kèm kiểm chi phí và robustness. Vòng này **không** tự chạy seed hay deploy; B0 vẫn đang phục vụ.',
               'KEEP_B0_REPORT_TRADEOFF_NO_RESCUE': 'Giữ B0. NB1 có tăng recall/tiny nhưng trượt gate lớp bảo vệ/P/FP/AP; trade-off theo ID nằm trong `GT_transitions.csv` và panel. Không tăng epoch/LR/ratio hay chọn checkpoint khác để cứu NB1.',
               'CLOSE_NB1_PROPOSE_RFDETR_SMALL_V1_REEVALUATION': 'Đóng NB1, giữ B0. Bước tiếp duy nhất: re-evaluation các checkpoint RF-DETR Small V1 còn lại (hash đã khớp trong `reports/post_pilot_inference_audit_v1/baseline_inventory.json`) bằng evaluator/threshold search/gate chung, trước mọi retraining kiến trúc khác.',
               'FIX_AND_REPRODUCE_AFFECTED_PART': 'Khoanh vùng lỗi kỹ thuật, lưu minimal reproduction, sửa và tái lập phần bị ảnh hưởng; không diễn giải là model thất bại.'}[action]
        (RN/'NEXT_ACTION.md').write_text(f"# Bước tiếp theo duy nhất\n\n**{action}** — bảng mục 10: {row}.\n\n{nxt}\n", encoding='utf-8')
        v = read_json(RN/'visual_review.json') if (RN/'visual_review.json').exists() else []
        v.append(dict(at=now(), panel=str(RN/'panel/NB1_vs_B0_changes.jpg'), cases=cases, viewed_directly=False, note='pending direct view'))
        write_json(RN/'visual_review.json', v)
    print(d, flush=True)


if __name__ == '__main__':
    main()
