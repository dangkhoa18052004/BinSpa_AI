"""P14: validation comparison of the locked benchmark runs and finalist choice (G3).

python -m scripts.skin_multicondition_v1.compare_detectors
Reads only val predictions already written by the runs; never touches test. Applies
benchmark_lock.json.selection: rank recipes by AP_primary, finalists = top two architectures by their
best recipe. Per-class thresholds are fitted on val (max F1, tie -> higher) for recall/F1 reporting only.
"""
import argparse
import csv

from .common import DATA, REPORT, RUNS, LABELS, GROUPS, now, sha, read_json, read_jsonl, write_json
from .evaluation.evaluator import evaluate, fit_thresholds

NO_EFFECT_AP50=0.01   # a class/group with GT but AP50 below this is flagged as not detected effectively


def prediction_file(row):
    run=RUNS/row['run_id']
    if row['model']=='yolo26s':
        return run/f"val_epoch_{int(row['best_epoch'])}.jsonl"   # native val profile used for AP_primary (D009)
    return run/'val_predictions.jsonl'                          # best.pt reloaded predictions


def analyse(coco, row):
    path=prediction_file(row)
    records=read_jsonl(path)
    thresholds=fit_thresholds(coco,records,'val')
    m=evaluate(coco,records,thresholds)
    recorded=float(row['AP_primary'])
    if abs(m['AP_primary']-recorded)>1e-6:
        raise RuntimeError(f"{row['run_id']}: recomputed AP {m['AP_primary']} != recorded {recorded}")
    per_class={k:dict(AP50_95=v['AP50_95'],AP50=v['AP50'],gt=v['gt'],threshold=v['threshold'],
                      precision=v['precision'],recall=v['recall'],F1=v['F1']) for k,v in m['per_class'].items()}
    group_ap50={g:sum(per_class[LABELS[k]]['AP50'] for k in ids)/len(ids) for g,ids in GROUPS.items()}
    groups={g:dict(m['groups'][g],AP50=group_ap50[g]) for g in GROUPS}
    flags=[f'class:{k}' for k,v in per_class.items() if v['gt'] and v['AP50']<NO_EFFECT_AP50]
    flags+=[f'group:{g}' for g,v in groups.items() if v['AP50']<NO_EFFECT_AP50]
    manifest=read_json(RUNS/row['run_id']/'run_manifest.json')
    lat=manifest.get('latency') or {}
    return dict(run_id=row['run_id'],model=row['model'],recipe=row['recipe'],seed=int(row['seed']),
                best_epoch=int(row['best_epoch']),actual_epochs=int(row['actual_epochs']),stopped=row['stopped'],
                AP_primary=m['AP_primary'],AP50=m['dense']['AP50'],COCO_maxDets100=m['coco_maxDets100']['AP50_95'],
                worst_group_AP=min(v['AP50_95'] for v in groups.values()),macro_F1_val_thresholds=m['macro_F1'],
                FP_per_image=m['FP_per_image'],groups=groups,per_class=per_class,coverage_flags=flags,
                latency_p95_ms=dict(model_only=lat.get('model_only_ms',{}).get('p95'),end_to_end=lat.get('end_to_end_ms',{}).get('p95')),
                peak_reserved_gb=float(row['peak_reserved_gb']) if row['peak_reserved_gb'] else None,
                predictions=str(path.relative_to(RUNS.parent.parent)).replace('\\','/'),predictions_sha256=sha(path),
                thresholds_val_fitted=thresholds,ceiling_hit=row['stopped']=='epoch_ceiling')


def markdown(out):
    f=lambda x:'—' if x is None else f'{x:.3f}'
    lines=['# P14 — So sánh detector trên val (skin_multicondition_v1)','',
           f"Tạo lúc {out['at']}. Chỉ dùng val (40 ảnh); test chưa được đọc. Quy tắc: `gates/benchmark_lock.json` → `selection`.",'',
           '## Xếp hạng recipe theo AP_primary (AP50–95, cap 500)','',
           '| # | Model | Recipe | AP_primary | AP50 | AP mụn | AP nám | AP sẹo | AP nhóm thấp nhất | Macro F1* | Epoch tốt nhất / chạy | Dừng | Cờ |',
           '|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|']
    for i,r in enumerate(out['runs'],1):
        g=r['groups']
        lines.append(f"| {i} | {r['model']} | {r['recipe']} | {f(r['AP_primary'])} | {f(r['AP50'])} | {f(g['acne']['AP50_95'])} | "
                     f"{f(g['melasma']['AP50_95'])} | {f(g['scar']['AP50_95'])} | {f(r['worst_group_AP'])} | {f(r['macro_F1_val_thresholds'])} | "
                     f"{r['best_epoch']} / {r['actual_epochs']} | {r['stopped']} | {', '.join(r['coverage_flags']) or '—'} |")
    lines+=['','\\* Macro F1 với ngưỡng tối ưu trên chính val, chỉ để mô tả (lạc quan), không dùng để chọn.','',
            '## AP50–95 theo lớp (recipe tốt nhất của mỗi kiến trúc)','',
            '| Lớp | GT val | '+' | '.join(a['model'] for a in out['architectures'])+' |',
            '|---|---:|'+'---:|'*len(out['architectures'])]
    best={a['model']:next(r for r in out['runs'] if r['run_id']==a['best_run_id']) for a in out['architectures']}
    for k in LABELS:
        gt=next(iter(best.values()))['per_class'][k]['gt']
        lines.append(f'| {k} | {gt} | '+' | '.join(f(best[a['model']]['per_class'][k]['AP50_95']) for a in out['architectures'])+' |')
    lines+=['','## Kiến trúc (recipe tốt nhất)','','| # | Kiến trúc | Recipe | AP_primary | Cách hạng sau ±0.01? | Latency p95 model / e2e (ms) |','|---:|---|---|---:|---|---|']
    for i,a in enumerate(out['architectures'],1):
        lat=a['latency_p95_ms']
        lines.append(f"| {i} | {a['model']} | {a['best_recipe']} | {f(a['AP_primary'])} | {'trong 0.01 với hạng kế' if a['within_tie_of_next'] else '—'} | "
                     f"{f(lat['model_only']) if lat['model_only'] else 'chưa đo'} / {f(lat['end_to_end']) if lat['end_to_end'] else 'chưa đo'} |")
    fin=out['finalists']
    lines+=['',f"## Finalist: {fin[0]['model']} ({fin[0]['recipe']}) và {fin[1]['model']} ({fin[1]['recipe']})",'']
    lines+=[f'- {n}' for n in out['notes']]
    return '\n'.join(lines)+'\n'


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    lock=read_json(REPORT/'gates/benchmark_lock.json')
    coco=read_json(DATA/'coco/val.json')
    with (REPORT/'detector_runs.csv').open(encoding='utf-8') as fh:
        rows=[r for r in csv.DictReader(fh)]
    queued={q['run_id'] for q in lock['queue']}
    rows=[r for r in rows if r['run_id'] in queued]
    if len(rows)!=len(queued) or any(r['status']!='COMPLETE' for r in rows):
        raise RuntimeError('benchmark queue incomplete')
    runs=sorted((analyse(coco,r) for r in rows),key=lambda r:-r['AP_primary'])
    archs=[]
    for r in runs:
        if r['model'] not in {a['model'] for a in archs}:
            archs.append(dict(model=r['model'],best_recipe=r['recipe'],best_run_id=r['run_id'],AP_primary=r['AP_primary'],
                              worst_group_AP=r['worst_group_AP'],latency_p95_ms=r['latency_p95_ms'],
                              ceiling_hit=r['ceiling_hit'],coverage_flags=r['coverage_flags']))
    for a,b in zip(archs,archs[1:]+[None]):
        a['within_tie_of_next']=bool(b and a['AP_primary']-b['AP_primary']<=lock['selection']['tie_absolute_AP'])
    finalists=[dict(model=a['model'],recipe=a['best_recipe'],seed42_run_id=a['best_run_id'],AP_primary_seed42=a['AP_primary'])
               for a in archs[:2]]
    third=archs[2]
    notes=[f"Finalist theo luật đã khóa: hai kiến trúc có AP_primary của recipe tốt nhất cao nhất. Chênh giữa hạng 2 ({archs[1]['model']}) "
           f"và hạng 3 ({third['model']}) là {archs[1]['AP_primary']-third['AP_primary']:.4f} AP; luật hòa 0.01 chỉ áp dụng ở bước chọn winner (P15), "
           'nên không đổi finalist. Chênh nhỏ như vậy trên 40 ảnh không phải khác biệt chắc chắn.',
           'Recipe B (LR × 0.5) thấp hơn recipe A ở cả năm kiến trúc; cả hai finalist dùng recipe A.',
           'Chạm trần 100 epoch (không tự kéo dài, extension_policy=no_automatic_extension): '+
           (', '.join(f"{r['model']} {r['recipe']} (best {r['best_epoch']})" for r in runs if r['ceiling_hit']) or 'không có')+'.',
           'Cờ coverage: lớp/nhóm có GT nhưng AP50 < 0.01. '+
           ('Không có run nào bị cờ.' if not any(r['coverage_flags'] for r in runs) else 'Xem cột Cờ.'),
           'DSDH chỉ có backbone ImageNet; các model khác khởi tạo từ COCO detection. YOLO validate ở half precision; model harness ở FP32.',
           'YOLO full run không đo latency trong manifest; latency chỉ là tie-breaker cuối, sẽ đo cùng giao thức nếu cần ở P15.']
    out=dict(task='P14',gate='G3',at=now(),split='val',test_read=False,lock_sha256=sha(REPORT/'gates/benchmark_lock.json'),
             selection_rule=lock['selection'],comparison_limits=lock['comparison_limits'],no_effect_AP50=NO_EFFECT_AP50,
             runs=runs,architectures=archs,finalists=finalists,notes=notes,
             gate_checks=dict(all_runs_complete=True,ap_recomputed_matches_recorded=True,per_class_and_group_reported=True,
                              rule_applied='top_two_architectures_by_best_recipe_val_AP_primary'))
    write_json(REPORT/'detector_val_comparison.json',out)
    (REPORT/'detector_val_comparison.md').write_text(markdown(out),encoding='utf-8')
    for a in archs:
        print(f"{a['model']:12s} {a['best_recipe']} AP={a['AP_primary']:.4f} worst_group={a['worst_group_AP']:.4f} flags={a['coverage_flags']}")
    print('finalists:',[(f['model'],f['recipe']) for f in finalists])


if __name__=='__main__':
    main()
