"""Lock the five-detector benchmark (end of P08-P11, before P12) once every G2 gate has passed.

python -m scripts.skin_multicondition_v1.lock_benchmark
Writes gates/benchmark_lock.json (hashes of every result-affecting file) and the stage-C queue.
Refuses to lock while any detector pilot is missing/failed, unless --exclude names it with a reason
(then it is reported as 'not completed', never replaced by another model).
"""
import argparse

from .common import ROOT, CONFIG, REPORT, now, sha, read_json, write_json, code_snapshot

MODELS=['yolo26s','rtdetrv2_s','rfdetr_s','frcnn_v2','dsdh']
RESULT_FILES=['configs/skin_multicondition_v1/benchmark.yaml','configs/skin_multicondition_v1/labels.yaml',
              'scripts/skin_multicondition_v1/evaluation/evaluator.py','scripts/skin_multicondition_v1/common.py',
              'scripts/skin_multicondition_v1/adapters/yolo.py','scripts/skin_multicondition_v1/adapters/records.py',
              'scripts/skin_multicondition_v1/adapters/augment.py','scripts/skin_multicondition_v1/adapters/torch_harness.py',
              'scripts/skin_multicondition_v1/adapters/frcnn_v2.py','scripts/skin_multicondition_v1/adapters/rtdetrv2.py',
              'scripts/skin_multicondition_v1/adapters/rfdetr.py','scripts/skin_multicondition_v1/adapters/dsdh.py',
              'scripts/skin_multicondition_v1/train_detector.py','scripts/skin_multicondition_v1/train_yolo.py',
              'datasets/skin_multicondition_v1/manifest.jsonl']


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--exclude',action='append',default=[],help='model=reason (documented non-reproduction)')
    a=p.parse_args()
    excluded=dict(x.split('=',1) for x in a.exclude)
    gates={}
    for m in MODELS:
        if m in excluded:
            gates[m]=dict(status='NOT_COMPLETED',reason=excluded[m]); continue
        g=read_json(REPORT/'gates'/('G2.json' if m=='yolo26s' else f'G2_{m}.json'))
        if g['status']!='PASS':
            raise RuntimeError(f'G2 not passed for {m}')
        if m!='yolo26s':
            recipe=CONFIG/'detectors'/f'{m}.yaml'
            if g['recipe_sha256']!=sha(recipe):
                raise RuntimeError(f'{m} recipe changed after its G2 pilot')
            RESULT_FILES.append(str(recipe.relative_to(ROOT)).replace('\\','/'))
        gates[m]=dict(status='PASS',run_id=g.get('run_id'),at=g['at'])
    files={f:sha(ROOT/f) for f in dict.fromkeys(RESULT_FILES)}
    bench=__import__('yaml').safe_load((CONFIG/'benchmark.yaml').read_text(encoding='utf-8'))
    runs=[]
    for recipe in ('A','B'):
        for m in MODELS:
            if m in excluded:
                continue
            runs.append(dict(model=m,recipe=recipe,seed=42,run_id=f'skin_multicondition_v1_{m}_{recipe}_s42_full_20261110_01'))
    lock=dict(status='LOCKED',at=now(),review_type='self_check_not_independent',gates=gates,files=files,
              code_snapshot_sha256=code_snapshot()['sha256'],selection=bench['selection'],budget=bench['budget'],
              numerics=dict(yolo='Ultralytics native (AMP train, half val, D009 profile)',
                            torch_harness='fp16 autocast train, fp32 eval, TF32 off (D023, D025)'),
              comparison_limits=['pretraining differs: YOLO/FRCNN/RT-DETR/RF-DETR COCO detection checkpoints, DSDH ImageNet backbone only',
                                 'query capacity: RT-DETRv2 500 queries; RF-DETR 300 learned queries with top-500 output; two-stage models 1000 RPN proposals',
                                 'NMS: YOLO26/DETRs none; FRCNN/DSDH native class-wise 0.5',
                                 'YOLO validation in half precision vs fp32 for torch harness models',
                                 'small val (40 images, inferred groups), used for checkpoint, recipe and threshold selection'],
              queue=runs)
    write_json(REPORT/'gates/benchmark_lock.json',lock)
    write_json(CONFIG/'queue_stage_c.json',dict(at=now(),lock='reports/skin_multicondition_v1/gates/benchmark_lock.json',runs=runs))
    print('LOCKED',len(runs),'runs;',{m:g['status'] for m,g in gates.items()})


if __name__=='__main__':
    main()
