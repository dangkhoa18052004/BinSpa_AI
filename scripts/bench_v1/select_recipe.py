"""Recipe choice per detector (plan section 6, step 2): R1 vs R2 of seed 42 after stage C, on val_select only.

Score = mean per-source mAP50-95 with the common evaluator (eval_detectors.py). R2 must beat R1 by more than 0.002
to be chosen (R1 is the existing recipe). Once written, the choice is locked: the file is never rewritten.
Writes runs/bench_v1/recipe_selection.json and runs/bench_v1/det/<arch>_<recipe>_s42/C/eval_val_select.json.
Usage: venv/Scripts/python.exe scripts/bench_v1/select_recipe.py
"""
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common_bench import ARCHS, RUNS, best_weights, read_json, run_dir, write_json  # noqa: E402
from eval_detectors import evaluate  # noqa: E402

OUT = RUNS / 'recipe_selection.json'
TIE = 0.002


def scored(arch, recipe):
    f = run_dir(arch, recipe, 42, 'C') / 'eval_val_select.json'
    if not f.exists():
        write_json(f, evaluate(arch, best_weights(arch, recipe, 42, 'C')))
    return read_json(f)


def main():
    if OUT.exists():
        print('locked:', read_json(OUT)['chosen'])
        return
    for arch in ARCHS:
        for r in ('R1', 'R2'):
            if not (run_dir(arch, r, 42, 'C') / 'completed.json').exists():
                raise SystemExit(f'{arch} {r} stage C not complete')
    rows, chosen = {}, {}
    for arch in ARCHS:
        s = {r: scored(arch, r)['mean_source_mAP50_95'] for r in ('R1', 'R2')}
        rows[arch] = s
        chosen[arch] = 'R2' if s['R2'] > s['R1'] + TIE else 'R1'
    write_json(OUT, dict(rule=f'mean per-source mAP50-95 on val_select, R2 needs > R1 + {TIE}', scores=rows, chosen=chosen,
                         locked_utc=datetime.now(timezone.utc).isoformat()))
    print(chosen)


if __name__ == '__main__':
    main()
