"""Classifier recipe choice (plan section 6): R1 vs R2 of seed 42 per backbone, mean per-source val_select macro-F1
of the best epoch (recorded by train_v2/train_classifier.py). R2 must beat R1 by more than 0.002. Locked once written.
Writes runs/bench_v1/cls_recipe_selection.json.
Usage: venv/Scripts/python.exe scripts/bench_v1/select_cls_recipe.py
"""
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common_bench import ROOT, RUNS, read_json, write_json  # noqa: E402

OUT = RUNS / 'cls_recipe_selection.json'
CLS = ('effnet', 'convnext')
TIE = 0.002


def cls_run(arch, recipe, seed):
    return ROOT / 'runs/selfie_v1' / f'bench_v1_cls_{arch}_{recipe}_s{seed}'


def main():
    if OUT.exists():
        print('locked:', read_json(OUT)['chosen'])
        return
    scores, chosen = {}, {}
    for arch in CLS:
        s = {r: read_json(cls_run(arch, r, 42) / 'completed.json')['best']['val_mean_source_macro_f1'] for r in ('R1', 'R2')}
        scores[arch] = s
        chosen[arch] = 'R2' if s['R2'] > s['R1'] + TIE else 'R1'
    write_json(OUT, dict(rule=f'mean per-source macro-F1 on val_select crops, R2 needs > R1 + {TIE}', scores=scores,
                         chosen=chosen, locked_utc=datetime.now(timezone.utc).isoformat()))
    print(chosen)


if __name__ == '__main__':
    main()
