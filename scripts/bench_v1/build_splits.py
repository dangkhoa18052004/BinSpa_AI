"""Benchmark data lists (plan section 3): val_select / val_cal and the stage A/B/C train/val lists.

- Validation photos = datasets/selfie_v1/det_v1 val (the evaluator's val photos minus the ACNE04 photos the deployed
  detector was trained on, so the deployed checkpoints can be scored on the same photos). They are split by lineage
  group into val_select (checkpoint and recipe choice) and val_cal (calibration and display thresholds), 50/50 by
  photo count within each source, seeded (42).
- Train lists point at det_v1 train files: stage A = ACNE04 originals, B = ACNE04 + ACNE-DET author originals,
  C = every det_v1 train file (incl. phone copies, ACNE-DET repeats, DetectDataSkin-2, xnbio).
- Leak checks: every train file maps to a lineage record of role train; no lineage group is in train and in a val
  half; the two val halves share no group. Any failure stops the build.
Writes datasets/selfie_v1/bench_v1/{val_split.json, stage_*_{train,val_select,val_cal}.txt, stage_*.yaml, build.json}.
Usage: venv/Scripts/python.exe scripts/bench_v1/build_splits.py
"""
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common_bench import BENCH_DATA, DET_V1, ROOT, STAGES, data_yaml, write_json  # noqa: E402

LINEAGE = ROOT / 'datasets/selfie_v1/lineage.jsonl'
SOURCES = ('acnedet_author', 'detectdataskin2', 'xnbio', 'acne04')  # longest prefix first
COPY = re.compile(r'_(phone|rep\d+)$')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def parse(name):
    stem = Path(name).stem
    for s in SOURCES:
        if stem.startswith(s + '_'):
            rest = stem[len(s) + 1:]
            m = COPY.search(rest)
            return s, (rest[:m.start()] if m else rest), bool(m)
    raise SystemExit(f'unknown source prefix: {name}')


def main():
    if (BENCH_DATA / 'build.json').exists():
        raise SystemExit(f'{BENCH_DATA} already built; it is frozen for the benchmark (remove it only to start over)')
    lineage = [json.loads(x) for x in LINEAGE.read_text(encoding='utf-8').splitlines()]
    by_key = defaultdict(list)
    for r in lineage:
        by_key[(r['source'], Path(r['path']).stem)].append(r)

    def record(name):
        s, stem, _ = parse(name)
        recs = by_key.get((s, stem), [])
        if len(recs) != 1:
            raise SystemExit(f'{name}: {len(recs)} lineage records')
        return recs[0]

    train = sorted((DET_V1 / 'images/train').glob('*.jpg'))
    val = sorted((DET_V1 / 'images/val').glob('*.jpg'))
    train_groups = set()
    for p in train:
        r = record(p.name)
        if r['role'] != 'train' or r['quarantined']:
            raise SystemExit(f'leak: train file {p.name} has role {r["role"]}')
        train_groups.add(r['lineage_group_id'])
    # split val by lineage group, per source, 50/50 by photo count
    groups = defaultdict(lambda: defaultdict(list))   # source -> group -> files
    for p in val:
        r = record(p.name)
        if r['role'] != 'val':
            raise SystemExit(f'{p.name}: role {r["role"]} in det_v1 val')
        if r['lineage_group_id'] in train_groups:
            raise SystemExit(f'leak: val group {r["lineage_group_id"]} also in train')
        groups[r['source']][r['lineage_group_id']].append(p)
    rng = random.Random(42)
    half = {}
    for src in sorted(groups):
        gids = sorted(groups[src])
        rng.shuffle(gids)
        total, acc = sum(len(groups[src][g]) for g in gids), 0
        for g in gids:
            half[g] = 'val_select' if acc < total / 2 else 'val_cal'
            acc += len(groups[src][g])
    split = {p.name: half[record(p.name)['lineage_group_id']] for p in val}
    sel_groups = {record(n)['lineage_group_id'] for n, h in split.items() if h == 'val_select'}
    cal_groups = {record(n)['lineage_group_id'] for n, h in split.items() if h == 'val_cal'}
    if sel_groups & cal_groups:
        raise SystemExit('a lineage group is in both val halves')
    BENCH_DATA.mkdir(parents=True, exist_ok=True)
    stats = {}
    for stage, spec in STAGES.items():
        if stage == 'C':
            tr = train
        else:
            tr = [p for p in train if parse(p.name)[0] in spec['sources'] and not parse(p.name)[2]]
        lists = dict(train=tr)
        for h in ('val_select', 'val_cal'):
            lists[h] = [p for p in val if split[p.name] == h and parse(p.name)[0] in spec['sources']]
        for k, files in lists.items():
            (BENCH_DATA / f'stage_{stage}_{k}.txt').write_text('\n'.join(p.as_posix() for p in files) + '\n', encoding='utf-8')
        data_yaml(stage).write_text(
            f'path: "{BENCH_DATA.as_posix()}"\ntrain: stage_{stage}_train.txt\nval: stage_{stage}_val_select.txt\n'
            'names:\n  0: acne\n', encoding='utf-8')
        stats[stage] = {k: dict(Counter(parse(p.name)[0] for p in v), total=len(v)) for k, v in lists.items()}
    write_json(BENCH_DATA / 'val_split.json', dict(seed=42, rule='lineage group, per source, 50/50 by photo count',
                                                   split=split, groups=dict(val_select=len(sel_groups), val_cal=len(cal_groups))))
    write_json(BENCH_DATA / 'build.json', dict(
        script=str(Path(__file__).relative_to(ROOT)), script_sha256=sha(__file__), lineage_sha256=sha(LINEAGE),
        det_v1_build_sha256=sha(DET_V1 / 'build.json'), stats=stats,
        files_sha256={p.name: sha(p) for p in sorted(BENCH_DATA.glob('stage_*'))}))
    print(json.dumps(stats, indent=1))


if __name__ == '__main__':
    main()
