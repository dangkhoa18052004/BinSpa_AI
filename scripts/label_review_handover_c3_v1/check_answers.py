"""Check a returned reviewer CSV for format/completeness ONLY (no analysis of answers, no decision rules).

python scripts/label_review_handover_c3_v1/check_answers.py <ket_qua_review_XXX.csv> [more.csv ...]
Writes nothing; prints a per-file report. Analysis must wait until all reviewers are done (LCA-1 §8).
"""
import csv, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FORM = ROOT/'reports/c2_label_lineage_audit_v1/review_package/convention_review_form.csv'
C8 = ['closed_comedo', 'open_comedo', 'papule', 'pustule', 'nodule', 'melasma', 'atrophic_scar', 'hypertrophic_scar']
C10 = C8+['nevus', 'other']
META = ('item', 'sheet', 'position', 'split', 'annotation_id', 'image_id', 'module')
VALID = dict(Q1_unit={'a', 'b', 'c', 'd', 'e'}, Q2_extent={'yes', 'too_large', 'too_small', 'unsure'},
             Q3_class={'yes', 'unsure'} | {'no:'+c for c in C10}, Q4_image_quality={'yes', 'no'},
             F1_nonTarget_meaning={'none', 'unsure'} | set(C8), F2_other_scope={'single', 'region', 'uncertain-class', 'unsure'})


def check(path, form, author_label):
    raw = Path(path).read_text(encoding='utf-8-sig')
    rows = list(csv.DictReader(raw.splitlines()))
    errs, warn = [], []
    cols = list(rows[0].keys()) if rows else []
    if cols != list(form[next(iter(form))].keys()):
        errs.append(f'columns differ from source form: {cols}')
    want = {k for k, r in form.items() if r['module'] != 'M4_identity'}
    got = Counter(r['item'] for r in rows)
    if set(got) != want:
        errs.append(f'item set differs: missing {sorted(want-set(got))[:5]} extra {sorted(set(got)-want)[:5]}')
    if any(v > 1 for v in got.values()):
        errs.append(f'duplicate items: {[k for k, v in got.items() if v > 1][:5]}')
    rids = {r['reviewer_id'] for r in rows if r['reviewer_id']}
    if len(rids) != 1:
        errs.append(f'reviewer_id must be exactly one value, got {sorted(rids)}')
    done = Counter(); total = Counter()
    for r in rows:
        f = form.get(r['item'])
        if not f:
            continue
        for k in META:
            if r[k] != f[k]:
                errs.append(f"{r['item']}: metadata {k} changed ({r[k]!r} != {f[k]!r})")
        m = r['module']; total[m] += 1
        for k, ok in VALID.items():
            if r[k] and r[k] not in ok:
                errs.append(f"{r['item']}: invalid {k}={r[k]!r}")
        if m == 'M2_convention':
            need = ['Q1_unit', 'Q3_class', 'Q4_image_quality'] + (['Q2_extent'] if r['Q1_unit'] in ('a', 'b') else [])
            if r['Q2_extent'] and r['Q1_unit'] not in ('a', 'b'):
                errs.append(f"{r['item']}: Q2_extent given but Q1_unit={r['Q1_unit']!r}")
            if r['F1_nonTarget_meaning'] or r['F2_other_scope']:
                errs.append(f"{r['item']}: M3 field filled on M2 item")
        else:
            need = ['F1_nonTarget_meaning'] + (['F2_other_scope'] if author_label.get(r['item']) == 'other' else [])
            if any(r[k] for k in ('Q1_unit', 'Q2_extent', 'Q3_class', 'Q4_image_quality')):
                errs.append(f"{r['item']}: M2 field filled on M3 item")
        if all(r[k] for k in need):
            done[m] += 1
            if not r['reviewer_id'] or not r['reviewed_at']:
                errs.append(f"{r['item']}: answered but reviewer_id/reviewed_at empty")
    status = 'FORMAT_ERROR' if errs else ('COMPLETE' if sum(done.values()) == sum(total.values()) else 'PARTIAL')
    print(f'== {path}\n   status {status} | reviewer {sorted(rids)} | complete M2 {done["M2_convention"]}/{total["M2_convention"]}, M3 {done["M3_nonTarget_FP"]}/{total["M3_nonTarget_FP"]}')
    for e in errs[:30]:
        print('   ERROR', e)
    if len(errs) > 30:
        print(f'   ... {len(errs)-30} more errors')
    return status, sorted(rids)


def main():
    form = {r['item']: r for r in csv.DictReader(open(FORM, encoding='utf8'))}
    import json, re
    items = json.loads(re.search(r'window\.ITEMS = (\[.*?\]);', (ROOT/'reports/label_review_handover_c3_v1/goi_review/items.js').read_text(encoding='utf8'), re.S).group(1))
    author_label = {i['item']: i['author_label'] for i in items}
    res = [check(p, form, author_label) for p in sys.argv[1:]]
    ids = [r for _, rs in res for r in rs]
    complete = {r for s, rs in res if s == 'COMPLETE' for r in rs}
    print(f'\nreviewers with COMPLETE files: {len(complete)} {sorted(complete)}')
    if len(ids) != len(set(ids)):
        print('WARNING: the same reviewer_id appears in more than one file')
    print('status for analysis:', 'NOT_RUN' if not complete else ('SINGLE_READER_DESCRIPTIVE' if len(complete) == 1 else 'TWO_READERS_READY (analysis per locked LCA-1R rules, separate plan)'))


if __name__ == '__main__':
    main()
