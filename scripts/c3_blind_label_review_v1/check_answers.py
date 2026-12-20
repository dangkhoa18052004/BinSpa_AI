"""Check returned blind-module CSVs for format and completeness ONLY (no rates, no join with the branch key).

python scripts/c3_blind_label_review_v1/check_answers.py ket_qua_phan_mu_BS01_....csv [ket_qua_phan_mu_BS02_....csv]
Per file: COMPLETE / PARTIAL / FORMAT_ERROR. Overall: NOT_RUN / SINGLE_READER_DESCRIPTIVE / TWO_READERS_READY.
Analysis (PROTOCOL.json analysis_locked) is a separate, later step; LCA-1 section 8: no interim looks at answer rates.
"""
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT/'reports/c3_blind_label_review_v1/goi_review_mu'
CLASSES8 = ['closed_comedo', 'open_comedo', 'papule', 'pustule', 'nodule', 'melasma', 'atrophic_scar', 'hypertrophic_scar']


def load_items():
    js = (PKG/'items.js').read_text(encoding='utf8')
    items = json.loads(re.search(r'window\.ITEMS = (\[.*?\]);\n', js, re.S).group(1))
    cols = json.loads(re.search(r'window\.FORM_COLUMNS = (\[.*?\]);', js).group(1))
    return [d['item'] for d in items], cols


def check(path, items, cols):
    errs, done, blank = [], 0, 0
    try:
        rows = list(csv.DictReader(open(path, encoding='utf-8-sig', newline='')))
        head = list(rows[0].keys()) if rows else []
    except Exception as ex:  # noqa: BLE001
        return dict(file=str(path), status='FORMAT_ERROR', errors=[repr(ex)])
    if head != cols:
        errs.append(f'columns differ: {head}')
    ids = [r.get('item') for r in rows]
    if sorted(ids) != sorted(items):
        errs.append(f'item set differs: missing {len(set(items)-set(ids))}, extra {len(set(ids)-set(items))}, duplicates {len(ids)-len(set(ids))}')
    rids = {r.get('reviewer_id') for r in rows if r.get('reviewer_id')}
    if len(rids) > 1:
        errs.append(f'more than one reviewer_id: {sorted(rids)}')
    for r in rows:
        k1, k2, k3 = r.get('K1_presence', ''), r.get('K2_class', ''), r.get('K3_second_class', '')
        if not (k1 or k2 or k3):
            blank += 1; continue
        bad = []
        if k1 not in ('yes', 'no', 'unsure', 'na'):
            bad.append('K1')
        need2 = k1 in ('yes', 'unsure')
        if need2 and k2 not in CLASSES8+['unsure_class']:
            bad.append('K2 missing/invalid')
        if not need2 and k2:
            bad.append('K2 given although K1 is no/na')
        need3 = k2 in CLASSES8
        if need3 and (k3 != 'none' and (k3 not in CLASSES8 or k3 == k2)):
            bad.append('K3 missing/invalid')
        if not need3 and k3:
            bad.append('K3 given although K2 is not a class')
        if bad:
            errs.append(f"{r.get('item')}: {', '.join(bad)}")
        else:
            done += 1
    status = 'FORMAT_ERROR' if errs else ('COMPLETE' if done == len(items) else 'PARTIAL')
    return dict(file=str(path), reviewer_id=sorted(rids), status=status, items_complete=done, items_blank=blank, items_total=len(items), errors=errs[:30])


def main():
    items, cols = load_items()
    res = [check(p, items, cols) for p in sys.argv[1:]]
    complete = {tuple(r['reviewer_id']) for r in res if r['status'] == 'COMPLETE'}
    overall = 'NOT_RUN' if not complete else 'SINGLE_READER_DESCRIPTIVE' if len(complete) == 1 else 'TWO_READERS_READY'
    print(json.dumps(dict(files=res, distinct_complete_reviewers=len(complete), overall=overall,
                          note='format/completeness only; no answer rates computed; analysis follows PROTOCOL.json in a separate step'), indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
