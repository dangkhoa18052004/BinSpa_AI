"""Build the reviewer handover for LCA-1R (M2 convention + M3 nonTarget FP) from EXISTING panels.

No new sampling, no new audit items, no answers filled. The script only:
  * crops each existing case out of reports/c2_label_lineage_audit_v1/panel/<sheet> (image panes only;
    the technical caption with model status TP/FN, score and recurrence is dropped to reduce bias),
  * writes items.js (item metadata for the offline review page) and ITEM_MAP.csv (crop -> sheet/position),
  * copies the two near-duplicate identity sheets into the folder for the data owner (not the reviewer),
  * records sha256 of the source form/panels so a returned answer file can be checked against them.
Run: python scripts/label_review_handover_c3_v1/build.py
"""
import csv, hashlib, json, random, re, shutil
from datetime import datetime, timezone, timedelta
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT/'reports/c2_label_lineage_audit_v1'
PANEL, FORM = SRC/'panel', SRC/'review_package/convention_review_form.csv'
OUT = ROOT/'reports/label_review_handover_c3_v1'
PKG = OUT/'goi_review'
# sheet geometry from scripts/c2_label_lineage_audit_v1/panels.py (PANE=380, HEAD=44, legend 34, row sep 8, col sep 12)
PANE, HEAD, LEG, RSEP, CSEP, PER_ROW = 380, 44, 34, 8, 12, 2
CLASSES8 = ['closed_comedo', 'open_comedo', 'papule', 'pustule', 'nodule', 'melasma', 'atrophic_scar', 'hypertrophic_scar']


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    idx = json.loads((PANEL/'panel_index.json').read_text(encoding='utf8'))
    cap = {c['case_id']: c.get('caption', []) for c in idx['cases']}
    rows = list(csv.DictReader(open(FORM, encoding='utf8')))
    assert len(rows) == 248, len(rows)
    assert not any(r[k].strip() for r in rows for k in ('Q1_unit', 'Q2_extent', 'Q3_class', 'Q4_image_quality', 'F1_nonTarget_meaning', 'F2_other_scope', 'reviewer_id', 'reviewed_at')), 'source form is not blank'
    (PKG/'anh').mkdir(parents=True, exist_ok=True)
    items, imap = [], []
    for r in rows:
        if r['module'] == 'M4_identity':
            continue
        pos = int(r['position']); row, col = divmod(pos, PER_ROW)
        x0 = col*(2*PANE+CSEP); y0 = LEG+row*(HEAD+PANE+RSEP)+HEAD
        sheet = Image.open(PANEL/r['sheet'])
        crop = sheet.crop((x0, y0, x0+2*PANE, y0+PANE))
        assert crop.size == (2*PANE, PANE)
        fn = re.sub(r'[^A-Za-z0-9_-]', '_', r['item'])+'.jpg'
        crop.save(PKG/'anh'/fn, quality=92)
        c = cap[r['item']]
        if r['module'] == 'M2_convention':
            m = re.search(r"src '([a-z_]+)'", c[0]); stated = m.group(1); author = ''
            assert stated in ('nodule', 'hypertrophic_scar'), stated
        else:
            m = re.search(r'\| (nevus|other) \d+', c[1]); author = m.group(1); stated = ''
        items.append(dict(item=r['item'], module=r['module'], img='anh/'+fn, stated_class=stated, author_label=author,
                          meta={k: r[k] for k in ('sheet', 'position', 'split', 'annotation_id', 'image_id')}))
        imap.append(dict(item=r['item'], crop='goi_review/anh/'+fn, sheet=r['sheet'], position=pos, split=r['split'],
                         annotation_id=r['annotation_id'], image_id=r['image_id'], module=r['module']))
    # presentation order: M2 first (LCA-1R §10 priority), then M3; within module shuffled with fixed seed 2026 (LCA-1 §3)
    m2 = [i for i in items if i['module'] == 'M2_convention']; m3 = [i for i in items if i['module'] == 'M3_nonTarget_FP']
    random.Random(2026).shuffle(m2); random.Random(2026).shuffle(m3)
    ordered = m2+m3
    for n, i in enumerate(ordered, 1):
        i['n'] = n
    (PKG/'items.js').write_text('window.ITEMS = '+json.dumps(ordered, ensure_ascii=False, indent=0)+';\nwindow.FORM_COLUMNS = '
                                + json.dumps(list(rows[0].keys()))+';\nwindow.CLASSES8 = '+json.dumps(CLASSES8)+';\n', encoding='utf8')
    with open(OUT/'ITEM_MAP.csv', 'w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, list(imap[0])); w.writeheader(); w.writerows(imap)
    # identity sheets -> data owner folder (source-record question, LCA1R amendment #5)
    (OUT/'cho_tac_gia_du_lieu').mkdir(exist_ok=True)
    for s in ('ND_155_256.jpg', 'ND_86_68.jpg'):
        shutil.copy2(PANEL/s, OUT/'cho_tac_gia_du_lieu'/s)
    src = {str(p.relative_to(ROOT).as_posix()): sha(p) for p in [FORM, PANEL/'panel_index.json', *sorted(PANEL.glob('*.jpg'))]}
    out = dict(at=datetime.now(timezone(timedelta(hours=7))).isoformat(), source_form_blank=True, items_reviewer=len(ordered),
               M2=len(m2), M3=len(m3), M4_to_data_owner=2, order_seed=2026, source_sha256=src,
               package_sha256={str(p.relative_to(OUT).as_posix()): sha(p) for p in sorted(PKG.rglob('*')) if p.is_file()},
               note='crops of existing LCA-1R panels; captions (model status, score, recurrence) removed; no answers filled')
    (OUT/'BUILD_MANIFEST.json').write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding='utf8')
    print('items', len(ordered), 'M2', len(m2), 'M3', len(m3))


if __name__ == '__main__':
    main()
