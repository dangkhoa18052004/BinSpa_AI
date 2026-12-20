"""Step 7: blank, non-blind convention-review form for a dermatologist (answers are NOT filled by this script or by AI).
python -m scripts.c2_label_lineage_audit_v1.review_package  -> review_package/convention_review_form.csv, review_package/README.md"""
from .common import *

QUESTIONS = {
    'Q1_unit': 'What does this polygon represent? (a) one lesion of the stated class; (b) several lesions of the stated class grouped in one region; (c) a diffuse affected area; (d) a lesion of another class; (e) no lesion visible / cannot assess',
    'Q2_extent': 'If (a) or (b): does the polygon boundary follow the lesion/region extent as you would draw it? (yes / too large / too small / unsure)',
    'Q3_class': 'Is the stated class correct? (yes / no -> which of the 10 author classes / unsure)',
    'Q4_image_quality': 'Is the image sufficient to answer? (yes / no)',
    'Q5_comment': 'Free text',
}
FP_QUESTIONS = {
    'F1_nonTarget_meaning': "The author marked this area as 'nevus' or 'other'. Which, if any, of the 8 target classes is present inside the red box? (none / class / unsure)",
    'F2_other_scope': "If the author label is 'other': is it a single lesion, a region, or an uncertain-class lesion? (single / region / uncertain-class / unsure)",
}


def main():
    assert_protocol_locked()
    with cpu_session('review_package'):
        idx = read_json(PANEL/'panel_index.json')
        out = RF/'review_package'
        rows = []
        for c in idx['cases']:
            if c['group'] in ('VN', 'VH', 'TNr', 'TNx', 'THr', 'THx'):
                rows.append(dict(item=c['case_id'], sheet=c['sheet'], position=c['position'], split='val' if c['group'].startswith('V') else 'train',
                                 annotation_id=c['annotation_id'], image_id=c['image_id'], module='M2_convention', **{k: '' for k in QUESTIONS}, reviewer_id='', reviewed_at=''))
            elif c['group'] == 'VF':
                rows.append(dict(item=c['case_id'], sheet=c['sheet'], position=c['position'], split='val', annotation_id='', image_id=c['image_id'],
                                 module='M3_nonTarget_FP', **{k: '' for k in FP_QUESTIONS}, reviewer_id='', reviewed_at=''))
            elif c['group'] == 'ND':
                rows.append(dict(item=c['case_id'], sheet=c['sheet'], position=0, split='val+train', annotation_id='', image_id=str(c['image_id']), module='M4_identity',
                                 Q5_comment='Same person? (yes / no / cannot tell) - for split validity only', reviewer_id='', reviewed_at=''))
        fields = ['item', 'sheet', 'position', 'split', 'annotation_id', 'image_id', 'module'] + list(QUESTIONS) + list(FP_QUESTIONS) + ['reviewer_id', 'reviewed_at']
        write_csv(out/'convention_review_form.csv', rows, fields)
        (out/'README.md').write_text('\n'.join([
            '# Convention review package (blank)',
            '',
            'For a dermatologist. Not blind: the panels show the author polygon and class, because the question is what the author annotation represents.',
            'Panels: `../panel/<sheet>`; each case shows a context pane and a zoomed detail pane. Item order on a sheet: left-to-right, top-to-bottom (position 0..7).',
            '',
            '## Questions (M2, every nodule/hypertrophic item)',
            *[f'- **{k}**: {v}' for k, v in QUESTIONS.items()],
            '',
            '## Questions (M3, FP on author nevus/other shapes)',
            *[f'- **{k}**: {v}' for k, v in FP_QUESTIONS.items()],
            '',
            '## M4: near-duplicate identity (sheets ND_155_256, ND_86_68)',
            '',
            'Rules: answers are written only by the expert; no AI-filled answer; "unsure" is a valid answer; do not edit labels. Items with one reviewer are reported as single-reader; a second reviewer is required for any agreement statistic.',
            f'Items: {len(rows)} (val nodule 32, val hypertrophic 130, train nodule 34, train hypertrophic 34, FP-on-nonTarget 16, identity pairs 2). Estimated time: ~2.5 h per reviewer at ~30 s per item.',
        ]) + '\n', encoding='utf-8')
        print(len(rows), 'items')


if __name__ == '__main__':
    main()
