"""Non-overlapping per-GT outcome classification shared by PIA-03 (cache only) and PIA-07 (with pass trace)."""
import numpy as np
from scripts.skin_multicondition_v1.evaluation.evaluator import iou

ORDER = ['TP', 'score_low', 'wrong_class', 'localization', 'matching_competition_or_NMS', 'cap', 'missing_proposal']


def best(preds, box, cls=None, other=False):
    """Highest-IoU proposal (ties: higher score) restricted to class / other classes."""
    sel = [p for p in preds if (cls is None) or ((p['class_id'] != cls) if other else (p['class_id'] == cls))]
    if not sel:
        return None
    ov = iou([p['bbox_xyxy'] for p in sel], [box])[:, 0]
    j = max(range(len(sel)), key=lambda i: (ov[i], sel[i]['detector_score']))
    return dict(iou=float(ov[j]), score=float(sel[j]['detector_score']), class_id=int(sel[j]['class_id']), tile_id=sel[j].get('tile_id'))


def classify(g, preds, th, matched, trace=None):
    """g: GT dict(id, cls, box). preds: output (top500) predictions of that image. th: 8 thresholds.
    matched: set of GT ids that are TP. trace: optional dict with 'raw' (all pass proposals), 'post_nms', 'cap2000'
    lists for the same image to resolve cap/NMS/head stages; without it the residual stays 'missing_proposal' with stage UNKNOWN."""
    k = g['cls']
    box = g['box']
    out = dict(best_same=best(preds, box, k), best_other=best(preds, box, k, other=True))
    if g['id'] in matched:
        return 'TP', out, 'output'
    same = [p for p in preds if p['class_id'] == k]
    ov = iou([p['bbox_xyxy'] for p in same], [box])[:, 0] if same else np.zeros(0)
    hi = [p for p, o in zip(same, ov) if o >= .5]
    above = [p for p in hi if p['detector_score'] >= th[k]]
    if hi and not above:
        return 'score_low', out, 'threshold'
    if not hi:
        other = [p for p in preds if p['class_id'] != k and p['detector_score'] >= th[p['class_id']]]
        if other and iou([p['bbox_xyxy'] for p in other], [box])[:, 0].max() >= .5:
            return 'wrong_class', out, 'classification'
        loc = [p for p, o in zip(same, ov) if .1 <= o < .5 and p['detector_score'] >= th[k]]
        if loc:
            return 'localization', out, 'box'
    if above:
        return 'matching_competition_or_NMS', out, 'greedy_matching'
    if trace is None:
        return 'missing_proposal', out, 'UNKNOWN_no_premerge_trace'
    # Same-class IoU>=0.5 proposal: where did it disappear?
    def has(lst):
        s = [p for p in lst if p['class_id'] == k]
        return bool(s) and iou([p['bbox_xyxy'] for p in s], [box])[:, 0].max() >= .5
    if has(trace['cap2000']):
        return 'cap', out, 'cap500'
    if has(trace['post_nms']):
        return 'cap', out, 'cap2000'
    if has(trace['raw']):
        return 'matching_competition_or_NMS', out, 'merge_NMS'
    return 'missing_proposal', out, 'no_same_class_IoU0.5_proposal_in_any_pass_at_floor'
