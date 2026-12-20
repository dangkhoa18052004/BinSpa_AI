"""PIA-04 meaningful tests: grid rule, coverage, dedupe, remap/clip, merge/cap ordering, matching, gates."""
import numpy as np
import unittest
from scripts.post_pilot_inference_audit_v1.grid import axis_origins, detail_windows, p0_windows, p1_windows, coverage_ok
from scripts.post_pilot_inference_audit_v1.engine import merge_trace, record, merged_record
from scripts.skin_multicondition_v1.recall_recovery import to_parent
from scripts.skin_multicondition_v4.cache import Cache
from scripts.skin_multicondition_v4.gates import gate


def test_axis():
    for L, expected in [(500, [(0, 500)]), (768, [(0, 768)]), (769, [(0, 768), (1, 769)]),
                        (1344, [(0, 768), (576, 1344)]), (1345, [(0, 768), (576, 1344), (577, 1345)])]:
        assert axis_origins(L) == expected


def test_grid_covers_and_valid():
    for w, h in [(500, 300), (768, 768), (1001, 777), (3448, 4600), (3456, 5184), (3128, 4171), (5000, 700)]:
        check_grid(w, h)


def check_grid(w, h):
    base, extra, dropped = p1_windows(w, h)
    assert base == p0_windows(w, h)
    for x0, y0, x1, y1 in extra:
        assert 0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h
        assert x1-x0 == min(768, w) and y1-y0 == min(768, h)
    assert len(set(extra)) == len(extra) and not set(extra) & set(base)
    assert coverage_ok(detail_windows(w, h), w, h)
    # y then x ordering
    assert detail_windows(w, h) == sorted(detail_windows(w, h), key=lambda t: (t[1], t[0]))


def test_small_image_detail_equals_full_is_dropped():
    base, extra, dropped = p1_windows(700, 600)
    assert extra == [] and dropped == [(0, 0, 700, 600)]


def test_grid_counts_real_sizes():
    assert len(p1_windows(3448, 4600)[1]) == 6*8
    assert len(p1_windows(3456, 5184)[1]) == 6*9
    assert len(p1_windows(3128, 4171)[1]) == 6*7


def test_remap_and_clip():
    assert to_parent([10, 20, 30, 40], (576, 1152), (3448, 4600)) == [586, 1172, 606, 1192]
    assert to_parent([700, 700, 800, 800], (2680, 3832), (3448, 4600)) == [3380, 4532, 3448, 4600]


def P(b, s, c, t=0):
    return dict(bbox_xyxy=list(map(float, b)), class_id=c, label='x', detector_score=s, tile_id=t)


def test_merge_matches_helper_and_class_aware():
    preds = [P([0, 0, 10, 10], .9, 0, 0), P([0, 0, 10, 10.5], .8, 0, 5), P([0, 0, 10, 10], .85, 1, 5), P([50, 50, 60, 60], .5, 0, 7)]
    kept, cap, top = merge_trace(preds)
    assert sorted(kept) == [0, 2, 3]  # same-class duplicate from another tile removed, other class kept
    assert record(1, 100, 100, preds, top) == merged_record(1, 100, 100, preds)


def test_cap_before_threshold_and_stable_ties():
    preds = [P([i*20, 0, i*20+10, 10], .5, 0, i) for i in range(600)]
    kept, cap, top = merge_trace(preds)
    assert len(top) == 500
    assert record(1, 20000, 20, preds, top) == merged_record(1, 20000, 20, preds)


def coco_one():
    return dict(images=[dict(id=1, width=1280, height=1280, file_name='x')], categories=[dict(id=k+1, name=str(k)) for k in range(8)],
                annotations=[dict(id=11, image_id=1, category_id=5, bbox=[100, 100, 50, 50]), dict(id=12, image_id=1, category_id=8, bbox=[400, 400, 40, 40])])


def test_same_gt_from_many_tiles_is_one_tp_and_wrong_class_not_tp():
    rec = dict(image_id=1, image_size=[1280, 1280], predictions=[P([100, 100, 150, 150], .9, 4, 0), P([101, 100, 150, 151], .8, 4, 9),
                                                                 P([400, 400, 440, 440], .9, 2, 3)])
    m = Cache(coco_one(), [rec]).metrics([.1]*8)
    assert m['TP'] == 1 and m['FP'] == 2 and m['per_class'][4]['TP'] == 1 and m['per_class'][7]['TP'] == 0


def base_metrics(**over):
    per = [dict(label=str(k), TP=10, FP=10, FN=10, GT=20, recall=.5, precision=.5, F1=.5) for k in range(8)]
    m = dict(recall=.5, small_recall=.3, precision=.5, FP_per_image=60., macro_acne_recall=.5, macro_F1=.5, per_class=per)
    m.update(over)
    return m


def test_gate_rejects_tiny_gain_with_nodule_loss_flat_fp_and_ap_drop():
    b = base_metrics()
    per = [dict(c) for c in b['per_class']]
    per[4] = dict(per[4], recall=.4)  # nodule lost
    m = base_metrics(recall=.53, small_recall=.4, precision=.52, FP_per_image=59.9, per_class=per)
    g = gate(m, b, .10, .11)
    assert not g['passes'] and {'recall_nodule', 'FP_per_image', 'AP500_raw'} <= set(g['failed'])
    g2 = gate(m, b, .12, .11, True)
    assert not g2['passes'] and 'recall_nodule' in g2['failed']


class Geometry(unittest.TestCase):
    pass


for _name, _fn in list(globals().items()):
    if _name.startswith('test_') and callable(_fn):
        setattr(Geometry, _name, staticmethod(_fn))
del _name, _fn

if __name__ == '__main__':
    unittest.main()
