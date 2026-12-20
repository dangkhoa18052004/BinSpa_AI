"""Framework-independent canonical prediction record (shared by every detector adapter)."""
import numpy as np

from ..common import LABELS


def canonical_record(image_id, size, boxes, scores, classes):
    """Boxes are original-image xyxy pixels; classes are canonical IDs 0..7.

    Zero/negative-area boxes (e.g. padded-region detections collapsed by the image clip)
    are kept as explicit rejections, never sent to AP or serving.
    """
    predictions=[]
    rejected=[]
    if not len(boxes)==len(scores)==len(classes):
        raise ValueError('box/score/class lengths differ')
    for box,score,cid in zip(boxes,scores,classes):
        if float(cid) != int(cid) or int(cid) not in range(8):
            raise ValueError('invalid canonical class')
        cid=int(cid)
        box=np.asarray(box,float)
        if box.shape!=(4,) or not np.isfinite(box).all() or not np.isfinite(score):
            raise ValueError('non-finite model output')
        if box[2]<=box[0] or box[3]<=box[1]:
            rejected.append(dict(bbox_xyxy=box.tolist(),class_id=cid,detector_score=float(score),
                                 reason='non_positive_area_after_inverse_resize_and_image_clip'))
            continue
        predictions.append(dict(bbox_xyxy=[float(v) for v in box],class_id=cid,label=LABELS[cid],detector_score=float(score)))
    return dict(image_id=int(image_id),image_size=list(size),predictions=predictions,rejected_predictions=rejected)
