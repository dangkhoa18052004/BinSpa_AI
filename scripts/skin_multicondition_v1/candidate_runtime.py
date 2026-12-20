"""Frozen candidate inference only; never imports or mutates active serving policy."""
import time
import numpy as np
import torch
from ultralytics import YOLO

from .common import LABELS, GROUPS, sha, read_json
from .adapters.records import canonical_record
from .recall_recovery import tile_windows, to_parent, merge_predictions
from .pipeline_ablation import classify_boxes, fuse
from .train_classifier import build_model

VI=['Mụn đầu trắng','Mụn đầu đen','Sẩn viêm','Mụn mủ','Nốt mụn','Nám','Sẹo lõm','Sẹo phì đại']
STATEMENT='Kết quả hỗ trợ nhận diện hình ảnh, không thay thế chẩn đoán của bác sĩ. Điểm mô hình chưa được hiệu chỉnh thành xác suất.'


class CandidateEngine:
    def __init__(self,bundle_path):
        self.bundle=read_json(bundle_path); b=self.bundle
        if b['status']!='FROZEN_BEFORE_TEST': raise ValueError('Candidate requires a frozen bundle')
        if sha(b['weights'])!=b['weights_sha256']: raise ValueError('Detector checkpoint hash mismatch')
        self.model=YOLO(b['weights'])
        if list(self.model.names.values())!=LABELS: raise ValueError('Canonical label mapping mismatch')
        self.model.model.set_head_attr(max_det=b['profile']['cap'])
        self.classifier=None
        if b['classifier_run_id']:
            if sha(b['classifier_weights'])!=b['classifier_sha256']: raise ValueError('Classifier hash mismatch')
            checkpoint=torch.load(b['classifier_weights'],map_location='cpu',weights_only=False)
            if checkpoint['labels']!=LABELS: raise ValueError('Classifier label order mismatch')
            self.classifier,_=build_model(checkpoint['arch'],'IMAGENET1K_V1',pretrained=False)
            self.classifier.load_state_dict(checkpoint['model'])
            self.classifier.eval().to('cuda').to(memory_format=torch.channels_last)

    @torch.no_grad()
    def raw_predict(self,img,image_id=0):
        h,w=img.shape[:2]; p=self.bundle['profile']
        windows=[(0,0,w,h)]+(tile_windows(w,h,p['tile']) if p['tile'] else [])
        preds=[]
        for tid,(x0,y0,x1,y1) in enumerate(windows):
            r=self.model.predict(img[y0:y1,x0:x1],imgsz=p['imgsz'],conf=.001,max_det=p['cap'],nms=False,rect=True,
                                 half=True,device='0',batch=1,verbose=False)[0]
            rec=canonical_record(image_id,[x1-x0,y1-y0],r.boxes.xyxy.cpu().tolist(),r.boxes.conf.cpu().tolist(),r.boxes.cls.cpu().tolist())
            preds.extend(dict(q,bbox_xyxy=to_parent(q['bbox_xyxy'],(x0,y0),(w,h)),tile_id=tid) for q in rec['predictions'])
        if p['tile']: preds,_=merge_predictions(preds,p['cap'])
        preds=sorted(preds,key=lambda q:-q['detector_score'])[:self.bundle['output_cap']]
        record=dict(image_id=image_id,image_size=[w,h],predictions=preds)
        if self.classifier is not None:
            probs=classify_boxes(self.classifier,np.ascontiguousarray(img[:,:,::-1]),[q['bbox_xyxy'] for q in preds])
            record=fuse([record],probs)[0]
            record['predictions']=sorted(record['predictions'],key=lambda q:-q['detector_score'])
        return record

    def analyze(self,img):
        start=time.perf_counter(); record=self.raw_predict(img); b=self.bundle
        predictions=[]
        for p in record['predictions']:
            c=p['class_id']
            if p['detector_score']<b['thresholds'][c]: continue
            predictions.append(dict(bbox_xyxy=p['bbox_xyxy'],class_id=c,label=LABELS[c],label_vi=VI[c],
                score=p['detector_score'],detector_score=p.get('raw_detector_score',p['detector_score']),
                classifier_score=p.get('classifier_prob'),display_status='labelled'))
        status='processed' if predictions else 'uncertain' if record['predictions'] else 'no_detection'
        message={'processed':'Các vùng được mô hình nhận diện trong ảnh.',
                 'uncertain':'Chưa có dự đoán đủ điểm để gán loại theo cấu hình hiện tại.',
                 'no_detection':'Chưa phát hiện tổn thương thuộc các nhóm đang hỗ trợ; không có nghĩa là da sạch.'}[status]
        summary={g:sum(p['class_id'] in ids for p in predictions) for g,ids in GROUPS.items()}
        return dict(status=status,message=message,statement=STATEMENT,predictions=predictions,summary=summary,
            model_version=b['version'],dataset_version='skin_multicondition_v1',policy_version='rr1_val_frozen',
            image_size=record['image_size'],processing_ms=(time.perf_counter()-start)*1000,
            raw_proposals=len(record['predictions']),assigned_label_fraction=len(predictions)/len(record['predictions']) if record['predictions'] else 0.,
            warnings=[],quality_outcome=b['quality_outcome'])
