"""Separate local candidate app. Does not replace api/server.py or its model/policy.

venv/Scripts/python.exe api/candidates/skin_multicondition_v1/server.py --port 8010
"""
import argparse
import io
import sys
import threading
import time
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, request, send_file
from PIL import Image, ImageOps, UnidentifiedImageError

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
MAX_BYTES=15*1024*1024
MAX_PIXELS=40_000_000
BUNDLE=ROOT/'reports/skin_multicondition_v1/recall_recovery_v1/selected_bundle_manifest.json'


def decode(data):
    im=Image.open(io.BytesIO(data))
    if im.format not in {'JPEG','PNG','WEBP','MPO'}: raise ValueError('Định dạng chưa hỗ trợ. Dùng JPEG, PNG hoặc WebP.')
    if im.width*im.height>MAX_PIXELS: raise ValueError('Ảnh vượt giới hạn kỹ thuật 40 megapixel.')
    im=ImageOps.exif_transpose(im).convert('RGB')
    return np.ascontiguousarray(np.asarray(im)[:,:,::-1])


def create_app(engine=None,bundle_path=BUNDLE):
    app=Flask(__name__); app.config['MAX_CONTENT_LENGTH']=MAX_BYTES+1024*128; app.json.ensure_ascii=False
    state={'engine':engine}; lock=threading.Lock()
    def error(message,code): return jsonify(status='technical_error',message=message,predictions=[]),code

    @app.get('/')
    def index(): return send_file(Path(__file__).with_name('demo.html'))

    @app.get('/health')
    def health(): return jsonify(status='ok',candidate=True,model_loaded=state['engine'] is not None,bundle_available=Path(bundle_path).exists())

    @app.errorhandler(413)
    def too_large(_): return error('Tệp vượt giới hạn kỹ thuật 15 MB.',413)

    @app.post('/analyze')
    def analyze():
        start=time.perf_counter(); upload=request.files.get('image')
        if upload is None: return error('Chưa có tệp ảnh.',400)
        data=upload.read(MAX_BYTES+1)
        if len(data)>MAX_BYTES: return error('Tệp vượt giới hạn kỹ thuật 15 MB.',413)
        try: img=decode(data)
        except (UnidentifiedImageError,OSError,ValueError,Image.DecompressionBombError): return error('Không đọc được ảnh hoặc ảnh vượt giới hạn kỹ thuật. Dùng JPEG, PNG hoặc WebP, tối đa 40 MP.',400)
        try:
            with lock:
                if state['engine'] is None:
                    from scripts.skin_multicondition_v1.candidate_runtime import CandidateEngine
                    from scripts.skin_multicondition_v1.common import gpu_lock
                    lease=gpu_lock('skin_multicondition_candidate_server')
                    lease.__enter__()
                    try: state['engine']=CandidateEngine(bundle_path)
                    except Exception:
                        lease.__exit__(*sys.exc_info()); raise
                    state['gpu_lease']=lease  # lifetime ownership; stale PID detection handles process shutdown
                result=state['engine'].analyze(img)
            result['processing_ms']=(time.perf_counter()-start)*1000
            return jsonify(result)
        except Exception:
            app.logger.exception('Candidate inference failed')
            return error('Có lỗi kỹ thuật khi phân tích ảnh. Vui lòng thử lại.',503)
    return app


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--port',type=int,default=8010); parser.add_argument('--bundle',default=str(BUNDLE)); args=parser.parse_args()
    create_app(bundle_path=args.bundle).run(host='127.0.0.1',port=args.port,debug=False)
