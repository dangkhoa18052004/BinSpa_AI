"""Dedicated localhost C3 research demo. No old API/module is modified."""
import argparse
import base64
import io
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
import numpy as np
from flask import Flask,jsonify,request,send_from_directory
from PIL import Image,ImageOps,UnidentifiedImageError
from scripts.c3_s1t1_local_demo_v1.common import CF,RF,SEEDS,STATEMENT

MAX_BYTES=15*1024*1024
MAX_PIXELS=40_000_000
FORMATS={'JPEG','PNG','WEBP','MPO'}

def decode(data):
    if not data:raise ValueError('Tệp ảnh rỗng.')
    with warnings.catch_warnings():
        warnings.simplefilter('error',Image.DecompressionBombWarning)
        with Image.open(io.BytesIO(data)) as im:
            if im.format not in FORMATS:raise ValueError('Dùng JPG, PNG hoặc WebP. HEIC/HEIF chưa được hỗ trợ.')
            if im.width*im.height>MAX_PIXELS:raise ValueError('Ảnh vượt giới hạn kỹ thuật 40 megapixel.')
            rgb=ImageOps.exif_transpose(im).convert('RGB');rgb.load()
            return np.ascontiguousarray(np.asarray(rgb)[:,:,::-1])

def preview(image):
    im=Image.fromarray(image[:,:,::-1]);im.thumbnail((1600,1600))
    out=io.BytesIO();im.save(out,format='JPEG',quality=92)
    return 'data:image/jpeg;base64,'+base64.b64encode(out.getvalue()).decode('ascii')

def create_app(engine=None):
    app=Flask(__name__,static_folder=None)
    app.config['MAX_CONTENT_LENGTH']=MAX_BYTES+128*1024;app.json.ensure_ascii=False
    state=dict(engine=engine)
    # Reuse one CUDA execution thread across HTTP requests. Model policy and
    # numerics are unchanged; simultaneous uploads queue for this sole worker.
    worker=ThreadPoolExecutor(max_workers=1,thread_name_prefix='c3-gpu')
    app.extensions['c3_gpu_worker']=worker
    def get_engine():
        if state['engine'] is None:
            from scripts.c3_s1t1_local_demo_v1.runtime import Engine
            state['engine']=Engine()
        return state['engine']
    def error(message,code):return jsonify(status='technical_error',message=message,research_only=True,statement=STATEMENT,predictions=[]),code
    @app.after_request
    def private(response):
        response.headers['Cache-Control']='no-store'
        response.headers['X-Content-Type-Options']='nosniff'
        return response
    @app.get('/')
    def index():return send_from_directory(Path(__file__).parent,'index.html')
    @app.get('/app.js')
    def js():return send_from_directory(Path(__file__).parent,'app.js')
    @app.get('/style.css')
    def css():return send_from_directory(Path(__file__).parent,'style.css')
    @app.get('/health')
    def health():return jsonify(status='ok',research_only=True,service='C3 S1T1 localhost',model_loaded=getattr(state['engine'],'loaded_seed',None) is not None,
        loaded_seed=getattr(state['engine'],'loaded_seed',None))
    @app.get('/api/models')
    def models():return jsonify(get_engine().metadata())
    @app.errorhandler(413)
    def oversized(ex):return error('Tệp vượt giới hạn 15 MiB.',413)
    @app.post('/api/analyze')
    def analyze():
        start=time.perf_counter()
        try:s=int(request.form.get('seed','2026'))
        except (TypeError,ValueError):return error('Seed phải là 2026, 43 hoặc 44.',400)
        if s not in SEEDS:return error('Seed phải là 2026, 43 hoặc 44.',400)
        upload=request.files.get('image')
        if upload is None:return error('Chưa có tệp ảnh trong trường image.',400)
        data=upload.read(MAX_BYTES+1)
        if len(data)>MAX_BYTES:return error('Tệp vượt giới hạn 15 MiB.',413)
        try:image=decode(data)
        except (UnidentifiedImageError,OSError,ValueError,Image.DecompressionBombWarning,Image.DecompressionBombError) as ex:
            return error(str(ex) if isinstance(ex,ValueError) else 'Không đọc được ảnh. Dùng JPG, PNG hoặc WebP, tối đa 40 MP.',400)
        decode_ms=(time.perf_counter()-start)*1000
        try:
            result=worker.submit(get_engine().analyze,image,s).result()
            result['preview']=preview(image)
            result['timing'].update(decode_ms=decode_ms,total_ms=(time.perf_counter()-start)*1000)
            return jsonify(result)
        except Exception as ex:
            from scripts.c3_s1t1_local_demo_v1.runtime import GPUInUse
            if isinstance(ex,GPUInUse):return error(str(ex),503)
            app.logger.exception('C3 research inference failed')
            return error('Phân tích gặp lỗi kỹ thuật. Xem console của demo; dữ liệu upload không được lưu.',503)
    return app

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--port',type=int,default=8012)
    args=parser.parse_args();assert 1<=args.port<=65535
    from scripts.c3_s1t1_local_demo_v1.runtime import Engine
    engine=Engine();app=create_app(engine)
    print(f'C3 S1T1 RESEARCH ONLY: http://127.0.0.1:{args.port}',flush=True)
    app.run(host='127.0.0.1',port=args.port,threaded=True,use_reloader=False,debug=False)

if __name__=='__main__':main()
