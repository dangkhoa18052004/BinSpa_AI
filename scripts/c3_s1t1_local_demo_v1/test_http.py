"""Technical HTTP/decode tests without GPU or user data persistence."""
import io
import unittest
import threading
from unittest.mock import patch
from PIL import Image
from api.candidates.c3_s1t1_local_demo_v1 import server
from .common import *

def image_bytes(orientation=None):
    out=io.BytesIO();im=Image.new('RGB',(16,10),(90,120,160))
    exif=im.getexif()
    if orientation is not None:exif[274]=orientation
    im.save(out,format='JPEG',exif=exif.tobytes());return out.getvalue()

class FakeEngine:
    loaded_seed=None
    def metadata(self):return dict(research_only=True,models=[dict(seed=s) for s in SEEDS])
    def analyze(self,image,s):
        self.thread_ids=getattr(self,'thread_ids',[])+[threading.get_ident()]
        self.loaded_seed=s;self.received=(image.shape,s)
        return dict(seed=s,model='C3 S1T1',research_only=True,statement=STATEMENT,predictions=[],image_size=[image.shape[1],image.shape[0]],
            timing=dict(model_load_ms=0,inference_ms=1))

class HTTPTests(unittest.TestCase):
    def setUp(self):self.engine=FakeEngine();self.app=server.create_app(self.engine);self.client=self.app.test_client()
    def tearDown(self):self.app.extensions['c3_gpu_worker'].shutdown(wait=True)
    def post(self,data=None,seed='2026'):
        payload=dict(seed=seed)
        if data is not None:payload['image']=(io.BytesIO(data),'image.jpg')
        return self.client.post('/api/analyze',data=payload,content_type='multipart/form-data')
    def test_three_seed_choices_and_no_quality_refusal(self):
        for s in SEEDS:
            response=self.post(image_bytes(),str(s));self.assertEqual(response.status_code,200)
            d=response.get_json();self.assertTrue(d['research_only']);self.assertEqual(d['seed'],s)
            self.assertEqual(self.engine.received,((10,16,3),s));self.assertTrue(d['preview'].startswith('data:image/jpeg;base64,'))
            self.assertEqual(response.headers['Cache-Control'],'no-store');self.assertGreaterEqual(d['timing']['total_ms'],0)
        self.assertEqual(len(set(self.engine.thread_ids)),1)
        self.assertNotEqual(self.engine.thread_ids[0],threading.get_ident())
    def test_phone_EXIF_orientation_and_preview(self):
        response=self.post(image_bytes(6),'44');d=response.get_json();self.assertEqual(d['image_size'],[10,16])
        self.assertEqual(self.engine.received,((16,10,3),44))
        import base64
        with Image.open(io.BytesIO(base64.b64decode(d['preview'].split(',',1)[1]))) as p:self.assertEqual(p.size,(10,16))
    def test_bad_seed_missing_corrupt(self):
        self.assertEqual(self.post(image_bytes(),'42').status_code,400)
        self.assertEqual(self.post(image_bytes(),'abc').status_code,400)
        self.assertEqual(self.post().status_code,400)
        r=self.post(b'notanimage');self.assertEqual(r.status_code,400);self.assertTrue(r.get_json()['research_only'])
    def test_upload_size_limit(self):
        with patch.object(server,'MAX_BYTES',1024):
            r=self.post(b'a'*1025);self.assertEqual(r.status_code,413)
    def test_image_pixel_limit(self):
        with patch.object(server,'MAX_PIXELS',100):self.assertEqual(self.post(image_bytes()).status_code,400)
    def test_png_webp_supported(self):
        for fmt in ['PNG','WEBP']:
            buf=io.BytesIO();Image.new('RGB',(18,12),(100,130,150)).save(buf,format=fmt)
            r=self.post(buf.getvalue());self.assertEqual(r.status_code,200);self.assertEqual(r.get_json()['image_size'],[18,12])
    def test_filename_cannot_bypass_format_check(self):
        buf=io.BytesIO();Image.new('RGB',(18,12)).save(buf,format='GIF')
        # post() calls it image.jpg; decoder checks actual bytes, not the suffix.
        self.assertEqual(self.post(buf.getvalue()).status_code,400)
    def test_static_UI_and_models(self):
        for path in ['/','/style.css','/app.js']:
            r=self.client.get(path);self.assertEqual(r.status_code,200);r.close()
        models=self.client.get('/api/models').get_json();self.assertEqual([m['seed'] for m in models['models']],SEEDS)
        d=self.client.get('/health').get_json();self.assertFalse(d['model_loaded'])
    def test_no_old_endpoint_or_user_threshold_override(self):
        self.assertEqual(self.client.post('/analyze').status_code,404)
        # API has no threshold-fit or arbitrary model-path endpoint.
        self.assertEqual(self.client.post('/api/fit').status_code,404)

if __name__=='__main__':
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(HTTPTests)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    write_json(RF/'http_tests.json',dict(at=now(),status='PASS' if result.wasSuccessful() else 'FAIL',tests=result.testsRun,
        failures=len(result.failures),errors=len(result.errors),GPU_used=False,actual_model_quality_test=False,
        scope=['three_seed_HTTP_routing','EXIF','previewalignment','badinput','sizeandpixels','staticassets','researchlabels','oldAPIisolation']))
    raise SystemExit(0 if result.wasSuccessful() else 1)
