import io
import unittest
from PIL import Image
from api.candidates.skin_multicondition_v1.server import create_app,decode


def picture(colour=(0,0,0),size=(80,40),orientation=None):
    out=io.BytesIO(); ex=Image.Exif()
    if orientation: ex[274]=orientation
    Image.new('RGB',size,colour).save(out,format='JPEG',exif=ex)
    return out.getvalue()


class FakeEngine:
    def __init__(self,status='processed',fail=False): self.status=status; self.fail=fail; self.calls=[]
    def analyze(self,img):
        self.calls.append(img.shape)
        if self.fail: raise RuntimeError('test model failure')
        return dict(status=self.status,predictions=[],message='test',image_size=[img.shape[1],img.shape[0]],
                    summary=dict(acne=0,melasma=0,scar=0),warnings=[],processing_ms=0.)


class CandidateAPI(unittest.TestCase):
    def post(self,app,data): return app.test_client().post('/analyze',data={'image':(io.BytesIO(data),'image.jpg')})

    def test_dark_partial_and_exif_not_blocked(self):
        engine=FakeEngine(); app=create_app(engine)
        self.assertEqual(self.post(app,picture()).status_code,200)
        response=self.post(app,picture(size=(80,40),orientation=6))
        self.assertEqual(response.json['image_size'],[40,80]); self.assertEqual(len(engine.calls),2)

    def test_no_detection_and_uncertain_are_distinct(self):
        for status in ['no_detection','uncertain','processed']:
            response=self.post(create_app(FakeEngine(status)),picture())
            self.assertEqual(response.json['status'],status)

    def test_technical_failures_are_not_no_detection(self):
        app=create_app(FakeEngine())
        self.assertEqual(app.test_client().post('/analyze').status_code,400)
        response=self.post(app,b'not an image'); self.assertEqual(response.json['status'],'technical_error')
        response=self.post(create_app(FakeEngine(fail=True)),picture()); self.assertEqual(response.status_code,503)
        self.assertEqual(response.json['status'],'technical_error')

    def test_size_limit(self):
        response=self.post(create_app(FakeEngine()),b'x'*(15*1024*1024+1))
        self.assertEqual(response.status_code,413)

    def test_separate_candidate_page(self):
        response=create_app(FakeEngine()).test_client().get('/')
        self.assertEqual(response.status_code,200)
        self.assertIn('Bản thử nghiệm',response.data.decode())
        self.assertIn('capture="user"',response.data.decode())


if __name__=='__main__': unittest.main()
