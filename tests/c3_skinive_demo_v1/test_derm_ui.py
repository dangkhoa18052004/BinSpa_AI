"""Offline tests for the Skinive second opinion in the demo UI (derm_ui.py + api/server.py /skinive).
No real request can leave: requests.Session.request is patched to fail and every call uses a fake transport."""
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from api.candidates.c3_skinive_demo_v1 import derm_ui
from api.candidates.c3_skinive_demo_v1.errors import SafeError
from tests.c3_skinive_demo_v1.test_derm_probe import CONTRACT, PATIENT, S3, TOKEN, predict_ok, validate_ok
from tests.c3_skinive_demo_v1.test_gateway import Response, Transport, image

ROOT = Path(__file__).resolve().parents[2]


class CropTests(unittest.TestCase):
    def test_square_min_side_centred_and_clipped(self):
        self.assertEqual(derm_ui.crop_around([390, 290, 410, 310], 800, 600), [288, 188, 512, 412])   # 224 px, centred
        self.assertEqual(derm_ui.crop_around([0, 0, 20, 20], 800, 600), [0, 0, 224, 224])             # pushed inside
        self.assertEqual(derm_ui.crop_around([700, 500, 800, 600], 800, 600), [400, 200, 800, 600])   # 4x box = 400
        self.assertEqual(derm_ui.crop_around([10, 10, 150, 150], 300, 200), [0, 0, 200, 200])         # photo smaller

    def test_bbox_outside_photo_rejected(self):
        for bad in ([0, 0, 900, 10], [50, 50, 40, 60], [-1, 0, 5, 5]):
            with self.assertRaises(SafeError):
                derm_ui.crop_around(bad, 800, 600)


class SecondOpinionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.net = patch('requests.sessions.Session.request', side_effect=AssertionError('NO NETWORK IN QA'))
        self.net.start()
        self.photo = image((800, 600))

    def tearDown(self):
        self.net.stop()
        self.tmp.cleanup()

    def make(self, responses, cap=derm_ui.UI_CALL_CAP, token=TOKEN):
        t = Transport(responses)
        so = derm_ui.SecondOpinion(env_file=None, run_dir=self.tmp.name, transport=t, cap=cap, contract=CONTRACT)
        so.token = token
        return so, t

    def stored(self):
        return ''.join(p.read_text(encoding='utf-8') for p in Path(self.tmp.name).glob('*.json'))

    def test_success_sends_region_and_returns_top3_without_secrets(self):
        so, t = self.make([validate_ok(), predict_ok()])
        r = so.ask(self.photo, [390, 290, 410, 310])
        self.assertEqual((r['outcome'], r['region'], r['calls_used'], r['cap']), ('predict_success', [288, 188, 512, 412], 2, 20))
        self.assertEqual(Image.open(io.BytesIO(t.calls[0][2]['files']['img'][1])).size, (224, 224))
        self.assertEqual([x['class_raw'] for x in r['predict']['top']], ['2A_comedone_closed', '2A_milium', '2A_acne_vulgaris'])
        self.assertEqual(r['predict']['probability'], 71)
        text = json.dumps(r) + self.stored()
        for secret in (TOKEN, S3):
            self.assertNotIn(secret, text)
        self.assertNotIn(PATIENT, json.dumps(r))

    def test_validate_rejected_spends_one_call_and_no_predict(self):
        so, t = self.make([validate_ok(isgood='false')])
        r = so.ask(self.photo, [390, 290, 410, 310])
        self.assertEqual((r['outcome'], r['predict'], len(t.calls), r['calls_used']), ('validate_rejected_no_predict', None, 1, 1))

    def test_cap_and_unknown_outcome_block_further_calls(self):
        so, _ = self.make([validate_ok(), predict_ok()], cap=2)
        so.ask(self.photo, [390, 290, 410, 310])
        so2, t2 = self.make([validate_ok()], cap=2)
        r = so2.ask(self.photo, [390, 290, 410, 310])
        self.assertEqual((r['outcome'], t2.calls, r['blocked']), ('stopped_scan_budget_exhausted', [], 'scan_budget_exhausted'))

        tmp2 = tempfile.TemporaryDirectory()
        self.addCleanup(tmp2.cleanup)
        so3 = derm_ui.SecondOpinion(env_file=None, run_dir=tmp2.name, transport=Transport([validate_ok(), Response({}, status=502)]),
                                    contract=CONTRACT)
        so3.token = TOKEN
        r3 = so3.ask(self.photo, [390, 290, 410, 310])
        self.assertTrue(r3['error']['uncertain'])
        self.assertEqual(r3['blocked'], 'previous_attempt_unreconciled')
        so3.transport = Transport([validate_ok()])
        self.assertEqual(so3.ask(self.photo, [390, 290, 410, 310])['outcome'], 'stopped_previous_attempt_unreconciled')

    def test_no_token_sends_nothing(self):
        so, t = self.make([], token='')
        self.assertFalse(so.status()['enabled'])
        with self.assertRaises(SafeError):
            so.ask(self.photo, [390, 290, 410, 310])
        self.assertEqual(t.calls, [])


class FakeSkinive:
    def __init__(self):
        self.asked = []

    def status(self):
        return {'enabled': True, 'calls_used': 0, 'cap': 20, 'blocked': None}

    def ask(self, data, bbox):
        self.asked.append((len(data), bbox))
        if bbox[0] < 0:
            raise SafeError('bbox_outside_image')
        return {'outcome': 'predict_success', 'region': [0, 0, 224, 224]}


class ServerRouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for p in (ROOT / 'api', ROOT / 'scripts/phase2'):
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))
        from server import create_app
        cls.create_app = staticmethod(create_app)

    def test_status_and_ask_routes(self):
        fake = FakeSkinive()
        c = self.create_app(pipeline=object(), skinive=fake).test_client()
        self.assertTrue(c.get('/skinive/status').get_json()['enabled'])
        r = c.post('/skinive', data={'image': (io.BytesIO(b'jpegbytes'), 'a.jpg'), 'bbox': '1,2,30,40'})
        self.assertEqual((r.status_code, r.get_json()['outcome']), (200, 'predict_success'))
        self.assertEqual(fake.asked, [(9, [1.0, 2.0, 30.0, 40.0])])
        r = c.post('/skinive', data={'image': (io.BytesIO(b'x'), 'a.jpg'), 'bbox': '-5,2,30,40'})
        self.assertEqual((r.status_code, r.get_json()), (400, {'error': 'bbox_outside_image'}))
        r = c.post('/skinive', data={'image': (io.BytesIO(b'x'), 'a.jpg'), 'bbox': '1,2'})
        self.assertEqual(r.status_code, 400)

    def test_off_when_module_missing(self):
        c = self.create_app(pipeline=object(), skinive=None).test_client()
        self.assertFalse(c.get('/skinive/status').get_json()['enabled'])
        r = c.post('/skinive', data={'image': (io.BytesIO(b'x'), 'a.jpg'), 'bbox': '1,2,3,4'})
        self.assertEqual(r.status_code, 503)


class DermServiceTests(unittest.TestCase):
    def test_standalone_service_routes_and_key(self):
        from api.candidates.c3_skinive_demo_v1 import derm_service
        fake = FakeSkinive()
        c = derm_service.create_app(fake).test_client()
        self.assertTrue(c.get('/skinive/status').get_json()['enabled'])
        r = c.post('/skinive', data={'image': (io.BytesIO(b'jpegbytes'), 'a.jpg'), 'bbox': '1,2,30,40'})
        self.assertEqual((r.status_code, fake.asked), (200, [(9, [1.0, 2.0, 30.0, 40.0])]))
        r = c.post('/skinive', data={'image': (io.BytesIO(b'x'), 'a.jpg'), 'bbox': '-5,2,30,40'})
        self.assertEqual((r.status_code, r.get_json()), (400, {'error': 'bbox_outside_image'}))
        with patch.dict('os.environ', {'SKINIVE_SERVICE_KEY': 'k1'}):
            c2 = derm_service.create_app(fake).test_client()
            self.assertEqual(c2.get('/skinive/status').status_code, 401)
            self.assertEqual(c2.get('/skinive/status', headers={'X-API-Key': 'k1'}).status_code, 200)


if __name__ == '__main__':
    unittest.main()
