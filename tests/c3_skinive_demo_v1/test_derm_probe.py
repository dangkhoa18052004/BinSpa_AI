"""Offline tests for the Dermatology one-image probe. No real request can leave:
requests.Session.request is patched to fail and every call uses a fake transport."""
import io
import base64
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import requests
from PIL import Image

from api.candidates.c3_skinive_demo_v1 import derm_probe as dp
from api.candidates.c3_skinive_demo_v1.errors import SafeError
from tests.c3_skinive_demo_v1.test_gateway import Response, Transport, image

TOKEN = 'skapi_sentinel_token_never_expose_0000'
CONTRACT = dp.load_contract()
PATIENT = 'patient-sentinel-123'
S3 = 'https://bucket.s3.fixture.invalid/private/img.jpg'


def validate_ok(isgood=True):
    return Response({'prob': '0.99', 'isgood': isgood, 'class': 'skin_lesion'})


def predict_ok():
    return Response({
        'class': 'Comedone Closed', 'class_raw': '2A_comedone_closed', 'risk': 'Low', 'risk_level': 'Low', 'prob': 71,
        'description': 'Closed comedo. See https://atlas.fixture.invalid/x', 'short_recommendation': 'Monitor.',
        'patient_id': PATIENT, 'check_datetime': '2026-11-26T05:00:00', 'check_cx': 0.4, 'check_cy': 0.5, 'check_cz': 0,
        's3_url': S3, 'masked_s3_url': S3, 'colored_s3_url': S3, 'image_url': S3,
        'topn': [{'class': 'Comedone Closed', 'class_raw': '2A_comedone_closed', 'prob': 71, 'risk_level': 'Low'},
                 {'class': 'Milium', 'class_raw': '2A_milium', 'prob': 20, 'risk_level': 'Low'},
                 {'class': 'Acne Vulgaris', 'class_raw': '2A_acne_vulgaris', 'prob': 9, 'risk_level': 'Low'}]},
        headers={'X-Request-Id': 'req-abc-1'})


class ProbeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.paths = dp.Paths(self.tmp.name)
        self.net = patch('requests.sessions.Session.request', side_effect=AssertionError('NO NETWORK IN QA'))
        self.net.start()
        self.payload, self.sha, self.transform, _ = dp.prepare_payload(image((800, 600), exif=True), [100, 100, 500, 400])

    def tearDown(self):
        self.net.stop()
        self.tmp.cleanup()

    def probe(self, responses):
        t = Transport(responses)
        return dp.Probe(TOKEN, CONTRACT, self.paths, transport=t), t

    def files_text(self):
        return ''.join(p.read_text(encoding='utf-8') for p in Path(self.tmp.name).glob('*.json'))

    # -- payload --------------------------------------------------------------
    def test_prepare_crop_exif_no_upscale_no_metadata_deterministic(self):
        im = Image.open(io.BytesIO(self.payload))
        self.assertEqual(im.size, (400, 300))
        self.assertFalse(dict(im.getexif()))
        self.assertEqual(self.transform['exif_orientation'], 6)      # 800x600 + rotate => 600x800 oriented
        self.assertEqual(self.transform['oriented_size'], [600, 800])
        self.assertFalse(self.transform['upscaled'] or self.transform['enhanced'])
        again = dp.prepare_payload(image((800, 600), exif=True), [100, 100, 500, 400])
        self.assertEqual(again[1], self.sha)
        small = dp.prepare_payload(image((300, 300)), [0, 0, 100, 100])
        self.assertEqual(Image.open(io.BytesIO(small[0])).size, (100, 100))
        self.assertIn('small_region_<224px_may_be_rejected_or_unreliable', small[3])
        big = dp.prepare_payload(image((3000, 1000)))
        self.assertEqual(max(Image.open(io.BytesIO(big[0])).size), 2048)
        for bad in ([0, 0, 700, 100], [10, 10, 10, 50], [-1, 0, 5, 5]):
            with self.assertRaises(SafeError):
                dp.prepare_payload(image((600, 800)), bad)
        with self.assertRaises(SafeError):
            dp.parse_crop('1,2,3')

    # -- happy path ---------------------------------------------------------------
    def test_validate_then_predict_documented_request_and_filtered_result(self):
        p, t = self.probe([validate_ok(), predict_ok()])
        r = p.run(self.payload, self.sha, self.transform, dashboard_before=0)
        self.assertEqual(r['outcome'], 'predict_success')
        self.assertEqual(r['calls_sent'], ['validate', 'predict'])
        self.assertEqual([u for _, u, _ in t.calls],
                         ['https://api.skiniver.com/validate', 'https://api.skiniver.com/predict?lang=en'])
        for method, _, kw in t.calls:
            self.assertEqual(method, 'POST')
            self.assertEqual(kw['headers']['Authorization'],
                             'Basic ' + base64.b64encode(f'{TOKEN}:'.encode()).decode())   # Basic, token as username
            self.assertEqual(kw['files']['img'][1], self.payload)
            self.assertFalse(kw['allow_redirects'])
        pr = r['predict']
        self.assertEqual((pr['class_raw'], pr['prob'], pr['risk_level']), ('2A_comedone_closed', 71.0, 'Low'))
        self.assertEqual([x['class_raw'] for x in pr['topn']], ['2A_comedone_closed', '2A_milium', '2A_acne_vulgaris'])
        self.assertTrue(pr['schema_matches_docs'])
        self.assertIn('s3_url', pr['url_fields_present_not_stored'])
        self.assertIn('[url]', pr['description'])
        result_text = self.paths.result.read_text(encoding='utf-8')
        for leaked in (TOKEN, S3, PATIENT, 'atlas.fixture.invalid'):
            self.assertNotIn(leaked, result_text)
        ledger = json.loads(self.paths.ledger.read_text(encoding='utf-8'))
        self.assertEqual(ledger['attempts'], 2)
        self.assertEqual([x['status'] for x in ledger['receipts']], ['success', 'success'])
        ids = json.loads(ledger['receipts'][1]['provider_scan_id'])          # provider ids kept locally
        self.assertEqual(ids['patient_id'], PATIENT)
        self.assertEqual(ids['header:x-request-id'], 'req-abc-1')
        self.assertNotIn(TOKEN, self.files_text())
        self.assertNotIn(S3, self.files_text())

    def test_string_isgood_and_validate_rejection_stops_before_predict(self):
        p, t = self.probe([validate_ok('False')])
        r = p.run(self.payload, self.sha, self.transform, 3)
        self.assertEqual((r['outcome'], r['calls_sent'], len(t.calls)), ('validate_rejected_no_predict', ['validate'], 1))
        self.assertIs(r['validate']['isgood'], False)
        self.assertEqual(r['validate']['isgood_raw_type'], 'str')

    # -- failures -----------------------------------------------------------------
    def test_timeout_is_uncertain_never_retried_and_blocks_next_probe(self):
        p, t = self.probe([requests.exceptions.ReadTimeout('https://api.skiniver.com/validate ' + TOKEN)])
        r = p.run(self.payload, self.sha, self.transform, 0)
        self.assertEqual((r['outcome'], len(t.calls)), ('validate_uncertain_no_retry', 1))
        self.assertNotIn(TOKEN, self.files_text())
        p2, t2 = self.probe([validate_ok(), predict_ok()])
        r2 = p2.run(self.payload, self.sha, self.transform, 0)
        self.assertEqual((r2['outcome'], t2.calls), ('stopped_previous_attempt_unreconciled', []))

    def test_connect_timeout_is_definite_not_sent(self):
        p, _ = self.probe([requests.exceptions.ConnectTimeout('x')])
        r = p.run(self.payload, self.sha, self.transform, 0)
        self.assertEqual(r['outcome'], 'validate_error')
        self.assertEqual(json.loads(self.paths.ledger.read_text())['receipts'][0]['status'], 'error')

    def test_documented_body_error_codes_kept(self):
        for body, code in (({'status': False, 'error': 1}, 'provider_quota_or_access_expired_1'),
                           ({'error': {'error_code': 4}}, 'provider_image_load_failed_4'),
                           ({'status': False, 'error': 'weird_new_code', 'message': 'token ' + TOKEN}, 'provider_body_error')):
            with self.subTest(code=code):
                self.tearDown(); self.setUp()
                p, t = self.probe([Response(body)])
                r = p.run(self.payload, self.sha, self.transform, 0)
                self.assertEqual((r['errors'][0]['code'], len(t.calls)), (code, 1))
                self.assertIsNotNone(r['errors'][0]['provider_code'])
                self.assertNotIn(TOKEN, self.files_text())

    def test_http_errors_4xx_definite_5xx_uncertain_redirect_blocked(self):
        cases = [(Response({'detail': 'bad image'}, status=422), 'provider_invalid_image_or_request_422', 'error'),
                 (Response({'error': 1}, status=403), 'provider_quota_or_access_expired_1', 'error'),
                 (Response(raw=b'<html>oops</html>', status=502), 'provider_http_error', 'uncertain'),
                 (Response(raw=b'', status=302, headers={'Location': 'https://evil.invalid'}), 'provider_redirect_blocked', 'error'),
                 (Response(raw=b'not json', status=200), 'provider_schema_unknown', 'uncertain')]
        for resp, code, status in cases:
            with self.subTest(code=code):
                self.tearDown(); self.setUp()
                p, t = self.probe([resp])
                r = p.run(self.payload, self.sha, self.transform, 0)
                self.assertEqual((r['errors'][0]['code'], len(t.calls)), (code, 1))
                self.assertEqual(json.loads(self.paths.ledger.read_text())['receipts'][0]['status'], status)

    def test_predict_unknown_schema_kept_with_keys(self):
        p, _ = self.probe([validate_ok(), Response({'result': {'label': 'x'}, 'patient_id': PATIENT})])
        r = p.run(self.payload, self.sha, self.transform, 0)
        self.assertEqual(r['outcome'], 'predict_success')
        self.assertFalse(r['predict']['schema_matches_docs'])
        self.assertEqual(r['predict']['response_keys'], ['patient_id', 'result'])
        self.assertNotIn(PATIENT, self.paths.result.read_text(encoding='utf-8'))

    # -- budget and accounting ------------------------------------------------------
    def test_hard_cap_two_calls_one_image(self):
        p, _ = self.probe([validate_ok(), predict_ok()])
        p.run(self.payload, self.sha, self.transform, 0)
        p2, t2 = self.probe([validate_ok()])
        r2 = p2.run(self.payload, self.sha, self.transform, 2)
        self.assertEqual((r2['outcome'], t2.calls), ('stopped_scan_budget_exhausted', []))

    def test_blocked_url_reserves_nothing(self):
        bad = json.loads(json.dumps(CONTRACT))
        bad['routes']['validate']['path'] = '/../validate'
        p = dp.Probe(TOKEN, bad, self.paths, transport=Transport([]))
        r = p.run(self.payload, self.sha, self.transform, 0)
        self.assertEqual(r['errors'][0]['code'], 'blocked_provider_url')
        self.assertFalse(self.paths.ledger.exists())

    def test_reconcile_infers_charging(self):
        for sent, after, expected in ((['validate', 'predict'], 2, 'validate_and_predict_each_counted'),
                                      (['validate', 'predict'], 1, 'only_one_of_two_calls_counted (likely predict only)'),
                                      (['validate'], 0, 'validate_not_counted')):
            self.paths.result.write_text(json.dumps({'dashboard_made_before': 0, 'calls_sent': sent}), encoding='utf-8')
            self.assertEqual(dp.reconcile(self.paths, after)['charging_inference'], expected)

    # -- CLI gates (no network, no ledger) --------------------------------------------
    def test_cli_send_gates_before_any_request(self):
        img = Path(self.tmp.name) / 'img.jpg'
        img.write_bytes(image((600, 600)))
        env = Path(self.tmp.name) / 'env'
        env.write_text('SKINIVE_DERM_API_TOKEN=\n', encoding='utf-8')
        sha = dp.prepare_payload(img.read_bytes())[1]
        with patch.object(dp, 'Paths', lambda: self.paths), patch.object(dp, 'network', side_effect=AssertionError):
            base = ['send', '--image', str(img), '--dashboard-made-before', '0', '--env-file', str(env)]
            self.assertEqual(dp.main(base + ['--expect-sha', sha]), 2)                                   # no consent
            self.assertEqual(dp.main(base + ['--expect-sha', 'f' * 64, '--consent-send-to-skinive']), 2)  # sha mismatch
            with patch.dict('os.environ', {}, clear=True):
                self.assertEqual(dp.main(base + ['--expect-sha', sha, '--consent-send-to-skinive']), 2)   # empty token
        self.assertFalse(self.paths.ledger.exists())


if __name__ == '__main__':
    unittest.main()
