"""Offline tests for the C3 + Skinive gateway.

Every provider request goes through an injected transport; real sockets are
patched to fail. The fixture contract uses a reserved `.invalid` host so a
leak could never reach Skinive. No scan credit can be spent by this file.
"""
import copy
import io
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from api.candidates.c3_skinive_demo_v1 import config as config_mod
from api.candidates.c3_skinive_demo_v1.config import Config, load_contract, load_local_env, https_origin
from api.candidates.c3_skinive_demo_v1.errors import SafeError
from api.candidates.c3_skinive_demo_v1.provider import SkiniveClient
from api.candidates.c3_skinive_demo_v1.receipts import Ledger, LedgerError, safe_code, safe_note
from api.candidates.c3_skinive_demo_v1.server import C3Client, create_app
from api.candidates.c3_skinive_demo_v1.preflight_skinive import check as preflight, scrub
from api.candidates.c3_skinive_demo_v1.check_local_env import check as env_check

ROOT = Path(__file__).resolve().parents[2]
REAL = load_contract()
KEY = 'widget-sentinel-key-never-expose'
TOKEN = 'mgmt-sentinel-token-never-expose'
HOST = 'https://scanner.fixture.invalid'


def fixture_contract():
    c = copy.deepcopy(REAL)
    c['status'] = 'VERIFIED'
    c['direct_api']['base_url'] = HOST
    c['management_api']['base_url'] = 'https://mgmt.fixture.invalid/client/v0/face_scanner'
    return c


def image(size=(640, 800), exif=False):
    out = io.BytesIO()
    im = Image.new('RGB', size, (75, 100, 120))
    if exif:
        meta = Image.Exif()
        meta[274] = 6
        meta[315] = 'private author'
        im.save(out, 'JPEG', exif=meta)
    else:
        im.save(out, 'JPEG')
    return out.getvalue()


class Response:
    def __init__(self, obj=None, status=200, headers=None, raw=None):
        self.status_code, self.headers = status, headers or {}
        self.raw = json.dumps(obj).encode() if raw is None else raw
        self.closed = False

    @property
    def content(self):
        return self.raw

    def iter_content(self, size):
        for start in range(0, len(self.raw), size):
            yield self.raw[start:start + size]

    def close(self):
        self.closed = True


def scan_ok(scan_id='scan-uuid-1', concerns=None, extra=None):
    analysis = {'sex': 'female', 'sex_label': 'Female', 'skin_texture_type': 'combination',
                'detected_skin_types': ['oily', 'sensitive'], 'overall_assessment': 'Visible oiliness.',
                'concerns': concerns if concerns is not None else [
                    {'concern': 'acne', 'label': 'Acne', 'confidence': 0.81},
                    {'concern': 'pigmentation', 'label': 'Pigmentation', 'confidence': 0.4},
                    {'concern': 'enlarged pores', 'label': 'Enlarged pores', 'confidence': 1.7}]}
    body = {'scan_id': scan_id, 'analysis': analysis, 'recommendations': {'serum': [{'sku': 1}], 'toner': []}}
    body.update(extra or {})
    return Response(body)


class Transport:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    def __call__(self, method, url, **kwargs):
        self.calls.append((method, url, kwargs))
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ledger = Path(self.tmp.name) / 'ledger.json'
        self.cfg = Config(widget_key=KEY, api_token=TOKEN, product_id='123', enabled=True, scan_cap=5,
                          contract=fixture_contract(), ledger=self.ledger)
        self.network = patch('requests.sessions.Session.request', side_effect=AssertionError('NO NETWORK IN QA'))
        self.network.start()

    def tearDown(self):
        self.network.stop()
        self.tmp.cleanup()

    def client(self, responses, cfg=None):
        t = Transport(responses)
        return SkiniveClient(cfg or self.cfg, transport=t), t

    def ledger_text(self):
        return self.ledger.read_text(encoding='utf-8') if self.ledger.exists() else ''


class ContractTests(Base):
    def test_repo_contract_is_documented_but_not_verified(self):
        self.assertEqual(REAL['integration_mode'], 'direct_api')
        self.assertNotEqual(REAL['status'], 'VERIFIED')
        self.assertIsNone(REAL['direct_api']['base_url'])
        self.assertEqual(REAL['direct_api']['create']['path'], '/api/widget/scan')
        cfg = Config(widget_key=KEY, enabled=True, contract=REAL, ledger=self.ledger)
        self.assertFalse(cfg.ready)
        self.assertEqual(cfg.not_ready_reason, 'provider_contract_pending')

    def test_missing_contract_file_is_pending(self):
        c = load_contract(Path(self.tmp.name) / 'missing.json')
        self.assertEqual(c['integration_mode'], 'contract_pending')

    def test_contract_has_no_secret(self):
        raw = (ROOT / 'configs/c3_skinive_demo_v1/provider_contract.json').read_text(encoding='utf-8')
        self.assertNotIn('key=', raw.replace('key=WIDGET_KEY', ''))
        self.assertNotRegex(raw, r'[A-Za-z0-9_\-]{40,}')

    def test_https_origin_strict(self):
        self.assertEqual(https_origin('https://a.example'), 'https://a.example')
        for bad in ('http://a.example', 'https://u:p' '@a.example', 'https://a.example/x', 'https://a.example?key=1',
                    'https://a.example:8443', 'ftp://a'):
            self.assertIsNone(https_origin(bad))


class ProviderTests(Base):
    def test_not_ready_zero_network(self):
        for change in (dict(enabled=False), dict(widget_key=''), dict(contract=REAL)):
            cfg = Config(**{**dict(widget_key=KEY, enabled=True, contract=fixture_contract(), ledger=self.ledger), **change})
            c, t = self.client([], cfg)
            with self.assertRaises(SafeError):
                c.analyze(image())
            self.assertEqual(t.calls, [])
        self.assertFalse(self.ledger.exists())

    def test_management_token_never_used_for_scan(self):
        cfg = Config(widget_key='', api_token=TOKEN, enabled=True, contract=fixture_contract(), ledger=self.ledger)
        c, t = self.client([], cfg)
        with self.assertRaises(SafeError) as cm:
            c.analyze(image())
        self.assertEqual(cm.exception.code, 'provider_not_configured')
        self.assertEqual(t.calls, [])

    def test_documented_route_multipart_language_and_literal_concerns(self):
        c, t = self.client([scan_ok()])
        r = c.analyze(image(exif=True), job_id='job1')
        method, url, kw = t.calls[0]
        self.assertEqual(method, 'POST')
        self.assertEqual(url, f'{HOST}/api/widget/scan?key={KEY}')
        self.assertIn('image', kw['files'])
        self.assertEqual(kw['data'], {'language': 'en'})
        self.assertFalse(kw['allow_redirects'])
        self.assertNotIn('Authorization', kw['headers'])
        names = [m['concern'] for m in r['metrics']]
        self.assertEqual(names, ['acne', 'pigmentation', 'enlarged pores'])
        self.assertEqual(r['metrics'][0]['value'], 0.81)
        self.assertIsNone(r['metrics'][2]['value'])                     # 1.7 outside documented 0..1
        self.assertEqual(r['metrics'][2]['value_status'], 'out_of_documented_scale')
        self.assertTrue(all(m['c3_comparable'] is False and m['output_type'] == 'whole_image_label' for m in r['metrics']))
        self.assertEqual(r['recommendations_count'], 1)
        dumped = json.dumps(r)
        for secret in (KEY, TOKEN, 'female', 'Female', 'private author'):
            self.assertNotIn(secret, dumped)
        self.assertNotIn('analysis.sex', r['response_field_names'])
        self.assertTrue(r['transform']['metadata_removed'])

    def test_no_mapping_to_c3_classes(self):
        c, _ = self.client([scan_ok()])
        dumped = json.dumps(c.analyze(image()))
        for c3 in ('melasma', 'papule', 'pustule', 'nodule', 'comedo', 'scar'):
            self.assertNotIn(c3, dumped)

    def test_scan_id_persisted_and_receipt_has_no_secrets(self):
        c, _ = self.client([scan_ok('scan-xyz')])
        r = c.analyze(image(), job_id='job-a')
        row = c.ledger.get(r['receipt_id'])
        self.assertEqual(row['provider_scan_id'], 'scan-xyz')
        self.assertEqual(row['status'], 'success')
        self.assertEqual(row['job_id'], 'job-a')
        self.assertEqual(row['contract_version'], REAL['contract_version'])
        text = self.ledger_text()
        for secret in (KEY, TOKEN, 'Visible oiliness', 'acne', 'scanner.fixture'):
            self.assertNotIn(secret, text)

    def test_zero_concerns_is_not_zero_or_clear(self):
        c, _ = self.client([scan_ok(concerns=[])])
        r = c.analyze(image())
        self.assertEqual(r['metrics'], [])
        self.assertTrue(r['no_concern_returned'])

    def test_documented_failures_definite_no_retry(self):
        for status, code in ((401, 'provider_widget_key_invalid_401'), (402, 'provider_subscription_blocked_402'),
                             (503, 'provider_quota_service_503')):
            with self.subTest(status=status):
                self.ledger.unlink(missing_ok=True)
                c, t = self.client([Response({'detail': 'blocked'}, status=status)])
                with self.assertRaises(SafeError) as cm:
                    c.analyze(image())
                self.assertEqual(cm.exception.code, code)
                self.assertEqual(len(t.calls), 1)
                row = c.ledger.get(cm.exception.receipt_id)
                self.assertEqual((row['status'], row['http_status']), ('error', status))
                self.assertEqual(json.loads(self.ledger_text())['attempts'], 1)   # counted conservatively

    def test_timeout_is_uncertain_never_retried_and_blocks_next(self):
        c, t = self.client([TimeoutError(f'{HOST}/api/widget/scan?key={KEY}')])
        with self.assertRaises(SafeError) as cm:
            c.analyze(image())
        self.assertEqual(cm.exception.code, 'scan_create_unconfirmed_no_retry')
        self.assertTrue(cm.exception.uncertain)
        self.assertEqual(len(t.calls), 1)
        self.assertNotIn(KEY, self.ledger_text())
        self.assertEqual(c.ledger.get(cm.exception.receipt_id)['status'], 'uncertain')
        c2, t2 = self.client([scan_ok()])                # new process, same ledger
        with self.assertRaises(SafeError) as cm2:
            c2.analyze(image())
        self.assertEqual(cm2.exception.code, 'previous_attempt_unreconciled')
        self.assertEqual(t2.calls, [])

    def test_500_and_unparseable_200_are_uncertain(self):
        for resp in (Response({'x': 1}, status=500), Response(raw=b'<html>')):
            with self.subTest(resp=resp.status_code):
                self.ledger.unlink(missing_ok=True)
                c, _ = self.client([resp])
                with self.assertRaises(SafeError) as cm:
                    c.analyze(image())
                self.assertEqual(c.ledger.get(cm.exception.receipt_id)['status'], 'uncertain')

    def test_missing_scan_id_kept_uncertain_but_result_shown(self):
        body = scan_ok()
        payload = json.loads(body.raw)
        del payload['scan_id']
        c, _ = self.client([Response(payload)])
        r = c.analyze(image())
        self.assertFalse(r['scan_known'])
        self.assertEqual(c.ledger.get(r['receipt_id'])['status'], 'uncertain')

    def test_unknown_schema_keeps_scan_id_for_reread(self):
        c, _ = self.client([Response({'scan_id': 'scan-odd', 'result': {}})])
        with self.assertRaises(SafeError) as cm:
            c.analyze(image())
        self.assertEqual(cm.exception.code, 'provider_schema_unknown')
        row = c.ledger.get(cm.exception.receipt_id)
        self.assertEqual((row['provider_scan_id'], row['status']), ('scan-odd', 'error'))

    def test_unknown_error_code_kept_filtered(self):
        c, _ = self.client([Response({'error': {'error_code': 'face_not_centered_v9'},
                                      'message': f'see https://x.invalid/a?key={KEY} for help'}, status=400)])
        with self.assertRaises(SafeError) as cm:
            c.analyze(image())
        row = c.ledger.get(cm.exception.receipt_id)
        self.assertEqual(row['provider_code'], 'face_not_centered_v9')
        self.assertIn('[url]', row['provider_note'])
        self.assertNotIn(KEY, self.ledger_text())

    def test_budget_cap_first_scan_alone_and_hard_cap(self):
        self.cfg.scan_cap = 1
        c, t = self.client([scan_ok(), scan_ok()])
        c.analyze(image())
        with self.assertRaises(SafeError) as cm:
            c.analyze(image())
        self.assertEqual(cm.exception.code, 'scan_budget_exhausted')
        self.assertEqual(len(t.calls), 1)
        with self.assertRaises(ValueError):
            Config(scan_cap=6)

    def test_corrupt_ledger_blocks_paid_action(self):
        self.ledger.write_text('{broken', encoding='utf-8')
        c, t = self.client([scan_ok()])
        with self.assertRaises(SafeError) as cm:
            c.analyze(image())
        self.assertEqual(cm.exception.code, 'ledger_unavailable')
        self.assertEqual(t.calls, [])
        self.assertEqual(self.ledger.read_text(encoding='utf-8'), '{broken')

    def test_redirect_and_oversize_blocked(self):
        c, _ = self.client([Response({}, status=302, headers={'Location': 'https://evil.invalid'})])
        with self.assertRaises(SafeError):
            c.analyze(image())
        self.ledger.unlink()
        c, _ = self.client([Response(raw=b'{' + b' ' * (3 * 1024 * 1024))])
        with self.assertRaises(SafeError):
            c.analyze(image())

    def test_reread_after_restart_get_only_history_bearer(self):
        c, _ = self.client([scan_ok('scan-restart')])
        rid = c.analyze(image())['receipt_id']
        history = Response({'error': {'error_code': -1}, 'data': {'created_at': '2026-11-25', 'detected_concerns': [
            {'concern': 'acne', 'label': 'Acne', 'confidence': 0.8}], 'source': 'widget'}})
        c2, t2 = self.client([history])             # fresh client == restarted process
        r = c2.read_scan(rid)
        method, url, kw = t2.calls[0]
        self.assertEqual(method, 'GET')
        self.assertEqual(url, 'https://mgmt.fixture.invalid/client/v0/face_scanner/history/scan-restart?product_id=123')
        self.assertEqual(kw['headers']['Authorization'], 'Bearer ' + TOKEN)
        self.assertFalse(r['linked_to_current_image'])
        self.assertEqual(r['metrics'][0]['concern'], 'acne')
        self.assertFalse(any(m == 'POST' for m, _, _ in t2.calls))

    def test_reread_requires_scan_id(self):
        c, _ = self.client([Response({'detail': 'x'}, status=401)])
        with self.assertRaises(SafeError) as cm:
            c.analyze(image())
        c2, t2 = self.client([])
        with self.assertRaises(SafeError) as cm2:
            c2.read_scan(cm.exception.receipt_id)
        self.assertEqual(cm2.exception.code, 'provider_scan_unknown')
        self.assertEqual(t2.calls, [])

    def test_url_guard(self):
        c, _ = self.client([])
        for bad in ('http://scanner.fixture.invalid/api/widget/scan?key=a', 'https://other.invalid/api/widget/scan?key=a',
                    'https://scanner.fixture.invalid/api/other?key=a', 'https://scanner.fixture.invalid:444/api/widget/scan?key=a'):
            with self.assertRaises(SafeError):
                c.validate(bad, 'scan')


class LedgerTests(Base):
    def test_atomic_survives_restart_and_summary_hides_ids(self):
        led = Ledger(self.ledger)
        rid = led.reserve(5, 'job', 'v1')
        led.update(rid, status='created', scan_id='private-scan-id')
        summary = Ledger(self.ledger).summary(5)
        self.assertEqual(summary['attempts'], 1)
        self.assertNotIn('private-scan-id', json.dumps(summary))
        self.assertEqual(len(summary['receipts'][0]['provider_scan_fingerprint']), 12)
        self.assertFalse(list(self.ledger.parent.glob('*.tmp')))

    def test_reserved_before_request_blocks_after_crash(self):
        led = Ledger(self.ledger)
        led.reserve(5, 'job', 'v1')                   # crash before any response
        with self.assertRaises(LedgerError) as cm:
            Ledger(self.ledger).check(5)
        self.assertEqual(cm.exception.code, 'previous_attempt_unreconciled')

    def test_sanitizers(self):
        self.assertEqual(safe_code('error_x-1'), 'error_x-1')
        self.assertIsNone(safe_code('<script>'))
        self.assertEqual(safe_code(402), '402')
        note = safe_note('mail a@b.c token ' + 'A' * 40 + ' url https://x/y')
        self.assertNotIn('a@b.c', note)
        self.assertNotIn('A' * 40, note)
        self.assertLessEqual(len(safe_note('x' * 999)), 160)


class StubC3:
    def __init__(self, fail=False, gate=None):
        self.calls, self.fail, self.gate = [], fail, gate

    def health(self):
        return True

    def analyze(self, data, seed):
        self.calls.append((data, seed))
        if self.gate:
            self.gate.wait(3)
        if self.fail:
            raise SafeError('c3_unavailable')
        return {'seed': seed, 'predictions': [], 'threshold_profile': 'FULL_VAL40_T1_NEW_IMAGE_RESEARCH'}


class StubProvider:
    def __init__(self, ledger, fail=None):
        self.calls, self.fail, self.ledger = [], fail, Ledger(ledger)

    def analyze(self, data, job_id=None):
        self.calls.append(job_id)
        if self.fail:
            raise SafeError(self.fail, receipt_id='r' * 32)
        return {'metrics': [{'concern': 'acne', 'value': 0.5}], 'receipt_id': 'r' * 32}

    def read_scan(self, rid):
        return {'receipt_id': rid, 'reread': True, 'metrics': []}


class GatewayTests(Base):
    def setUp(self):
        super().setUp()
        self.c3, self.provider = StubC3(), StubProvider(self.ledger)
        self.app = create_app(self.cfg, self.c3, self.provider)
        self.client_ = self.app.test_client()
        self.url = 'http://127.0.0.1:8014'
        self.headers = {'Origin': self.url}

    def tearDown(self):
        self.app.extensions['skin_jobs'].close()
        super().tearDown()

    def post(self, rid='request-00001', mode='hybrid', consent='true', seed='2026', raw=None, headers=None):
        form = dict(image=(io.BytesIO(raw or image()), 'photo.jpg'), seed=seed, mode=mode,
                    provider_consent=consent, request_id=rid)
        return self.client_.post('/api/skin/jobs', data=form, base_url=self.url,
                                 headers=self.headers if headers is None else headers)

    def job(self, jid):
        end = time.monotonic() + 4
        while time.monotonic() < end:
            j = self.client_.get('/api/skin/jobs/' + jid, base_url=self.url).get_json()
            if j.get('status') in ('success', 'partial', 'error'):
                return j
            time.sleep(.01)
        self.fail('job never completed')

    def test_success_raw_bytes_and_seed_unchanged(self):
        payload = image(exif=True)
        for seed in ('2026', '43', '44'):
            j = self.job(self.post(rid=f'seed-{seed}-0001', raw=payload, seed=seed).json['id'])
            self.assertEqual(j['status'], 'success')
            self.assertEqual(j['skin_api']['source'], 'Skinive')
        self.assertEqual(self.c3.calls, [(payload, 2026), (payload, 43), (payload, 44)])

    def test_cloud_off_or_no_consent_or_unready_zero_provider_calls(self):
        for i, (mode, consent, enabled) in enumerate([('local', 'true', True), ('hybrid', 'false', True), ('hybrid', 'true', False)]):
            self.cfg.enabled = enabled
            j = self.job(self.post(rid=f'local-{i:08}', mode=mode, consent=consent).json['id'])
            self.assertEqual(j['skin_api']['status'], 'skipped')
            self.assertEqual(j['c3']['status'], 'success')
            self.assertEqual(j['status'], 'success' if mode == 'local' else 'partial')
        self.assertEqual(self.provider.calls, [])

    def test_contract_pending_reason_visible(self):
        self.cfg.contract = REAL
        j = self.job(self.post().json['id'])
        self.assertEqual(j['skin_api']['reason'], 'provider_contract_pending')
        self.assertEqual(self.provider.calls, [])

    def test_provider_error_keeps_c3_and_code(self):
        self.provider.fail = 'provider_subscription_blocked_402'
        j = self.job(self.post().json['id'])
        self.assertEqual(j['status'], 'partial')
        self.assertEqual(j['c3']['status'], 'success')
        self.assertEqual(j['skin_api']['error'], 'provider_subscription_blocked_402')
        self.assertEqual(j['skin_api']['receipt_id'], 'r' * 32)

    def test_c3_error_keeps_provider(self):
        self.c3.fail = True
        j = self.job(self.post().json['id'])
        self.assertEqual((j['status'], j['skin_api']['status']), ('partial', 'success'))

    def test_dedup_refresh_does_not_duplicate_scan(self):
        first = self.post().json['id']
        self.job(first)
        again = self.post()
        self.assertEqual((again.json['id'], again.json['duplicate']), (first, True))
        for _ in range(3):
            self.client_.get('/api/skin/jobs/' + first, base_url=self.url)
        self.assertEqual(len(self.provider.calls), 1)
        self.assertEqual(self.post(raw=image((700, 700))).status_code, 409)

    def test_ttl_expiry_no_resend(self):
        jid = self.post().json['id']
        self.job(jid)
        jobs = self.app.extensions['skin_jobs']
        jobs.jobs[jid]['_finished'] -= self.cfg.ttl + 1
        self.assertEqual(self.client_.get('/api/skin/jobs/' + jid, base_url=self.url).status_code, 404)
        self.assertEqual(len(self.provider.calls), 1)

    def test_origin_and_host_guard(self):
        self.assertEqual(self.post(headers={}).status_code, 403)
        self.assertEqual(self.post(headers={'Origin': 'http://evil.invalid'}).status_code, 403)
        self.assertEqual(self.client_.get('/health', base_url='http://evil.invalid:8014').status_code, 403)
        self.assertEqual(self.provider.calls, [])

    def test_bad_inputs(self):
        self.assertEqual(self.post(seed='7').status_code, 400)
        self.assertEqual(self.post(raw=b'not an image').status_code, 400)
        self.assertEqual(self.post(rid='x').status_code, 400)

    def test_health_and_receipts_never_expose_secrets_or_ids(self):
        h = self.client_.get('/health', base_url=self.url)
        body = h.get_data(as_text=True)
        self.assertNotIn(KEY, body)
        self.assertNotIn(TOKEN, body)
        led = Ledger(self.ledger)
        rid = led.reserve(5, 'j', 'v')
        led.update(rid, status='success', scan_id='private-scan-id')
        r = self.client_.get('/api/skinive/receipts', base_url=self.url).get_data(as_text=True)
        self.assertNotIn('private-scan-id', r)
        self.assertIn(rid, r)

    def test_reread_endpoint_get_only(self):
        r = self.client_.get('/api/skinive/receipts/' + 'a' * 32 + '/scan', base_url=self.url)
        self.assertEqual(r.json['reread'], True)
        self.assertEqual(self.client_.get('/api/skinive/receipts/notahex/scan', base_url=self.url).status_code, 404)
        self.assertEqual(self.client_.post('/api/skinive/receipts/' + 'a' * 32 + '/scan', base_url=self.url,
                                           headers=self.headers).status_code, 405)

    def test_static_and_csp(self):
        for path in ('/', '/app.js', '/style.css'):
            r = self.client_.get(path, base_url=self.url)
            self.assertEqual(r.status_code, 200)
            self.assertIn("frame-ancestors 'none'", r.headers['Content-Security-Policy'])
            r.close()


class ConfigAndPreflightTests(Base):
    def test_env_loader_rejects_foreign_keys_and_never_autoloads(self):
        p = Path(self.tmp.name) / 'env'
        p.write_text('PERFECT_API_KEY=x\n', encoding='utf-8')
        with self.assertRaises(ValueError):
            load_local_env(p)
        src = (ROOT / 'api/candidates/c3_skinive_demo_v1/config.py').read_text(encoding='utf-8')
        self.assertNotIn('c3_perfect_skin_v1', src)
        with patch.dict(os.environ, {}, clear=True):
            cfg = Config.from_env()
            self.assertFalse(cfg.enabled)
            self.assertEqual(cfg.scan_cap, 1)
            self.assertFalse(cfg.ready)

    def test_env_file_is_gitignored(self):
        import subprocess
        r = subprocess.run(['git', 'check-ignore', '.env.c3_skinive_demo_v1'], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0)

    def test_preflight_no_token_zero_requests(self):
        cfg = Config(contract=REAL, ledger=self.ledger)
        t = Transport([])
        self.assertEqual(preflight(cfg, t)['requests'], 0)
        self.assertEqual(t.calls, [])

    def test_preflight_get_only_scrubbed(self):
        cfg = Config(api_token=TOKEN, product_id='5', contract=REAL, ledger=self.ledger)
        products = Response({'error': {'error_code': -1}, 'data': {'items': [
            {'id': 5, 'type': 'face_scanner', 'name': 'Private Pharmacy', 'email': 'x@y.z', 'expires_at': '2026-12-25'}]}})
        usage = Response({'error': {'error_code': -1}, 'data': {'scans_used': 0}})
        t = Transport([products, usage])
        r = preflight(cfg, t)
        self.assertEqual([m for m, _, _ in t.calls], ['GET', 'GET'])
        self.assertTrue(all(u.startswith('https://api.skiniver.com/client/v0/face_scanner/') for _, u, _ in t.calls))
        dumped = json.dumps(r)
        for leaked in ('Private Pharmacy', 'x@y.z', TOKEN):
            self.assertNotIn(leaked, dumped)
        self.assertIn('2026-12-25', dumped)
        self.assertFalse(r['scan_route_called'])
        self.assertEqual(scrub('hello world'), '<str>')

    def env_check(self, text):
        p = Path(self.tmp.name) / 'env_check'
        p.write_text(text, encoding='utf-8')
        return env_check(p)

    def test_env_check_template_and_valid_fill_never_echo_values(self):
        example = (ROOT / 'api/candidates/c3_skinive_demo_v1/.env.example').read_text(encoding='utf-8')
        report, code = self.env_check(example)
        self.assertEqual((code, report['issues']), (1, ['no_analysis_credential:fill_SKINIVE_WIDGET_KEY_or_SKINIVE_DERM_API_TOKEN']))
        self.assertEqual(report['SKINIVE_ENABLED'], 'false')
        filled = example.replace('SKINIVE_WIDGET_KEY=', 'SKINIVE_WIDGET_KEY=' + KEY + '/x+y==') \
                        .replace('SKINIVE_API_TOKEN=', 'SKINIVE_API_TOKEN=' + TOKEN) \
                        .replace('SKINIVE_PRODUCT_ID=', 'SKINIVE_PRODUCT_ID=42')
        report, code = self.env_check(filled)
        self.assertEqual((code, report['issues']), (0, []))
        self.assertEqual((report['SKINIVE_WIDGET_KEY'], report['SKINIVE_API_TOKEN']), ('set', 'set'))
        dumped = json.dumps(report)
        for leaked in (KEY, TOKEN, '42'):
            self.assertNotIn(leaked, dumped)

    def test_env_check_flags_common_paste_mistakes_without_echo(self):
        cases = {
            f'SKINIVE_WIDGET_KEY={HOST}/w?key={KEY}': 'SKINIVE_WIDGET_KEY:looks_like_full_url_paste_only_the_key',
            f'SKINIVE_WIDGET_KEY=key={KEY}': 'SKINIVE_WIDGET_KEY:remove_key=_prefix',
            f'SKINIVE_WIDGET_KEY={KEY}&lang=en': 'SKINIVE_WIDGET_KEY:contains_url_characters_?&#',
            f'SKINIVE_WIDGET_KEY={KEY}\nSKINIVE_API_TOKEN=Bearer {TOKEN}': 'SKINIVE_API_TOKEN:remove_Bearer_prefix',
            f'SKINIVE_WIDGET_KEY={KEY}\nSKINIVE_API_TOKEN={KEY}': 'SKINIVE_WIDGET_KEY_equals_SKINIVE_API_TOKEN:they_are_different_credentials',
            f'SKINIVE_WIDGET_KEY={KEY}\n{HOST}/w?key={KEY}': 'line_2:unsupported_entry_gateway_will_refuse',
            f'SKINIVE_WIDGET_KEY={KEY}\nSKINIVE_SCAN_CAP=9': 'SKINIVE_SCAN_CAP:must_be_1_to_5',
            f'SKINIVE_WIDGET_KEY={KEY}\nC3_BASE_URL=https://example.com': 'C3_BASE_URL:must_be_http_loopback_origin',
            f'SKINIVE_DERM_API_TOKEN=Bearer {TOKEN}': 'SKINIVE_DERM_API_TOKEN:remove_Bearer_prefix',
            f'SKINIVE_DERM_API_TOKEN={TOKEN}\nSKINIVE_API_TOKEN={TOKEN}':
                'SKINIVE_API_TOKEN_equals_SKINIVE_DERM_API_TOKEN:they_are_different_credentials',
        }
        for text, expected in cases.items():
            report, code = self.env_check(text + '\n')
            self.assertEqual(code, 1)
            self.assertIn(expected, report['issues'])
            dumped = json.dumps(report)
            for leaked in (KEY, TOKEN, 'fixture.invalid'):
                self.assertNotIn(leaked, dumped)
        self.assertEqual(env_check(Path(self.tmp.name) / 'absent')[1], 2)

    def test_derm_token_alone_is_enough_declared_only_and_loadable(self):
        report, code = self.env_check(f'SKINIVE_DERM_API_TOKEN={TOKEN}\nSKINIVE_ENABLED=false\n')
        self.assertEqual((code, report['issues'], report['SKINIVE_DERM_API_TOKEN']), (0, [], 'set'))
        self.assertNotIn(TOKEN, json.dumps(report))
        p = Path(self.tmp.name) / 'env_derm'
        p.write_text(f'SKINIVE_DERM_API_TOKEN={TOKEN}\n', encoding='utf-8')
        with patch.dict(os.environ, {}, clear=True):
            load_local_env(p)
            cfg = Config.from_env()
            self.assertEqual(cfg.derm_token, TOKEN)
            self.assertNotIn(TOKEN, repr(cfg))
            self.assertFalse(cfg.ready)
        # Gateway/UI never read this token; only the CLI probe derm_probe.py does.
        for name in ('provider.py', 'server.py', 'jobs.py', 'preflight_skinive.py', 'app.js', 'index.html'):
            src = (ROOT / 'api/candidates/c3_skinive_demo_v1' / name).read_text(encoding='utf-8')
            self.assertNotIn('derm_token', src)
            self.assertNotIn('SKINIVE_DERM_API_TOKEN', src)


class C3AdapterTests(unittest.TestCase):
    def test_wrapper_maps_reused_client_errors(self):
        from api.candidates.c3_perfect_skin_v1 import provider as perfect
        c = C3Client(Config(ledger=Path(tempfile.gettempdir()) / 'unused.json'))

        def boom(data, seed):
            raise perfect.SafeError('c3_gpu_busy')
        c.inner.analyze = boom
        with self.assertRaises(SafeError) as cm:
            c.analyze(b'x', 2026)
        self.assertEqual(cm.exception.code, 'c3_gpu_busy')


if __name__ == '__main__':
    unittest.main()
