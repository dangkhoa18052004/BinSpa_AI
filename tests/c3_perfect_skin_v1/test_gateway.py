"""Offline tests. Every provider request is injected; sockets forbidden."""
import io
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from api.candidates.c3_perfect_skin_v1.config import Config
from api.candidates.c3_perfect_skin_v1.jobs import JobStore
from api.candidates.c3_perfect_skin_v1.provider import API, Budget, PerfectClient, SafeError, derivative, engine_code
from api.candidates.c3_perfect_skin_v1.server import C3Client, create_app
from api.candidates.c3_perfect_skin_v1.preflight_perfect import check as account_check, select_sd_cost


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

    def iter_content(self, size):
        for start in range(0, len(self.raw), size):
            yield self.raw[start:start+size]

    def close(self):
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def json(self):
        return json.loads(self.raw)


def envelope(data):
    return Response({'status': 200, 'data': data})


def metadata(url='https://yce-us.s3-accelerate.amazonaws.com/upload?signature=private'):
    return envelope({'files': [{'file_id': 'fixture-file', 'requests': [{'method': 'PUT', 'url': url,
                'headers': {'Authorization': 'malicious-header', 'Cookie': 'never-forward'}}]}]})


def success(mask=False):
    row = {'type': 'pore', 'raw_score': 63.25, 'ui_score': 77}
    if mask:
        row['mask_urls'] = ['https://yce-us.s3-accelerate.amazonaws.com/result?signature=private']
    return envelope({'task_status': 'success', 'results': {'output': [row]}})


class Transport:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    def __call__(self, method, url, **kwargs):
        self.calls.append((method, url, kwargs))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class ProviderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cfg = Config(key='offline-sentinel-never-expose', enabled=True, account_verified=True,
                          auth_mode='bearer', ledger=Path(self.tmp.name)/'ledger.json')
        # Any accidental non-injected provider call fails the test immediately.
        self.network = patch('requests.sessions.Session.request', side_effect=AssertionError('NO NETWORK IN MOCK QA'))
        self.network.start()

    def tearDown(self):
        self.network.stop()
        self.tmp.cleanup()

    def client(self, responses):
        t = Transport(responses)
        return PerfectClient(self.cfg, transport=t, sleep=lambda seconds: None), t

    def prefix(self):
        return [metadata(), Response(raw=b''), envelope({'task_id': 'fixture-task'})]

    def test_success_missing_metric_null_and_raw_not_ui(self):
        c, t = self.client(self.prefix()+[success()])
        r = c.analyze(image())
        self.assertEqual(r['metrics'][0]['value'], 63.25)
        self.assertIsNone(r['metrics'][1]['value'])
        self.assertEqual(r['metrics'][1]['score_direction'], 'unknown')
        self.assertEqual(t.calls[2][2]['json']['dst_actions'], ['pore', 'oiliness'])
        self.assertNotIn('signature', json.dumps(r))

    def test_standard_v21_task_and_v20_file_from_official_reference(self):
        c, t = self.client(self.prefix()+[success()])
        result = c.analyze(image())
        self.assertEqual(t.calls[0][1], 'https://yce-api-01.makeupar.com/s2s/v2.0/file')
        self.assertEqual(t.calls[2][1], 'https://yce-api-01.makeupar.com/s2s/v2.1/task/skin-analysis')
        self.assertEqual(t.calls[3][1], t.calls[2][1]+'/fixture-task')
        self.assertEqual(result['api_version'], '2.1')

    def test_v21_documented_storage_bucket_only(self):
        c, t = self.client([Response(raw=b'fixture')])
        self.assertEqual(c.request('GET', 'https://s3-us-west-2.amazonaws.com/yce-us/results/mask.png', c.clock()+10), b'fixture')
        self.assertNotIn('Authorization', t.calls[0][2]['headers'])
        with self.assertRaisesRegex(SafeError, 'blocked_provider_url'):
            c.request('GET', 'https://s3-us-west-2.amazonaws.com/other-bucket/mask.png', c.clock()+10)
        with self.assertRaisesRegex(SafeError, 'blocked_provider_url'):
            c.request('POST', API+'/task/skin-analysis', c.clock()+10, api=True)

    def test_storage_no_bearer_or_provider_injected_headers(self):
        c, t = self.client(self.prefix()+[success()])
        c.analyze(image())
        headers = t.calls[1][2]['headers']
        self.assertEqual(set(headers), {'Content-Type', 'Content-Length'})
        self.assertTrue(t.calls[0][2]['headers']['Authorization'].startswith('Bearer '))
        self.assertTrue(all(x[2]['allow_redirects'] is False for x in t.calls))

    def test_not_ready_zero_network(self):
        self.cfg.account_verified = False
        c, t = self.client([])
        with self.assertRaisesRegex(SafeError, 'provider_not_configured'):
            c.analyze(image())
        self.assertEqual(t.calls, [])

    def test_unknown_auth_zero_network(self):
        self.cfg.auth_mode = 'secret-exchange'
        c, t = self.client([])
        with self.assertRaises(SafeError):
            c.analyze(image())
        self.assertFalse(t.calls)

    def test_task_401_keeps_auth_reason_no_retry(self):
        c, t = self.client([metadata(), Response(raw=b''), Response({}, 401)])
        with self.assertRaisesRegex(SafeError, 'provider_auth_401'):
            c.analyze(image())
        self.assertEqual(len(t.calls), 3)

    def test_create_timeout_never_retries_reserves_budget(self):
        c, t = self.client([metadata(), Response(raw=b''), TimeoutError('SECRET https://bad/?key=secret')])
        with self.assertRaises(SafeError) as caught:
            c.analyze(image())
        self.assertEqual(caught.exception.code, 'task_create_unconfirmed_no_retry')
        self.assertTrue(caught.exception.uncertain)
        self.assertEqual(len(t.calls), 3)
        self.assertNotIn('SECRET', str(caught.exception))
        self.assertEqual(json.loads(self.cfg.ledger.read_text())['reserved_units'], 9)

    def test_get_retry_after_no_create_retry(self):
        waits = []
        c, t = self.client(self.prefix()+[Response({}, 429, {'Retry-After': '4'}), envelope({'task_status': 'running'}), success()])
        c.sleep = waits.append
        c.analyze(image())
        self.assertEqual(waits[0], 4)
        self.assertEqual(sum(m == 'POST' and '/task/' in u for m, u, kw in t.calls), 1)

    def test_get_500_and_transport_retry_same_task(self):
        c, t = self.client(self.prefix()+[Response({}, 503), TimeoutError('private'), success()])
        c.analyze(image())
        paths = [u for m, u, _ in t.calls if m == 'GET']
        self.assertEqual(len(set(paths)), 1)

    def test_auth_and_quota_errors_sanitized(self):
        for status in (401, 403, 429, 500):
            c, t = self.client([Response({'error': '<script>secret</script>'}, status)])
            with self.assertRaises(SafeError) as e:
                c.analyze(image())
            self.assertNotIn('script', str(e.exception))
            self.assertEqual(len(t.calls), 1)

    def test_provider_rejected_does_not_retry(self):
        c, t = self.client(self.prefix()+[envelope({'task_status': 'error', 'error': 'raw-private'})])
        with self.assertRaisesRegex(SafeError, 'provider_image_or_task_rejected'):
            c.analyze(image())
        self.assertEqual(len(t.calls), 4)

    def test_engine_error_keeps_only_whitelist_code_and_private_ram_task(self):
        c, t = self.client(self.prefix()+[envelope({'task_status':'error','error':'error_no_face','error_message':'private message'})])
        with self.assertRaises(SafeError) as caught:
            c.analyze(image())
        self.assertEqual(caught.exception.provider_code, 'error_no_face')
        self.assertEqual(caught.exception.task_id, 'fixture-task')
        self.assertNotIn('private', str(caught.exception))
        self.assertNotIn('fixture-task', str(caught.exception))

    def test_status_diagnostics_only_get_never_creates_task(self):
        c, t = self.client([envelope({'task_status':'error','error':'error_no_face'})])
        result = c.read_status('fixture-task')
        self.assertEqual(result, {'task_status':'error','provider_code':'error_no_face'})
        self.assertEqual([x[0] for x in t.calls], ['GET'])

    def test_runtime_face_bounds_and_future_codes_retained_without_raw_content(self):
        self.assertEqual(engine_code('error_src_face_out_of_bound'),'error_src_face_out_of_bound')
        self.assertEqual(engine_code('error_future_provider_case'),'error_future_provider_case')
        for unsafe in ('https://private/?token=secret','<script>secret</script>','Bearer secret','error_'+('x'*100),{'code':'secret'}):
            self.assertIsNone(engine_code(unsafe))
        c,t = self.client([envelope({'task_status':'error','error':'error_src_face_out_of_bound'})])
        self.assertEqual(c.read_status('fixture-task')['provider_code'],'error_src_face_out_of_bound')
        self.assertEqual([x[0] for x in t.calls],['GET'])

    def test_poll_limit(self):
        self.cfg.max_polls = 2
        c, t = self.client(self.prefix()+[envelope({'task_status': 'running'})]*2)
        with self.assertRaisesRegex(SafeError, 'provider_poll_limit'):
            c.analyze(image())

    def test_deadline_retry_after_not_shortened(self):
        self.cfg.deadline = .2
        c, t = self.client(self.prefix()+[Response({}, 429, {'Retry-After': '10'})])
        with self.assertRaisesRegex(SafeError, 'provider_deadline'):
            c.analyze(image())

    def test_ssrf_hosts_ports_schemes(self):
        c, _ = self.client([])
        for u in ['http://yce-us.s3-accelerate.amazonaws.com/x', 'https://127.0.0.1/a',
                  'https://yce-us.s3-accelerate.amazonaws.com.attacker.test/a',
                  'https://user:pass' '@yce-us.s3-accelerate.amazonaws.com/a',
                  'https://yce-us.s3-accelerate.amazonaws.com:444/a']:
            with self.subTest(u=u), self.assertRaisesRegex(SafeError, 'blocked_provider_url'):
                c.request('GET', u, c.clock()+10)

    def test_upload_redirect_no_follow(self):
        c, t = self.client([metadata(), Response({}, 307, {'Location': 'http://127.0.0.1/private'})])
        with self.assertRaisesRegex(SafeError, 'provider_redirect_blocked'):
            c.analyze(image())
        self.assertEqual(len(t.calls), 2)
        self.assertFalse(self.cfg.ledger.exists())

    def test_output_size_cap(self):
        c, t = self.client([Response(raw=b'x'*100)])
        with self.assertRaisesRegex(SafeError, 'provider_response_too_large'):
            c.request('GET', API+'/file', c.clock()+10, api=True, limit=10)
        self.assertTrue(t.responses == [])

    def test_mask_metadata_stripped_and_url_not_returned(self):
        out = io.BytesIO()
        Image.new('RGBA', (20, 30)).save(out, 'PNG')
        c, t = self.client(self.prefix()+[success(mask=True), Response(raw=out.getvalue())])
        r = c.analyze(image())
        self.assertTrue(r['metrics'][0]['mask'].startswith('data:image/png;base64,'))
        self.assertNotIn('Authorization', t.calls[-1][2]['headers'])
        self.assertNotIn('https:', json.dumps(r))

    def test_invalid_mask_preserves_metrics(self):
        c, t = self.client(self.prefix()+[success(mask=True), Response(raw=b'PK zip not supported')])
        r = c.analyze(image())
        self.assertEqual(r['metrics'][0]['value'], 63.25)
        self.assertEqual(r['metrics'][0]['mask_status'], 'unavailable')

    def test_unknown_schema_and_no_scores_error(self):
        for obj in ({'output': []}, {'url': 'https://bad/zip'}, {'output': [{'type': 'pore', 'raw_score': float('nan')}]}):
            c, _ = self.client([])
            with self.assertRaises(SafeError):
                c.results(obj, c.clock()+10)

    def test_budget_survives_new_client_and_counts_unknown_failure(self):
        Budget(self.cfg.ledger).reserve(9)
        with self.assertRaisesRegex(SafeError, 'smoke_budget_exhausted'):
            Budget(self.cfg.ledger).reserve(9)
        self.assertEqual(json.loads(self.cfg.ledger.read_text()), {'attempts': 1, 'reserved_units': 9})

    def test_exhausted_reservation_blocks_even_metadata_and_upload(self):
        Budget(self.cfg.ledger).reserve(9)
        c, t = self.client([])
        with self.assertRaisesRegex(SafeError, 'smoke_budget_exhausted'):
            c.analyze(image())
        self.assertEqual(t.calls, [])

    def test_small_image_not_upscaled(self):
        with self.assertRaisesRegex(SafeError, 'provider_image_too_small'):
            derivative(image((300, 400)))

    def test_exif_transform_resize_strip(self):
        payload, t = derivative(image((3000, 2000), exif=True))
        self.assertEqual(t['original_size'], [3000, 2000])
        self.assertEqual(t['oriented_size'], [2000, 3000])
        self.assertEqual(t['provider_size'], [1707, 2560])
        self.assertEqual(t['exif_orientation'], 6)
        with Image.open(io.BytesIO(payload)) as im:
            self.assertFalse(im.getexif())
        self.assertEqual(t['scale_xy'], [1707/2000, 2560/3000])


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
        return {'seed': seed, 'predictions': [], 'bundle_sha256': 'fixture', 'threshold_profile': 'FULL_VAL40_T1_NEW_IMAGE_RESEARCH'}


class StubProvider:
    def __init__(self, fail=False, gate=None):
        self.calls, self.fail, self.gate = [], fail, gate

    def analyze(self, data):
        self.calls.append(data)
        if self.gate:
            self.gate.wait(3)
        if self.fail:
            raise SafeError('provider_quota_429')
        return {'metrics': []}


class GatewayTests(unittest.TestCase):
    def setUp(self):
        self.cfg = Config(key='offline-sentinel', enabled=True, account_verified=True, auth_mode='bearer')
        self.c3, self.provider = StubC3(), StubProvider()
        self.app = create_app(self.cfg, self.c3, self.provider)
        self.client = self.app.test_client()
        self.network = patch('requests.sessions.Session.request', side_effect=AssertionError('NO NETWORK'))
        self.network.start()
        self.headers = {'Origin': 'http://127.0.0.1:8013'}
        self.url = 'http://127.0.0.1:8013'

    def tearDown(self):
        self.app.extensions['skin_jobs'].close()
        self.network.stop()

    def post(self, rid='request-00001', mode='hybrid', consent='true', seed='2026', raw=None, extra=None):
        form = dict(image=(io.BytesIO(raw or image()), 'photo.jpg'), seed=seed, mode=mode,
                    provider_consent=consent, request_id=rid)
        form.update(extra or {})
        # Keep Werkzeug's TEST REQUEST builder in RAM too (not server code).
        from werkzeug.test import EnvironBuilder
        b = EnvironBuilder(path='/api/skin/jobs', method='POST', data=form, base_url=self.url, headers=self.headers)
        environ = b.get_environ()
        try:
            return self.client.open(environ)
        finally:
            environ['wsgi.input'].close()
            b.close()

    def job(self, jid, terminal=True):
        end = time.monotonic() + 4
        while time.monotonic() < end:
            r = self.client.get('/api/skin/jobs/'+jid, base_url=self.url)
            j = r.get_json()
            if not terminal or j.get('status') in ('success', 'partial', 'error'):
                return j
            time.sleep(.01)
        self.fail('job never completed')

    def test_success_and_original_bytes_seed_unchanged(self):
        payload = image(exif=True)
        r = self.post(raw=payload, seed='44')
        self.assertEqual(r.status_code, 202)
        j = self.job(r.json['id'])
        self.assertEqual(j['status'], 'success')
        self.assertEqual(self.c3.calls, [(payload, 44)])
        self.assertNotIn('_data', j)

    def test_cloud_off_no_consent_or_unconfigured_zero_requests(self):
        for i, (mode, consent, ready) in enumerate([('local', 'true', True), ('hybrid', 'false', True), ('hybrid', 'true', False)]):
            self.cfg.account_verified = ready
            j = self.job(self.post(rid=f'local-{i:08}', mode=mode, consent=consent).json['id'])
            self.assertEqual(j['skin_api']['status'], 'skipped')
            self.assertEqual(j['c3']['status'], 'success')
            self.assertEqual(j['status'], 'success' if mode=='local' else 'partial')
        self.assertEqual(self.provider.calls, [])

    def test_backend_disabled_hybrid_reports_partial_with_zero_cloud_calls(self):
        self.cfg.enabled=False
        j=self.job(self.post().json['id'])
        self.assertEqual(j['status'],'partial')
        self.assertEqual(j['skin_api']['reason'],'provider_disabled')
        self.assertEqual(j['c3']['status'],'success')
        self.assertEqual(self.provider.calls,[])

    def test_provider_error_keeps_c3_partial(self):
        self.provider.fail = True
        j = self.job(self.post().json['id'])
        self.assertEqual(j['status'], 'partial')
        self.assertEqual(j['c3']['status'], 'success')
        self.assertEqual(j['skin_api']['error'], 'provider_quota_429')

    def test_private_task_id_stays_ram_and_status_endpoint_only_reads(self):
        def rejected(data):
            ex = SafeError('provider_image_or_task_rejected', task_known=True, provider_code='error_no_face')
            ex.task_id = 'private-provider-task'
            raise ex
        self.provider.analyze = rejected
        calls = []
        def read(task):
            calls.append(task)
            return dict(task_status='error', provider_code='error_no_face')
        self.provider.read_status = read
        jid = self.post().json['id']
        j = self.job(jid)
        self.assertEqual(j['skin_api']['provider_code'], 'error_no_face')
        self.assertNotIn('private-provider-task', json.dumps(j))
        r = self.client.get('/api/skin/jobs/'+jid+'/provider-status', base_url=self.url)
        self.assertEqual(r.json, dict(task_status='error', provider_code='error_no_face'))
        self.assertEqual(calls, ['private-provider-task'])

    def test_c3_error_keeps_provider_partial(self):
        self.c3.fail = True
        j = self.job(self.post().json['id'])
        self.assertEqual(j['status'], 'partial')
        self.assertEqual(j['skin_api']['status'], 'success')

    def test_both_error(self):
        self.c3.fail = self.provider.fail = True
        self.assertEqual(self.job(self.post().json['id'])['status'], 'error')

    def test_slow_provider_c3_visible_before_done(self):
        self.provider.gate = threading.Event()
        jid = self.post().json['id']
        try:
            end = time.monotonic()+2
            while time.monotonic() < end:
                j = self.job(jid, terminal=False)
                if j['c3']['status'] == 'success':
                    break
                time.sleep(.01)
            self.assertEqual(j['c3']['status'], 'success')
            self.assertEqual(j['status'], 'running')
        finally:
            self.provider.gate.set()

    def test_dedup_poll_and_conflict(self):
        r = self.post()
        again = self.post()
        self.assertEqual(r.json['id'], again.json['id'])
        self.assertTrue(again.json['duplicate'])
        self.job(r.json['id'])
        for _ in range(5):
            self.job(r.json['id'])
        self.assertEqual(len(self.provider.calls), 1)
        self.assertEqual(self.post(seed='43').status_code, 409)

    def test_queue_one_active_two_wait_busy_no_extra_cloud(self):
        self.c3.gate = self.provider.gate = gate = threading.Event()
        try:
            for i in range(3):
                self.assertEqual(self.post(rid=f'queue-{i:08}').status_code, 202)
            self.assertEqual(self.post(rid='queue-overflow').status_code, 429)
            self.assertLessEqual(len(self.provider.calls), 1)
        finally:
            gate.set()

    def test_ttl_and_restart_no_resend(self):
        jid = self.post().json['id']
        self.job(jid)
        jobs = self.app.extensions['skin_jobs']
        jobs.clock = lambda: time.monotonic()+901
        self.assertIsNone(jobs.get(jid))
        self.assertNotIn('request-00001', jobs.requests)
        jobs.close()
        self.assertEqual(jobs.jobs, {})
        other = JobStore(self.cfg, self.c3.analyze, self.provider)
        try:
            self.assertIsNone(other.get(jid))
            self.assertEqual(len(self.provider.calls), 1)
        finally:
            other.close()

    def test_origin_host_required(self):
        self.headers = {}
        self.assertEqual(self.post().status_code, 403)
        self.headers = {'Origin': 'https://attacker.test'}
        self.assertEqual(self.post().status_code, 403)
        r = self.client.get('/health', base_url='http://attacker.test:8013')
        self.assertEqual(r.status_code, 403)

    def test_bad_image_seed_size_and_unknown_host_field(self):
        self.assertEqual(self.post(raw=b'broken').status_code, 400)
        self.assertEqual(self.post(seed='1').status_code, 400)
        self.assertEqual(self.post(extra={'url': 'http://internal'}).status_code, 400)
        self.assertEqual(self.post(raw=b'x'*(15*1024*1024+1)).status_code, 400)
        self.assertFalse(self.provider.calls)

    def test_small_no_face_still_c3(self):
        j = self.job(self.post(mode='local', raw=image((100, 100))).json['id'])
        self.assertEqual(j['c3']['status'], 'success')

    def test_health_only_booleans_no_keys(self):
        r = self.client.get('/health', base_url=self.url)
        self.assertEqual(set(r.json), {'gateway', 'c3_reachable', 'provider_configured'})
        self.assertTrue(all(type(v) is bool for v in r.json.values()))
        self.assertNotIn('offline-sentinel', r.text)
        self.assertEqual(r.headers['Cache-Control'], 'no-store')
        self.assertNotIn('Access-Control-Allow-Origin', r.headers)

    def test_static_files_and_csp(self):
        for path in ('/', '/app.js', '/style.css'):
            with self.client.get(path, base_url=self.url) as r:
                self.assertEqual(r.status_code, 200)
                self.assertIn("connect-src 'self'", r.headers['Content-Security-Policy'])

    def test_multipart_large_file_stays_ram(self):
        from werkzeug.test import EnvironBuilder
        # Random opaque bytes test multipart storage, independent of image decode.
        b = EnvironBuilder(method='POST', data={'image': (io.BytesIO(b'x'*700000), 'large.jpg')})
        environ = b.get_environ()
        req = self.app.request_class(environ)
        try:
            self.assertIsInstance(req.files['image'].stream, io.BytesIO)
        finally:
            req.close()
            environ['wsgi.input'].close()
            b.close()


class C3TransportTests(unittest.TestCase):
    def test_c3_gpu_busy_distinguished_from_unreachable(self):
        failure = dict(status='technical_error', message='GPU đang được một tiến trình tính toán khác sử dụng. Hãy thử lại khi job đó kết thúc.')
        with patch('requests.sessions.Session.request', return_value=Response(failure, status=503)):
            with self.assertRaisesRegex(SafeError, '^c3_gpu_busy$'):
                C3Client(Config()).analyze(image(), 2026)

    def test_c3_unknown_503_does_not_expose_raw_error(self):
        with patch('requests.sessions.Session.request', return_value=Response({'message': 'private traceback secret'}, status=503)):
            with self.assertRaisesRegex(SafeError, '^c3_inference_error$'):
                C3Client(Config()).analyze(image(), 2026)

    def test_http_adapter_preserves_all_result_fields_three_seeds(self):
        payload = image(exif=True)
        for seed in (2026, 43, 44):
            result = dict(seed=seed, research_only=True, threshold_profile='FULL_VAL40_T1_NEW_IMAGE_RESEARCH',
                          model='fixture', bundle_sha256='bundle', thresholds=[.5]*8,
                          predictions=[dict(class_id=4, source='B0', score=.729999999, bbox_xyxy=[1.00001, 2, 4, 6], tile_id='full')])
            response = Response(result)
            with patch('requests.sessions.Session.request', return_value=response) as http:
                received = C3Client(Config()).analyze(payload, seed)
            self.assertEqual(received, result)
            self.assertEqual(http.call_args.kwargs['files']['image'][1], payload)
            self.assertEqual(http.call_args.kwargs['data']['seed'], str(seed))
            self.assertFalse(http.call_args.kwargs['allow_redirects'])

    def test_c3_timeout_redacted(self):
        with patch('requests.sessions.Session.request', side_effect=TimeoutError('private source text')):
            with self.assertRaisesRegex(SafeError, '^c3_unavailable$'):
                C3Client(Config()).analyze(image(), 2026)

    def test_c3_incompatible_threshold_contract_rejected(self):
        with patch('requests.sessions.Session.request', return_value=Response(dict(seed=2026, research_only=True, threshold_profile='HELD_FOLD'))):
            with self.assertRaisesRegex(SafeError, 'c3_contract_mismatch'):
                C3Client(Config()).analyze(image(), 2026)


class AccountPreflightTests(unittest.TestCase):
    def test_no_key_means_zero_metadata_or_task_requests(self):
        result = account_check(Config())
        self.assertEqual(result['status'], 'MISSING_KEY')
        self.assertEqual(result['metadata_get_calls'], 0)
        self.assertFalse(result['task_creation_allowed'])

    def test_cost_must_match_exact_version_and_single_result_sd(self):
        row = dict(description='AI Skin Analysis for SD 1~4 concerns', amount=9, unit='result_image', proc_unit=1,
                   run_task_url='https://yce-api-01.makeupar.com/s2s/v2.1/task/skin-analysis')
        self.assertEqual(select_sd_cost([row]), 9)
        self.assertIsNone(select_sd_cost([dict(row, run_task_url=API+'/task/skin-analysis')]))
        self.assertIsNone(select_sd_cost([dict(row, description='HD 1~4 concerns')]))
        self.assertIsNone(select_sd_cost([dict(row, proc_unit=2)]))

    def test_read_only_catalog_success_does_not_enable_paid_tasks(self):
        class Catalog:
            def __init__(self): self.calls = []
            def request(self, method, url, end, **kwargs):
                self.calls.append((method, url))
                return json.dumps({'result': {'skus': [], 'next_token': None}}).encode()
        client = Catalog()
        result = account_check(Config(key='offline-fixture', auth_mode='bearer'), client)
        self.assertTrue(result['auth_verified'])
        self.assertIsNone(result['standard_v21_sd_cost'])
        self.assertFalse(result['entitlement_verified'])
        self.assertFalse(result['task_creation_allowed'])
        self.assertEqual(client.calls, [('GET', API+'/credit/feature-cost')])


if __name__ == '__main__':
    unittest.main(verbosity=2)
