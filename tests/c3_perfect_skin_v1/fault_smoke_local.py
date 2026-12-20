"""Real loopback C3 + simulated provider error; no dataset/cloud requests.

This does NOT verify Perfect credentials, entitlements or live availability.
"""
import argparse
import io
import json
import sys
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from api.candidates.c3_perfect_skin_v1.config import Config
from api.candidates.c3_perfect_skin_v1.provider import SafeError
from api.candidates.c3_perfect_skin_v1.server import C3Client, create_app


class RejectedProvider:
    def __init__(self):
        self.calls = 0

    def analyze(self, data):
        self.calls += 1
        raise SafeError('provider_quota_429')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path, help='Explicit selected photo, used only via loopback C3')
    args = parser.parse_args()
    cfg = Config(key='noncredential-offline-fixture', auth_mode='bearer', enabled=True, account_verified=True)
    c3 = C3Client(cfg)
    assert c3.health(), 'Local C3 must be reachable'
    provider = RejectedProvider()
    app = create_app(cfg, c3, provider)
    jobs = app.extensions['skin_jobs']
    try:
        if args.image:
            payload = args.image.resolve(strict=True).read_bytes()
        else:
            photo = io.BytesIO()
            Image.new('RGB', (100, 100), (75, 90, 110)).save(photo, 'PNG')
            payload = photo.getvalue()
        direct = c3.analyze(payload, 2026)
        start = time.perf_counter()
        with app.test_client() as client:
            r = client.post('/api/skin/jobs', data={
                'image': (io.BytesIO(payload), 'synthetic.png'), 'seed': '2026',
                'mode': 'hybrid', 'provider_consent': 'true', 'request_id': uuid.uuid4().hex},
                headers={'Origin': 'http://127.0.0.1:8013'}, base_url='http://127.0.0.1:8013')
            assert r.status_code == 202
            jid = r.json['id']
            end = time.monotonic() + 250
            while time.monotonic() < end:
                j = jobs.get(jid)
                if j['status'] in ('success', 'partial', 'error'):
                    break
                time.sleep(.1)
        assert j['status'] == 'partial' and j['c3']['status'] == 'success', j['c3'].get('error')
        assert j['skin_api']['status'] == 'error' and j['skin_api']['error'] == 'provider_quota_429'
        actual = j['c3']['result']
        for key in ('predictions', 'selector', 'thresholds', 'threshold_profile', 'model_sha256', 'bundle_sha256', 'passes'):
            assert actual[key] == direct[key], key
        assert provider.calls == 1
        receipt = dict(at=datetime.now(timezone(timedelta(hours=7))).isoformat(), status='PASS',
                       scope='real loopback C3; provider quota error injected in isolated Flask test process',
                       seed=2026, input='user-selected photo, LOCAL ONLY; not stored' if args.image else 'synthetic solid-color 100x100, RAM only; no dataset',
                       job_status=j['status'], c3_status=j['c3']['status'], c3_elapsed_ms=j['c3']['elapsed_ms'],
                       skin_api_status=j['skin_api']['status'], skin_api_error=j['skin_api']['error'],
                       skin_api_elapsed_ms=j['skin_api']['elapsed_ms'],
                       predictions_preserved_exact=True, routing_and_thresholds_preserved_exact=True,
                       c3_predictions=len(actual['predictions']), total_ms=round((time.perf_counter()-start)*1000, 3),
                       real_provider_requests=0, real_tasks=0, live_units_used=0,
                       not_a_live_perfect_smoke=True, production_gateway_not_modified=True)
        (ROOT/'reports/c3_perfect_skin_v1/real_c3_provider_fault.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
        print(json.dumps(receipt, indent=2))
    finally:
        jobs.close()


if __name__ == '__main__':
    main()
