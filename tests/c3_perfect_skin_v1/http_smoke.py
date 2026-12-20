"""Actual localhost HTTP, synthetic image only, no Perfect calls or GPU override."""
import io
import json
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
import requests
from PIL import Image
import time

ROOT = Path(__file__).resolve().parents[2]
BASE = 'http://127.0.0.1:8013'


def main():
    health = requests.get(BASE+'/health', timeout=5).json()
    assert health['gateway'] and not health['provider_configured']
    for path, content_type in (('/', 'text/html'), ('/app.js', 'javascript'), ('/style.css', 'text/css')):
        r = requests.get(BASE+path, timeout=5)
        assert r.status_code == 200 and content_type in r.headers['Content-Type']
        assert 'no-store' in r.headers['Cache-Control']
    r = requests.post(BASE+'/api/skin/jobs', headers={'Origin': 'https://invalid.example'}, timeout=5)
    assert r.status_code == 403
    out = io.BytesIO()
    Image.new('RGB', (100, 100), (70, 80, 90)).save(out, 'PNG')
    fields = dict(seed='2026', mode='local', provider_consent='false', request_id=uuid.uuid4().hex)
    start = time.perf_counter()
    r = requests.post(BASE+'/api/skin/jobs', files={'image': ('synthetic.png', out.getvalue())},
                      data=fields, headers={'Origin': BASE}, timeout=10)
    assert r.status_code == 202
    jid = r.json()['id']
    end = time.monotonic()+250
    while time.monotonic() < end:
        job = requests.get(BASE+'/api/skin/jobs/'+jid, timeout=5).json()
        if job['status'] in ('success', 'partial', 'error'):
            break
        time.sleep(.05)
    assert job['skin_api']['status'] == 'skipped' and job['skin_api']['reason'] == 'local_mode'
    # A GPU-busy C3 error proves failure delivery, not inference parity.
    assert job['c3']['status'] in ('success', 'error')
    repeat = requests.post(BASE+'/api/skin/jobs', files={'image': ('synthetic.png', out.getvalue())},
                           data=fields, headers={'Origin': BASE}, timeout=10)
    assert repeat.json()['id'] == jid and repeat.json()['duplicate']
    receipt = dict(at=datetime.now(timezone(timedelta(hours=7))).isoformat(), gateway_http_status='PASS',
                   health=health, origin_reject=403, static_assets='PASS', dedup='PASS', provider_requests=0,
                   image='synthetic solid color 100x100; not stored', c3_status=job['c3']['status'],
                   c3_error=job['c3'].get('error'), job_status=job['status'],
                   elapsed_ms=round((time.perf_counter()-start)*1000, 3),
                   proves_inference_parity=False)
    (ROOT/'reports/c3_perfect_skin_v1/http_smoke.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
