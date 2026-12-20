"""Fixed LOCAL val sample(s) through the 8014 gateway in local mode. NEVER calls Skinive. No image outputs saved."""
import argparse
import hashlib
import json
import sys
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT/'reports/c3_skinive_demo_v1'
C3 = 'http://127.0.0.1:8012'
GATEWAY = 'http://127.0.0.1:8014'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path, help='Explicit user-selected local photo; never sent to Skinive')
    parser.add_argument('--seed', type=int, choices=(2026, 43, 44), default=2026)
    parser.add_argument('--samples', type=int, choices=(1, 2, 3), default=1, help='1 = gateway path check (adapter reused unchanged); 3 = all seeds')
    args = parser.parse_args()
    h = requests.get(GATEWAY+'/health', timeout=5).json()
    assert h['gateway'] and h['c3_reachable'] and not h['provider_configured'], 'Parity requires cloud disabled'
    dataset = ROOT/'datasets/skin_multicondition_v1'
    if args.image:
        selected = args.image.resolve(strict=True)
        samples = [{'id': 'user-selected', 'file_name': str(selected)}]
        seeds = (args.seed,)
    else:
        records = json.loads((dataset/'coco/val.json').read_text(encoding='utf-8'))
        samples = sorted(records['images'], key=lambda r: r['id'])[:args.samples]
        seeds = (2026, 43, 44)[:args.samples]
    rows = []
    for seed, sample in zip(seeds, samples):
        payload = (dataset/sample['file_name']).read_bytes()
        start = time.perf_counter()
        response = requests.post(C3+'/api/analyze', files={'image': ('sample.jpg', payload)}, data={'seed': seed}, timeout=240)
        assert response.status_code == 200, ('direct C3', response.status_code)
        direct = response.json()
        direct_ms = (time.perf_counter()-start)*1000
        start = time.perf_counter()
        r = requests.post(GATEWAY+'/api/skin/jobs', files={'image': ('sample.jpg', payload)},
                          data=dict(seed=seed, mode='local', provider_consent='false', request_id=uuid.uuid4().hex),
                          headers={'Origin': GATEWAY}, timeout=30)
        assert r.status_code == 202, r.status_code
        jid = r.json()['id']
        end = time.monotonic()+260
        while time.monotonic() < end:
            job = requests.get(GATEWAY+'/api/skin/jobs/'+jid, timeout=10).json()
            if job['status'] in ('success', 'partial', 'error'):
                break
            time.sleep(.1)
        assert job['c3']['status'] == 'success', job['c3'].get('error')
        assert job['skin_api']['status'] == 'skipped' and job['skin_api']['reason'] == 'local_mode'
        online = job['c3']['result']
        for key in ('seed', 'model', 'model_sha256', 'bundle_sha256', 'threshold_profile', 'thresholds',
                    'threshold_fit_images', 'threshold_held_images', 'image_size', 'selector', 'counts', 'passes'):
            assert direct[key] == online[key], key
        assert len(direct['predictions']) == len(online['predictions'])
        bd = sd = 0.
        for a, b in zip(direct['predictions'], online['predictions']):
            for key in ('class_id', 'source', 'tile_id', 'selector_index', 'label', 'threshold'):
                assert a[key] == b[key], key
            bd = max(bd, max(abs(x-y) for x, y in zip(a['bbox_xyxy'], b['bbox_xyxy'])))
            sd = max(sd, abs(a['score']-b['score']))
        assert bd <= 1e-4 and sd <= 1e-6, (bd, sd)
        rows.append(dict(seed=seed, sample_id=sample['id'], input_sha256=hashlib.sha256(payload).hexdigest(),
                         predictions=len(online['predictions']), max_box_abs=bd, max_score_abs=sd,
                         class_source_tile_order_exact=True, same_bundle_and_thresholds=True,
                         direct_http_ms=round(direct_ms, 3), gateway_http_poll_ms=round((time.perf_counter()-start)*1000, 3),
                         gateway_c3_ms=job['c3']['elapsed_ms'], c3_inference_ms=online['timing']['inference_ms'],
                         provider_status='skipped; local_mode', status='PASS'))
        print('PARITY', seed, 'PASS', len(online['predictions']), 'boxes', flush=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    result = dict(at=datetime.now(timezone(timedelta(hours=7))).isoformat(), status='PASS',
                  comparisons=len(rows), user_selected_image=bool(args.image), tolerances=dict(box_atol=1e-4, score_atol=1e-6),
                  provider_requests=0, rows=rows,
                  latency_note='Gateway-path check: C3Client reused unchanged from the 8013 gateway, whose 3-seed parity already passed; one sample/seed. Direct requests may include model initialization and existing C3 queue wait; gateway uses the warmed same seed. Not a p95 or fair model speed comparison.')
    name = 'selected_photo_parity.json' if args.image else 'local_parity.json'
    (REPORT/name).write_text(json.dumps(result, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
