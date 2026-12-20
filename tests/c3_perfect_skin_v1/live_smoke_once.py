"""One explicitly selected/authorized photo, one gateway POST, no resubmission.

Requires a successful read-only account cost check for the exact v2.1 SD SKU.
Never reads a dataset. Saves only sanitized numerical evidence, not images.
"""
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
sys.path.insert(0, str(ROOT))
from api.candidates.c3_perfect_skin_v1.provider import derivative

BASE = 'http://127.0.0.1:8013'
REPORT = ROOT/'reports/c3_perfect_skin_v1'
GUARD = ROOT/'runs/c3_perfect_skin_v1/live_submit_guard.json'


def now():
    return datetime.now(timezone(timedelta(hours=7))).isoformat()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', required=True, type=Path)
    parser.add_argument('--seed', type=int, choices=(2026, 43, 44), default=2026)
    parser.add_argument('--cloud-consent', required=True, action='store_true')
    args = parser.parse_args()
    photo = args.image.resolve(strict=True)
    if photo.is_relative_to(ROOT/'datasets'):
        raise SystemExit('Dataset is not a smoke source.')
    payload = photo.read_bytes()
    derivative(payload)  # Validate before creating any network job.
    preflight = json.loads((REPORT/'account_preflight.json').read_text(encoding='utf-8'))
    assert preflight['auth_verified'] and preflight['standard_v21_sd_cost'] == 9, 'Exact account SKU cost must be verified first'
    ledger = ROOT/'runs/c3_perfect_skin_v1/smoke_budget.json'
    budget = json.loads(ledger.read_text()) if ledger.exists() else {'attempts': 0, 'reserved_units': 0}
    assert budget['attempts'] < 3 and budget['reserved_units']+9 <= 10, 'Smoke budget exhausted'
    h = requests.get(BASE+'/health', timeout=5).json()
    assert h['gateway'] and h['c3_reachable'] and h['provider_configured'], 'Gateway must be explicitly configured'
    rid = uuid.uuid4().hex
    GUARD.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive file: any ambiguous previous submission requires inspection,
    # never automatic deletion/reset or a new request id.
    with GUARD.open('x', encoding='utf-8') as f:
        json.dump(dict(at=now(), request_id=rid, image_sha256=hashlib.sha256(payload).hexdigest(), seed=args.seed,
                       state='before_single_gateway_post'), f)
    try:
        r = requests.post(BASE+'/api/skin/jobs', files={'image': ('research.jpg', payload, 'image/jpeg')},
                          data=dict(seed=args.seed, mode='hybrid', provider_consent='true', request_id=rid),
                          headers={'Origin': BASE}, timeout=(10, 30))
        if r.status_code != 202:
            raise RuntimeError('gateway_rejected_no_resubmission')
        jid = r.json()['id']
    except Exception:
        raise SystemExit('Gateway POST not confirmed. Do not resubmit; inspect existing jobs/budget.') from None
    GUARD.write_text(json.dumps(dict(at=now(), request_id=rid, job_id=jid, seed=args.seed, state='poll_get_only')), encoding='utf-8')
    print('LIVE_JOB', jid, 'GET-only view:', BASE+'/?job='+jid, flush=True)
    end = time.monotonic()+270
    while time.monotonic() < end:
        j = requests.get(BASE+'/api/skin/jobs/'+jid, timeout=10).json()
        if j.get('status') in ('success', 'partial', 'error'):
            break
        time.sleep(.8)
    else:
        raise SystemExit('Local deadline; no retry. Cloud billing may still occur.')
    c3, skin = j['c3'], j['skin_api']
    receipt = dict(at=now(), status='LIVE_ANALYSIS_SUCCESS' if skin['status']=='success' else 'LIVE_ANALYSIS_NOT_SUCCESS',
                   seed=args.seed, job_id=jid, job_status=j['status'], view_url=BASE+'/?job='+jid,
                   image_sha256=hashlib.sha256(payload).hexdigest(),
                   c3_status=c3['status'], c3_elapsed_ms=c3['elapsed_ms'],
                   perfect_status=skin['status'], perfect_elapsed_ms=skin['elapsed_ms'],
                   perfect_error=skin.get('error'), task_creation_uncertain=skin.get('task_creation_uncertain', False),
                   metrics=[], units_actual=None, units_verification='not returned by analysis API; dashboard ledger pending',
                   units_reserved=None, parity=None, raw_images_or_masks_saved=False)
    if skin['status'] == 'success':
        result = skin['result']
        receipt['units_reserved'] = result['units_reserved']
        receipt['api_version'] = result['api_version']
        receipt['actions'] = result['actions']
        receipt['transform'] = result['transform']
        receipt['metrics'] = [{k: m.get(k) for k in ('metric_id','display_name','value','scale','score_kind','score_direction','mask_status')} for m in result['metrics']]
    if c3['status'] == 'success':
        actual = c3['result']
        direct = requests.post('http://127.0.0.1:8012/api/analyze', files={'image': ('research.jpg', payload)},
                               data={'seed': args.seed}, timeout=(10, 240))
        assert direct.status_code == 200, 'Direct C3 validation unavailable'
        expected = direct.json()
        for key in ('seed','model_sha256','bundle_sha256','threshold_profile','thresholds','selector','counts','passes'):
            assert actual[key] == expected[key], key
        assert len(actual['predictions']) == len(expected['predictions'])
        bd = sd = 0.
        for a, b in zip(actual['predictions'], expected['predictions']):
            for key in ('class_id','source','tile_id','selector_index','threshold'):
                assert a[key] == b[key], key
            bd = max(bd, max(abs(x-y) for x,y in zip(a['bbox_xyxy'],b['bbox_xyxy'])))
            sd = max(sd, abs(a['score']-b['score']))
        assert bd <= 1e-4 and sd <= 1e-6
        receipt['parity'] = dict(status='PASS', predictions=len(actual['predictions']), max_box_abs=bd, max_score_abs=sd,
                                 class_source_tile_order_exact=True, same_bundle_thresholds_routing=True)
    receipt['budget_ledger'] = json.loads(ledger.read_text()) if ledger.exists() else budget
    (REPORT/'live_smoke_receipt.json').write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding='utf-8')
    # ASCII output avoids Windows console codec failures without exposing data URLs.
    print(json.dumps(receipt, indent=2, ensure_ascii=True))


if __name__ == '__main__':
    main()
