"""Read-only account preflight: GET /products and /usage with the management token.

Never sends an image, never calls the scan route, never uses the widget key,
never POST/PUT/DELETE. Prints and stores only key names plus numbers, booleans,
dates and short codes (no names, emails, URLs, tokens or raw response).
Usage:
  python api/candidates/c3_skinive_demo_v1/preflight_skinive.py [--env-file .env.c3_skinive_demo_v1]
"""
import argparse
import json
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode, urlsplit

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from api.candidates.c3_skinive_demo_v1.config import ENV_FILE, Config, load_local_env
from api.candidates.c3_skinive_demo_v1.provider import network

DATE = re.compile(r'\d{4}-\d{2}-\d{2}([T ][\d:.+Z-]*)?')
CODE = re.compile(r'[a-z0-9_]{1,32}')


def scrub(obj, depth=0):
    """Keep structure + non-identifying scalars only."""
    if depth > 5:
        return '…'
    if isinstance(obj, dict):
        return {str(k)[:48]: scrub(v, depth + 1) for k, v in list(obj.items())[:60]}
    if isinstance(obj, list):
        return [scrub(v, depth + 1) for v in obj[:20]] + (['…'] if len(obj) > 20 else [])
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, float)):
        return obj
    if isinstance(obj, str) and (DATE.fullmatch(obj) or CODE.fullmatch(obj)):
        return obj
    return '<str>'


def get(cfg, path, params, transport):
    base = cfg.contract['management_api']['base_url']
    if urlsplit(base).scheme != 'https' or path not in ('/products', '/usage'):
        raise SystemExit('blocked')
    url = base.rstrip('/') + path + ('?' + urlencode(params) if params else '')
    try:
        r = transport('GET', url, headers={'Authorization': 'Bearer ' + cfg.api_token, 'Accept': 'application/json'},
                      timeout=(10, 30), allow_redirects=False)
    except Exception:
        return {'path': path, 'outcome': 'transport_error'}
    try:
        status = r.status_code
        body = r.content[:2 * 1024 * 1024]
    finally:
        r.close()
    out = {'path': path, 'http_status': status}
    try:
        obj = json.loads(body)
        out['error_code'] = obj.get('error', {}).get('error_code') if isinstance(obj.get('error'), dict) else None
        out['data_shape'] = scrub(obj.get('data'))
    except Exception:
        out['data_shape'] = 'non_json'
    return out


def check(cfg, transport=network):
    receipt = {'at': datetime.now(timezone(timedelta(hours=7))).isoformat(timespec='seconds'),
               'mode': 'READ_ONLY_GET', 'scan_route_called': False, 'widget_key_used': False, 'images_sent': 0}
    if not cfg.api_token:
        receipt.update(outcome='NO_MANAGEMENT_TOKEN', requests=0)
        return receipt
    calls = [get(cfg, '/products', None, transport)]
    if cfg.product_id:
        end = datetime.now(timezone.utc).date()
        calls.append(get(cfg, '/usage', {'product_id': cfg.product_id, 'date_start': str(end - timedelta(days=30)),
                                         'date_end': str(end)}, transport))
    ok = all(c.get('http_status') == 200 and c.get('error_code') in (-1, None) for c in calls)
    receipt.update(outcome='READ_ONLY_CHECK_OK' if ok else 'READ_ONLY_CHECK_FAILED', requests=len(calls), calls=calls,
                   note='Products/usage visibility does not prove scan permission, remaining quota or expiry; '
                        'confirm those in the Dashboard. Usage fields are undocumented.')
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--env-file', default=str(ENV_FILE) if ENV_FILE.exists() else None)
    args = p.parse_args()
    if args.env_file:
        load_local_env(args.env_file)
    receipt = check(Config.from_env())
    out = ROOT / 'reports/c3_skinive_demo_v1/account_preflight.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(receipt, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
