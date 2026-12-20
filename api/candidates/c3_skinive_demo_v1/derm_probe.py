"""One-image capability probe for the Skinive Dermatology API (CLI only).

The demo UI (api/server.py /skinive) reuses Probe through derm_ui.py with its own ledger. Contract:
configs/c3_skinive_demo_v1/dermatology_contract.json (API Reference v4).

  prepare   offline: close-up image or a manually drawn region -> the exact
            JPEG that would be sent (EXIF applied, metadata stripped,
            downscale only, no upscaling/sharpening). Prints its SHA-256.
  send      validate -> predict (only if validate says isgood and budget
            allows). Needs --consent-send-to-skinive, the Dashboard CHECKS
            "made" count read just before, and --expect-sha of the reviewed
            payload. Each call is reserved in a durable ledger BEFORE it is
            sent; hard cap 2 calls (one image). Never retried automatically.
  reconcile record the Dashboard CHECKS "made" count afterwards, to learn
            whether /validate consumes a check.
  status    show ledger + result (no token, no URLs, no image).

Stored (runs/, gitignored): receipt per call, provider identifiers found in
the response (local file only), filtered error code/note, HTTP status,
filtered result fields and response key names. Never stored or printed:
token, image bytes, image/S3 URLs, raw response.
"""
import argparse
import base64
import hashlib
import io
import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode, urlsplit

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import requests
from PIL import Image

from api.candidates.c3_skinive_demo_v1.config import ENV_FILE, NAMESPACE, Config, https_origin, load_local_env
from api.candidates.c3_skinive_demo_v1.errors import SafeError
from api.candidates.c3_skinive_demo_v1.imaging import decode
from api.candidates.c3_skinive_demo_v1.provider import network
from api.candidates.c3_skinive_demo_v1.receipts import Ledger, LedgerError, safe_code, safe_note

CONTRACT_PATH = ROOT / 'configs' / NAMESPACE / 'dermatology_contract.json'
RUN_DIR = ROOT / 'runs' / NAMESPACE
CALL_CAP = 2                      # one image: validate + predict
DOCUMENTED_PATHS = {'validate': '/validate', 'predict': '/predict'}   # API Reference v4; nothing else is POSTed
MAX_SIDE, MAX_BYTES, MAX_BODY = 2048, 10_000_000, 2 * 1024 * 1024
ID_KEYS = ('id', 'check_id', 'scan_id', 'uuid', 'request_id', 'patient_id')
ID_HEADERS = ('x-request-id', 'x-correlation-id', 'request-id', 'x-amzn-requestid')
BODY_CODES = {'1': 'provider_quota_or_access_expired_1', '4': 'provider_image_load_failed_4'}
HTTP_CODES = {401: 'provider_unauthorized_401', 403: 'provider_forbidden_403', 404: 'provider_not_found_404',
              413: 'provider_image_too_large_413', 422: 'provider_invalid_image_or_request_422',
              429: 'provider_rate_limited_429'}


def utc():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


class Paths:
    def __init__(self, run_dir=RUN_DIR, prefix='derm_probe'):
        run_dir = Path(run_dir)
        self.ledger = run_dir / f'{prefix}_ledger.json'
        self.result = run_dir / f'{prefix}_result.json'
        self.payload = run_dir / f'{prefix}_payload.jpg'


def load_contract(path=CONTRACT_PATH):
    c = json.loads(Path(path).read_text(encoding='utf-8'))
    origin = https_origin(c.get('base_url') or '')
    if not origin or c.get('auth', {}).get('header') != 'Authorization':
        raise SafeError('derm_contract_invalid')
    return c


def auth_header(token):
    """Live-observed 2026-11-27: the server answers 401 with WWW-Authenticate: Basic and accepts only
    HTTP Basic with the API key as username and an empty password (the API Reference's raw header is rejected)."""
    return 'Basic ' + base64.b64encode(f'{token}:'.encode('utf-8')).decode('ascii')


def parse_crop(text):
    if not text:
        return None
    try:
        box = [int(v) for v in text.split(',')]
    except ValueError:
        raise SafeError('crop_format_x0,y0,x1,y1') from None
    if len(box) != 4:
        raise SafeError('crop_format_x0,y0,x1,y1')
    return box


def prepare_payload(data, crop=None):
    """Exact bytes to send + transform record. Deterministic for the same input."""
    im, transform = decode(data)                     # EXIF applied, RGB, metadata dropped
    if crop:
        x0, y0, x1, y1 = crop
        if not (0 <= x0 < x1 <= im.width and 0 <= y0 < y1 <= im.height):
            raise SafeError('crop_outside_image')
        im = im.crop((x0, y0, x1, y1))
    w, h = im.size
    im.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)   # downscale only
    out = io.BytesIO()
    im.save(out, 'JPEG', quality=95)
    payload = out.getvalue()
    if len(payload) > MAX_BYTES:
        raise SafeError('payload_too_large')
    transform.update(crop_xyxy_oriented=crop, crop_size=[w, h], sent_size=list(im.size), format='JPEG',
                     upscaled=False, enhanced=False)
    warnings = []
    if min(im.size) < 224:
        warnings.append('small_region_<224px_may_be_rejected_or_unreliable')
    return payload, hashlib.sha256(payload).hexdigest(), transform, warnings


def provider_ids(obj, headers):
    ids = {}
    if isinstance(obj, dict):
        for k in ID_KEYS:
            v = obj.get(k)
            if isinstance(v, (str, int)) and not isinstance(v, bool) and str(v).strip():
                ids[k] = str(v)[:128]
    for k, v in (headers or {}).items():
        if str(k).lower() in ID_HEADERS and safe_code(v):
            ids['header:' + str(k).lower()] = safe_code(v)
    return ids


def body_error(obj):
    """Undocumented envelope: {'status': bool, 'error': ...} seen on public metadata."""
    err = obj.get('error')
    if isinstance(err, dict):
        err = err.get('error_code', err.get('code'))
    if err in (None, '', False, -1, '-1') and obj.get('status') is not False:
        return None
    code = safe_code(err) if err not in (None, '', False) else 'status_false'
    note = next((v for k, v in obj.items() if k in ('message', 'detail', 'msg') and isinstance(v, str)), None)
    return BODY_CODES.get(code, 'provider_body_error'), code, safe_note(note)


def num(v, lo, hi):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if lo <= f <= hi else None


def text(v, limit):
    s = safe_note(v) if isinstance(v, str) else None
    return s if s is None else s[:limit]


def filter_validate(obj):
    raw = obj.get('isgood')
    isgood = raw if isinstance(raw, bool) else (str(raw).strip().lower() in ('true', '1', 'yes') if raw is not None else None)
    return {'isgood': isgood, 'isgood_raw_type': type(raw).__name__, 'class': safe_code(obj.get('class')),
            'prob': num(obj.get('prob'), 0, 100), 'response_keys': sorted(map(str, obj))[:40]}


def filter_predict(obj):
    def one(d):
        return {'class': text(d.get('class'), 80), 'class_raw': safe_code(d.get('class_raw')),
                'prob': num(d.get('prob'), 0, 100), 'risk_level': safe_code(d.get('risk_level') or d.get('risk'))}
    top = obj.get('topn') if isinstance(obj.get('topn'), list) else None
    out = one(obj) | {
        'risk': safe_code(obj.get('risk')), 'high_risk_prob': num(obj.get('high_risk_prob'), 0, 100),
        'short_recommendation': text(obj.get('short_recommendation'), 300),
        'description': text(obj.get('description'), 160),
        'topn': [one(d) for d in top[:5] if isinstance(d, dict)] if top is not None else None,
        'check_cx_cy_cz': [num(obj.get(k), -1e9, 1e9) for k in ('check_cx', 'check_cy', 'check_cz')],
        'check_cx_cy_cz_note': 'undocumented; not coordinates',
        'url_fields_present_not_stored': sorted(k for k, v in obj.items() if isinstance(v, str) and v.startswith('http')),
        'response_keys': sorted(map(str, obj))[:60],
        'topn_keys': sorted({str(k) for d in (top or []) if isinstance(d, dict) for k in d})[:30],
    }
    out['schema_matches_docs'] = bool(out['class_raw'] or out['class']) and out['topn'] is not None
    return out


class Probe:
    def __init__(self, token, contract, paths=None, transport=network, cap=CALL_CAP):
        self.token, self.contract, self.paths, self.transport = token, contract, paths or Paths(), transport
        self.base = https_origin(contract['base_url'])
        self.cap = cap
        self.ledger = Ledger(self.paths.ledger, hard_cap=cap)

    def url(self, route):
        r = self.contract['routes'][route]
        lang_param = r.get('language_query_param')
        u = self.base + r['path'] + ('?' + urlencode({lang_param: r.get('language', 'en')}) if lang_param else '')
        p = urlsplit(u)
        if (f'https://{p.hostname}' != self.base or r['path'] != DOCUMENTED_PATHS.get(route) or p.path != r['path']
                or r['method'] != 'POST' or p.port not in (None, 443) or p.username or p.password):
            raise SafeError('blocked_provider_url')
        return u

    def call(self, route, payload, probe_id):
        """Reserve -> send once -> persist ids/codes. Returns (obj, headers)."""
        url = self.url(route)            # validated before anything is reserved or sent
        rid = self.ledger.reserve(self.cap, f'{probe_id}:{route}', self.contract['contract_version'])
        response = None
        try:
            try:
                response = self.transport('POST', url,
                                          headers={'Authorization': auth_header(self.token), 'Accept': 'application/json'},
                                          files={'img': ('image.jpg', payload, 'image/jpeg')},
                                          timeout=(10, 90), allow_redirects=False, stream=True)
            except Exception as ex:
                # Only a connect timeout proves nothing left the machine; everything else is uncertain.
                definite = isinstance(ex, requests.exceptions.ConnectTimeout)
                self.ledger.update(rid, status='error' if definite else 'uncertain',
                                   event='connect_failed_not_sent' if definite else 'transport_error_outcome_unknown')
                raise SafeError('provider_connect_failed' if definite else 'provider_outcome_unknown_no_retry',
                                uncertain=not definite, receipt_id=rid) from None
            status, headers = response.status_code, dict(getattr(response, 'headers', {}) or {})
            body = bytearray()
            try:
                for chunk in response.iter_content(64 * 1024):
                    body.extend(chunk)
                    if len(body) > MAX_BODY:
                        raise SafeError('provider_response_too_large')
            except SafeError:
                self.ledger.update(rid, status='uncertain', event='response_too_large', http_status=status)
                raise SafeError('provider_response_too_large', uncertain=True, http_status=status, receipt_id=rid)
            except Exception:
                self.ledger.update(rid, status='uncertain', event='response_read_failed', http_status=status)
                raise SafeError('provider_outcome_unknown_no_retry', uncertain=True, http_status=status,
                                receipt_id=rid) from None
            try:
                obj = json.loads(bytes(body))
            except Exception:
                obj = None
            ids = provider_ids(obj, headers)
            if ids:      # persisted the moment it is known
                self.ledger.update(rid, scan_id=json.dumps(ids, ensure_ascii=True)[:256], event='provider_ids_received')
            if 300 <= status < 400:
                self.ledger.update(rid, status='error', event='redirect_blocked', http_status=status)
                raise SafeError('provider_redirect_blocked', http_status=status, receipt_id=rid)
            if status >= 400:
                err = body_error(obj) if isinstance(obj, dict) else None
                code, pcode, note = err or (None, None, None)
                definite = status < 500 and status != 408
                self.ledger.update(rid, status='error' if definite else 'uncertain', event=f'http_{status}',
                                   http_status=status, provider_code=pcode or str(status), provider_note=note)
                raise SafeError(code or HTTP_CODES.get(status, 'provider_http_error'), uncertain=not definite,
                                http_status=status, provider_code=pcode, provider_note=note, receipt_id=rid)
            if not isinstance(obj, dict):
                self.ledger.update(rid, status='uncertain', event='unparseable_200', http_status=status)
                raise SafeError('provider_schema_unknown', uncertain=True, http_status=status, receipt_id=rid)
            err = body_error(obj)
            if err:
                code, pcode, note = err
                self.ledger.update(rid, status='error', event='body_error', http_status=status,
                                   provider_code=pcode, provider_note=note)
                raise SafeError(code, http_status=status, provider_code=pcode, provider_note=note, receipt_id=rid)
            self.ledger.update(rid, status='success', event='response_parsed', http_status=status)
            return obj, rid
        finally:
            if response is not None:
                response.close()

    def run(self, payload, sha, transform, dashboard_before):
        probe_id = uuid.uuid4().hex[:12]
        result = {'probe_id': probe_id, 'started_utc': utc(), 'contract_version': self.contract['contract_version'],
                  'payload_sha256': sha, 'transform': transform, 'dashboard_made_before': dashboard_before,
                  'calls_sent': [], 'validate': None, 'predict': None, 'outcome': None, 'errors': []}
        self.write(result)
        for route in ('validate', 'predict'):
            try:
                self.ledger.check(self.cap)
            except LedgerError as ex:
                result['outcome'] = 'stopped_' + ex.code
                break
            try:
                obj, rid = self.call(route, payload, probe_id)
            except LedgerError as ex:
                result['outcome'] = 'stopped_' + ex.code
                break
            except SafeError as ex:
                if ex.receipt_id:
                    result['calls_sent'].append(route)
                result['errors'].append({'route': route, 'code': ex.code, 'uncertain': ex.uncertain,
                                         'http_status': ex.http_status, 'provider_code': ex.provider_code,
                                         'provider_note': ex.provider_note, 'receipt_id': ex.receipt_id})
                result['outcome'] = f'{route}_' + ('uncertain_no_retry' if ex.uncertain else 'error')
                break
            result['calls_sent'].append(route)
            result[route] = (filter_validate if route == 'validate' else filter_predict)(obj) | {'receipt_id': rid}
            self.write(result)
            if route == 'validate' and result['validate']['isgood'] is not True:
                result['outcome'] = 'validate_rejected_no_predict'
                break
        else:
            result['outcome'] = 'predict_success'
        result['finished_utc'] = utc()
        self.write(result)
        return result

    def write(self, result):
        p = self.paths.result
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + '.tmp')
        tmp.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
        tmp.replace(p)


def reconcile(paths, made_after):
    result = json.loads(paths.result.read_text(encoding='utf-8'))
    before = result.get('dashboard_made_before')
    result['dashboard_made_after'] = made_after
    result['dashboard_delta'] = None if before is None else made_after - before
    sent = result.get('calls_sent', [])
    d = result['dashboard_delta']
    result['charging_inference'] = (
        'unknown' if d is None else
        'validate_and_predict_each_counted' if sent == ['validate', 'predict'] and d == 2 else
        'only_one_of_two_calls_counted (likely predict only)' if sent == ['validate', 'predict'] and d == 1 else
        'validate_counted' if sent == ['validate'] and d == 1 else
        'validate_not_counted' if sent == ['validate'] and d == 0 else
        f'unexpected_delta_{d}_for_calls_{"+".join(sent) or "none"}; other usage may exist')
    result['reconciled_utc'] = utc()
    tmp = paths.result.with_name(paths.result.name + '.tmp')
    tmp.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    tmp.replace(paths.result)
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('prepare', 'send'):
        s = sub.add_parser(name)
        s.add_argument('--image', required=True)
        s.add_argument('--crop', help='x0,y0,x1,y1 in pixels of the EXIF-rotated image (manual region)')
    s = sub.choices['send']
    s.add_argument('--consent-send-to-skinive', action='store_true')
    s.add_argument('--dashboard-made-before', type=int, default=None,
                   help='optional: CHECKS "made" number on Dashboard > Your products, read just before sending')
    s.add_argument('--expect-sha', required=True, help='SHA-256 printed by prepare for the reviewed payload')
    s.add_argument('--env-file', default=str(ENV_FILE))
    r = sub.add_parser('reconcile')
    r.add_argument('--dashboard-made-after', type=int, required=True)
    sub.add_parser('status')
    a = ap.parse_args(argv)
    paths = Paths()
    try:
        if a.cmd in ('prepare', 'send'):
            try:
                data = Path(a.image).read_bytes()
            except OSError:
                raise SafeError('image_file_unreadable') from None
            payload, sha, transform, warnings = prepare_payload(data, parse_crop(a.crop))
        if a.cmd == 'prepare':
            paths.payload.parent.mkdir(parents=True, exist_ok=True)
            paths.payload.write_bytes(payload)
            print(json.dumps({'payload_file': str(paths.payload), 'payload_sha256': sha, 'transform': transform,
                              'warnings': warnings, 'network_requests': 0,
                              'check': 'Open the payload file: one lesion, NO face, nothing private. '
                                       'Then pass this SHA to send --expect-sha.'}, indent=2))
            return 0
        if a.cmd == 'send':
            if not a.consent_send_to_skinive:
                raise SafeError('consent_flag_missing')
            if a.expect_sha != sha:
                raise SafeError('payload_sha_mismatch_run_prepare_again')
            if a.dashboard_made_before is not None and a.dashboard_made_before < 0:
                raise SafeError('dashboard_count_invalid')
            if Path(a.env_file).exists():
                load_local_env(a.env_file)
            cfg = Config.from_env()
            if not cfg.derm_token:
                raise SafeError('SKINIVE_DERM_API_TOKEN_empty')
            result = Probe(cfg.derm_token, load_contract(), paths).run(payload, sha, transform, a.dashboard_made_before)
            print(json.dumps(result, indent=2, ensure_ascii=False))
            print('\nNext: read Dashboard CHECKS again, then run: reconcile --dashboard-made-after N')
            return 0 if result['outcome'] in ('predict_success', 'validate_rejected_no_predict') else 1
        if a.cmd == 'reconcile':
            print(json.dumps(reconcile(paths, a.dashboard_made_after), indent=2, ensure_ascii=False))
            return 0
        summary = Ledger(paths.ledger, hard_cap=CALL_CAP).summary(CALL_CAP)
        res = json.loads(paths.result.read_text(encoding='utf-8')) if paths.result.exists() else None
        print(json.dumps({'ledger': summary, 'result': res}, indent=2, ensure_ascii=False))
        return 0
    except SafeError as ex:
        print(json.dumps({'error': ex.code, 'network_requests_sent_by_this_command': 'see ledger (status)'}))
        return 2
    except LedgerError as ex:
        print(json.dumps({'error': ex.code}))
        return 2


if __name__ == '__main__':
    sys.exit(main())
