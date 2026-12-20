"""Skinive Face Scanner adapter driven ONLY by the reviewed contract file.

Documented (Skinive admin-panel docs, widget-integration/api-reference):
* scan:  POST SCANNER_BASE_URL/api/widget/scan?key=WIDGET_KEY, multipart
         field `image` (+ optional `language`); synchronous; response returns
         scan_id, analysis and recommendations directly.
* management (Bearer access token, read-only here):
         GET {client}/client/v0/face_scanner/history/SCAN_UUID?product_id=ID
SCANNER_BASE_URL is a placeholder in the docs, so the scanner host lives in
the contract file and is filled only after the account owner confirms it from
their own generated widget link. Nothing here guesses a host or a route.

Guarantees (tested offline with an injected transport, sockets blocked):
* the scan POST is sent at most once, after a durable reservation, never
  retried automatically; timeout/5xx/unparseable => receipt 'uncertain';
* the provider scan_id is persisted the moment it is received;
* re-reading after restart is GET-only via the documented history route;
* fixed HTTPS hosts, no redirects/proxy/netrc, bounded response size;
* no raw response, URL (it carries the widget key), image or key escapes.
"""
import json
import math
import time
from urllib.parse import quote, urlencode, urlsplit

import requests
from urllib3.util import Timeout

from .config import https_origin
from .errors import SafeError
from .imaging import derivative
from .receipts import Ledger, LedgerError, safe_code, safe_note

# Documented scan failures (widget-integration > Failures). Definite: no scan saved.
SCAN_HTTP = {401: 'provider_widget_key_invalid_401', 402: 'provider_subscription_blocked_402',
             503: 'provider_quota_service_503'}
OTHER_HTTP = {400: 'provider_bad_request_400', 403: 'provider_permission_403', 404: 'provider_not_found_404',
              413: 'provider_image_too_large_413', 422: 'provider_image_rejected_422', 429: 'provider_rate_limited_429'}
MAX_CONCERNS = 23            # documented vocabulary size
PRIVATE_FIELDS = {'sex', 'sex_label', 'age', 'estimated_age'}   # biometric estimates are never shown/stored


def network(method, url, **kwargs):
    with requests.Session() as session:
        session.trust_env = False
        return session.request(method, url, **kwargs)


def find_concerns(obj, depth=0):
    """Collect objects with the documented shape {concern, label, confidence}."""
    found = []
    if depth > 4:
        return found
    if isinstance(obj, dict):
        if isinstance(obj.get('concern'), str):
            found.append(obj)
        else:
            for k, v in obj.items():
                if k not in ('recommendations',):
                    found.extend(find_concerns(v, depth + 1))
    elif isinstance(obj, list):
        for v in obj[:64]:
            found.extend(find_concerns(v, depth + 1))
    return found


def find_key(obj, key, depth=0):
    if depth > 4:
        return None
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for k, v in obj.items():
            if k != 'recommendations':
                r = find_key(v, key, depth + 1)
                if r is not None:
                    return r
    return None


def key_shape(obj):
    """Names only (never values) of top-level/analysis keys, for the capability matrix."""
    if not isinstance(obj, dict):
        return []
    names = [safe_code(k) for k in list(obj)[:40]]
    analysis = obj.get('analysis')
    if isinstance(analysis, dict):
        names += ['analysis.' + (safe_code(k) or '?') for k in list(analysis)[:40]]
    return [n for n in names if n]


class SkiniveClient:
    def __init__(self, cfg, transport=network, clock=time.monotonic):
        self.cfg, self.transport, self.clock = cfg, transport, clock
        self.ledger = Ledger(cfg.ledger)

    # -- contract -------------------------------------------------------------
    @property
    def api(self):
        return self.cfg.scan_api

    @property
    def mgmt(self):
        m = self.cfg.contract.get('management_api')
        return m if isinstance(m, dict) else {}

    @property
    def version(self):
        return self.cfg.contract.get('contract_version')

    def scan_url(self):
        origin = https_origin(self.api.get('base_url') or '')
        path = (self.api.get('create') or {}).get('path')
        param = (self.api.get('create') or {}).get('auth_query_param')
        if not origin or path != '/api/widget/scan' or param != 'key' or not self.cfg.widget_key:
            raise SafeError('provider_not_configured')
        return f'{origin}{path}?{urlencode({param: self.cfg.widget_key})}'

    def history_url(self, scan_id):
        base = self.mgmt.get('base_url') or ''
        template = self.mgmt.get('history_path_template') or ''
        if (not base.startswith('https://') or template != '/history/{scan_id}' or not self.cfg.api_token
                or not self.cfg.product_id):
            raise SafeError('provider_history_not_configured')
        return f"{base.rstrip('/')}/history/{quote(scan_id, safe='')}?{urlencode({'product_id': self.cfg.product_id})}"

    def validate(self, url, kind):
        try:
            u = urlsplit(url)
            if u.scheme != 'https' or u.port not in (None, 443) or u.username or u.password or u.fragment:
                raise ValueError
            if kind == 'scan':
                origin = https_origin(self.api.get('base_url') or '')
                if f'https://{u.hostname}' != origin or u.path != '/api/widget/scan' or not u.query.startswith('key='):
                    raise ValueError
            else:
                base = urlsplit(self.mgmt.get('base_url') or '')
                if u.hostname != base.hostname or not u.path.startswith(base.path.rstrip('/') + '/history/'):
                    raise ValueError
        except Exception:
            raise SafeError('blocked_provider_url') from None

    # -- transport ----------------------------------------------------------------
    def request(self, method, url, kind, end, **kwargs):
        self.validate(url, kind)
        remaining = end - self.clock()
        if remaining <= 0:
            raise SafeError('provider_deadline')
        headers = {'Accept': 'application/json'}
        if kind == 'history':
            headers['Authorization'] = 'Bearer ' + self.cfg.api_token
        response = None
        try:
            response = self.transport(method, url, headers=headers,
                                      timeout=Timeout(total=remaining, connect=min(10, remaining), read=min(90, remaining)),
                                      allow_redirects=False, stream=True, **kwargs)
            status = response.status_code
            body = bytearray()
            for chunk in response.iter_content(64 * 1024):
                body.extend(chunk)
                if len(body) > 2 * 1024 * 1024:
                    raise SafeError('provider_response_too_large', http_status=status)
            if 300 <= status < 400:
                raise SafeError('provider_redirect_blocked', http_status=status)
            if status >= 400:
                code, note = self.diagnostics(body)
                table = SCAN_HTTP if kind == 'scan' else {}
                raise SafeError(table.get(status) or OTHER_HTTP.get(status, 'provider_http_error'),
                                http_status=status, provider_code=code, provider_note=note)
            try:
                obj = json.loads(bytes(body))
            except Exception:
                raise SafeError('provider_schema_unknown', http_status=status) from None
            if not isinstance(obj, dict):
                raise SafeError('provider_schema_unknown', http_status=status)
            return obj
        except SafeError:
            raise
        except Exception:
            # requests exceptions embed the URL (which carries the widget key): drop them.
            raise SafeError('provider_transport_error') from None
        finally:
            if response is not None:
                response.close()

    @staticmethod
    def diagnostics(body):
        """Bounded, filtered error info; error format is undocumented, so keep it generic."""
        try:
            obj = json.loads(bytes(body))
        except Exception:
            return None, None
        if not isinstance(obj, dict):
            return None, None
        code = obj.get('error')
        if isinstance(code, dict):                       # documented client envelope
            code = code.get('error_code')
        note = next((v for k, v in obj.items() if isinstance(v, str) and k in ('detail', 'message', 'error')), None)
        return safe_code(code), safe_note(note)

    # -- scan (exactly once) ------------------------------------------------------
    def analyze(self, data, job_id=None):
        if not self.cfg.ready:
            raise SafeError(self.cfg.not_ready_reason)
        try:
            self.ledger.check(self.cfg.scan_cap)
        except LedgerError as ex:
            raise SafeError(ex.code) from None
        payload, content_type, transform = derivative(data, self.api.get('image'))
        create = self.api.get('create') or {}
        if create.get('content') != 'multipart' or create.get('image_field') != 'image':
            raise SafeError('provider_contract_incomplete')
        url = self.scan_url()
        fields = {'language': str(create['language'])} if create.get('language') else {}
        end = self.clock() + self.cfg.deadline
        try:
            rid = self.ledger.reserve(self.cfg.scan_cap, job_id, self.version, self.api.get('usage_per_scan', 1))
        except LedgerError as ex:
            raise SafeError(ex.code) from None
        try:
            created = self.request('POST', url, 'scan', end, data=fields,
                                   files={'image': ('research.' + content_type.split('/')[1], payload, content_type)})
        except SafeError as ex:
            definite = ex.http_status is not None and 400 <= ex.http_status < 500 and ex.http_status != 408 \
                or ex.http_status == 503    # documented: quota service down => scan blocked
            self.ledger.update(rid, status='error' if definite else 'uncertain',
                               event=('scan_rejected ' if definite else 'scan_unconfirmed_no_retry ') + ex.code,
                               provider_code=ex.provider_code, provider_note=ex.provider_note, http_status=ex.http_status)
            if definite:
                ex.receipt_id = rid
                raise
            raise SafeError('scan_create_unconfirmed_no_retry', uncertain=True, http_status=ex.http_status,
                            receipt_id=rid) from None
        scan_id = created.get('scan_id')
        if isinstance(scan_id, (str, int)) and not isinstance(scan_id, bool) and 0 < len(str(scan_id)) <= 256:
            scan_id = str(scan_id)
            self.ledger.update(rid, status='created', event='scan_id_received', scan_id=scan_id, http_status=200)
        else:
            scan_id = None
            self.ledger.update(rid, status='uncertain', event='no_scan_id_in_response', http_status=200)
        try:
            result = self.parse(created)
        except SafeError as ex:
            self.ledger.update(rid, status='error' if scan_id else 'uncertain', event='parse ' + ex.code)
            ex.receipt_id, ex.scan_known = rid, scan_id is not None
            raise
        if scan_id:
            self.ledger.update(rid, status='success', event='result_parsed')
        result.update(transform=transform, receipt_id=rid, scan_known=scan_id is not None,
                      usage_estimated=self.api.get('usage_per_scan', 1), usage_actual=None,
                      contract_version=self.version)
        return result

    # -- re-read (GET only, management history) -------------------------------------
    def read_scan(self, receipt_id):
        try:
            row = self.ledger.get(receipt_id)
        except LedgerError as ex:
            raise SafeError(ex.code) from None
        if not row or not row.get('provider_scan_id'):
            raise SafeError('provider_scan_unknown')
        obj = self.request('GET', self.history_url(row['provider_scan_id']), 'history', self.clock() + 30)
        err = obj.get('error')
        if isinstance(err, dict) and err.get('error_code') not in (-1, None):
            raise SafeError('provider_history_error', provider_code=err.get('error_code'))
        data = obj.get('data') if isinstance(obj.get('data'), dict) else obj
        concerns = find_concerns(data)
        self.ledger.update(receipt_id, event='history_reread')
        return {'receipt_id': receipt_id, 'reread': True, 'linked_to_current_image': False,
                'history_fields_documented': False, 'field_names': key_shape(data),
                'metrics': [self.metric(c) for c in concerns[:MAX_CONCERNS]] if concerns else [],
                'note': 'History is minimized by Skinive (no images/raw assessments); fields are undocumented.'}

    # -- parse ------------------------------------------------------------------------
    @staticmethod
    def metric(c):
        value = c.get('confidence')
        ok = type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1
        label = c.get('label')
        return dict(provider_field=safe_code(c.get('concern').replace(' ', '_')) if isinstance(c.get('concern'), str) else None,
                    concern=safe_note(c.get('concern')), label=safe_note(label) if isinstance(label, str) else None,
                    value=value if ok else None,
                    value_status='ok' if ok else 'missing' if value is None else 'out_of_documented_scale',
                    score_kind='confidence', scale=[0, 1],
                    meaning='model estimate that the concern is visible (documented); not severity, not lesion count',
                    output_type='whole_image_label', c3_comparable=False)

    def parse(self, obj):
        analysis = obj.get('analysis')
        if not isinstance(analysis, dict):
            # Documented: scan responses "return scan_id, analysis and recommendations directly".
            raise SafeError('provider_schema_unknown')
        concerns = [c for c in find_concerns(analysis) if safe_note(c.get('concern'))]
        if len(concerns) > MAX_CONCERNS:
            raise SafeError('provider_schema_unknown')
        texture = find_key(analysis, 'skin_texture_type')
        types = find_key(analysis, 'detected_skin_types')
        overall = find_key(analysis, 'overall_assessment')
        recs = obj.get('recommendations')
        result = {
            'metrics': [self.metric(c) for c in concerns],
            'skin_texture_type': safe_note(texture) if isinstance(texture, str) else None,
            'detected_skin_types': [safe_note(t) for t in types if isinstance(t, str)][:10] if isinstance(types, list) else None,
            'overall_assessment': (overall[:600] if isinstance(overall, str) else None),
            'recommendations_count': (len(recs) if isinstance(recs, list) else sum(len(v) for v in recs.values() if isinstance(v, list))
                                      if isinstance(recs, dict) else None),
            'response_field_names': [n for n in key_shape(obj) if n.split('.')[-1] not in PRIVATE_FIELDS],
            'scope_note': 'Skinive concerns are whole-image labels with confidence; no boxes/masks. '
                          'Not mapped to C3 classes.',
        }
        # Zero concerns is a documented possibility ("fewer may be returned"); it is
        # reported as "no concern returned", never as clear skin or a 0 score.
        result['no_concern_returned'] = not concerns
        return result
