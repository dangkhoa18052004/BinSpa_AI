"""Public-document Bearer/SD adapter. Account verification is a separate gate.

All HTTP is injectable. No exception/body/URL from requests escapes this module.
No session, netrc credentials, proxy inheritance, redirects or POST retries.
"""
import base64
import io
import json
import math
import re
import threading
import time
import warnings
from email.utils import parsedate_to_datetime
from urllib.parse import quote, urlsplit

import requests
from PIL import Image, ImageOps
from urllib3.util import Timeout

API = 'https://yce-api-01.makeupar.com/s2s/v2.0'
TASK_API = 'https://yce-api-01.makeupar.com/s2s/v2.1'
ACTIONS = ('pore', 'oiliness')
MAX_BYTES = 15 * 1024 * 1024
NAMES = {'pore': 'Lỗ chân lông', 'oiliness': 'Dầu trên da'}
ENGINE_CODES = frozenset({'error_exceed_max_image_size','exceed_max_filesize','invalid_parameter',
    'error_download_image','error_download_mask','error_decode_image','error_decode_mask',
    'error_nsfw_content_detected','error_no_face','error_pose','error_face_parsing','error_inference',
    'exceed_nsfw_retry_limits','error_upload','unknown_internal_error','error_src_face_out_of_bound'})


def engine_code(value):
    """Retain bounded provider codes even if the reference enum lags runtime."""
    if isinstance(value,str) and (value in ENGINE_CODES or re.fullmatch(r'error_[a-z0-9_]{1,64}', value)):
        return value
    return None


class SafeError(Exception):
    def __init__(self, code, task_known=False, uncertain=False, provider_code=None):
        self.code, self.task_known, self.uncertain = code, task_known, uncertain
        self.provider_code = engine_code(provider_code)
        self.task_id = None  # RAM only; never included in public result/logs.
        super().__init__(code)


def decode(data):
    if not data or len(data) > MAX_BYTES:
        raise SafeError('invalid_image_size')
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as im:
                if im.format not in ('JPEG', 'PNG', 'WEBP', 'MPO') or im.width * im.height > 40_000_000:
                    raise SafeError('unsupported_image')
                original = [im.width, im.height]
                orientation = im.getexif().get(274, 1)
                rgb = ImageOps.exif_transpose(im).convert('RGB')
                rgb.load()
                return rgb, {'original_size': original, 'exif_orientation': orientation,
                             'oriented_size': list(rgb.size), 'metadata_removed': True}
    except SafeError:
        raise
    except Exception:
        raise SafeError('invalid_image') from None


def derivative(data):
    im, transform = decode(data)
    ow, oh = im.size
    im.thumbnail((2560, 2560), Image.Resampling.LANCZOS)
    # No upscaling or synthesized detail just to pass a provider quality gate.
    if min(im.size) < 480:
        raise SafeError('provider_image_too_small')
    out = io.BytesIO()
    im.save(out, 'JPEG', quality=95)
    payload = out.getvalue()
    if len(payload) >= 10_000_000:
        raise SafeError('provider_image_too_large')
    transform.update(provider_size=list(im.size), scale_xy=[im.width / ow, im.height / oh],
                     format='JPEG', coordinate_system='provider masks unverified; display separately')
    return payload, transform


def network(method, url, **kwargs):
    with requests.Session() as session:
        session.trust_env = False
        return session.request(method, url, **kwargs)


class Budget:
    """Durable reservation before paid POST, including uncertain failures/restarts.

    Only counts/units are persisted, never jobs, images, task IDs or URLs.
    One gateway process is supported (exclusive localhost bind at launch).
    """
    def __init__(self, path):
        self.path, self.lock = path, threading.Lock()

    def check(self, units):
        """Fail before metadata/upload when the reserved budget is exhausted."""
        with self.lock:
            try:
                state = json.loads(self.path.read_text()) if self.path.exists() else {'attempts':0,'reserved_units':0}
                if state['attempts'] >= 3 or state['reserved_units']+units > 10:
                    raise SafeError('smoke_budget_exhausted')
            except SafeError:
                raise
            except Exception:
                raise SafeError('budget_ledger_unavailable') from None

    def reserve(self, units):
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            try:
                state = json.loads(self.path.read_text()) if self.path.exists() else {'attempts': 0, 'reserved_units': 0}
                if state['attempts'] >= 3 or state['reserved_units'] + units > 10:
                    raise SafeError('smoke_budget_exhausted')
                state['attempts'] += 1
                state['reserved_units'] += units
                temp = self.path.with_suffix('.tmp')
                temp.write_text(json.dumps(state), encoding='utf-8')
                temp.replace(self.path)
            except SafeError:
                raise
            except Exception:
                raise SafeError('budget_ledger_unavailable') from None


class PerfectClient:
    def __init__(self, config, transport=network, clock=time.monotonic, sleep=time.sleep):
        self.cfg, self.transport, self.clock, self.sleep = config, transport, clock, sleep
        self.budget = Budget(config.ledger)

    def validate_url(self, url, api=False):
        try:
            u = urlsplit(url)
            hosts = ('yce-api-01.makeupar.com',) if api else self.cfg.storage_hosts
            if u.scheme != 'https' or u.hostname not in hosts or u.port not in (None, 443) or u.username or u.password or u.fragment:
                raise ValueError()
            if api and (u.query or not (u.path == '/s2s/v2.0/file'
                    or u.path == '/s2s/v2.0/credit/feature-cost'
                    or u.path == '/s2s/v2.1/task/skin-analysis'
                    or u.path.startswith('/s2s/v2.1/task/skin-analysis/'))):
                raise ValueError()
            if not api and u.hostname == 's3-us-west-2.amazonaws.com' and not u.path.startswith('/yce-us/'):
                raise ValueError()
        except Exception:
            raise SafeError('blocked_provider_url') from None

    def request(self, method, url, end, api=False, limit=2*1024*1024, **kwargs):
        self.validate_url(url, api)
        remaining = end - self.clock()
        if remaining <= 0:
            raise SafeError('provider_deadline')
        headers = dict(kwargs.pop('headers', {}))
        if api:
            headers['Authorization'] = 'Bearer ' + self.cfg.key
        response = None
        try:
            response = self.transport(method, url, headers=headers, timeout=Timeout(total=remaining, connect=min(10, remaining), read=min(30, remaining)),
                                      allow_redirects=False, stream=True, **kwargs)
            status = response.status_code
            # Redirects are rejected rather than trusting Location; no token leakage.
            if 300 <= status < 400:
                raise SafeError('provider_redirect_blocked')
            if status >= 400:
                code = {401: 'provider_auth_401', 403: 'provider_permission_403', 429: 'provider_quota_429'}.get(status, 'provider_http_error')
                err = SafeError(code)
                err.retry_after = self.retry_after(response.headers.get('Retry-After'))
                err.retryable = status == 429 or status >= 500
                raise err
            body = bytearray()
            for chunk in response.iter_content(64 * 1024):
                if self.clock() >= end:
                    raise SafeError('provider_deadline')
                body.extend(chunk)
                if len(body) > limit:
                    raise SafeError('provider_response_too_large')
            return bytes(body)
        except SafeError:
            raise
        except Exception:
            raise SafeError('provider_transport_error') from None
        finally:
            if response is not None:
                response.close()

    @staticmethod
    def retry_after(value):
        try:
            return max(0, float(value))
        except (ValueError, TypeError):
            try:
                return max(0, parsedate_to_datetime(value).timestamp() - time.time())
            except Exception:
                return 0

    def json_request(self, method, path, end, **kwargs):
        base = API if path == '/file' else TASK_API
        raw = self.request(method, base + path, end, api=True, **kwargs)
        try:
            obj = json.loads(raw)
            if not isinstance(obj, dict) or not isinstance(obj.get('data'), dict):
                raise ValueError()
            return obj['data']
        except Exception:
            raise SafeError('provider_schema_unknown') from None

    def analyze(self, data):
        if not self.cfg.ready:
            raise SafeError('provider_not_configured')
        self.budget.check(self.cfg.units_per_task)
        end = self.clock() + self.cfg.deadline
        payload, transform = derivative(data)
        task = None
        try:
            info = self.json_request('POST', '/file', end, json={'files': [{
                'content_type': 'image/jpeg', 'file_name': 'research.jpg', 'file_size': len(payload)}]})['files'][0]
            upload = info['requests'][0]
            if upload['method'] != 'PUT' or not isinstance(info['file_id'], str):
                raise SafeError('provider_schema_unknown')
            # Only content headers may be forwarded from provider metadata.
            self.request('PUT', upload['url'], end, data=payload,
                         headers={'Content-Type': 'image/jpeg', 'Content-Length': str(len(payload))})
            self.budget.reserve(self.cfg.units_per_task)
            # Exactly one attempt. Even malformed/timeout response may have billed.
            try:
                created = self.json_request('POST', '/task/skin-analysis', end, json={
                    'src_file_id': info['file_id'], 'dst_actions': list(ACTIONS),
                    'miniserver_args': {'enable_mask_overlay': False}, 'format': 'json'})
                task = created['task_id']
                if not isinstance(task, str) or not task or len(task) > 512:
                    raise ValueError()
            except SafeError as ex:
                # Definite HTTP rejections remain distinguishable. They are
                # still conservatively reserved and are never automatically retried.
                if ex.code in ('provider_auth_401', 'provider_permission_403', 'provider_quota_429'):
                    raise
                raise SafeError('task_create_unconfirmed_no_retry', uncertain=True) from None
            except Exception:
                raise SafeError('task_create_unconfirmed_no_retry', uncertain=True) from None
            delay = 1.0
            for _ in range(self.cfg.max_polls):
                try:
                    result = self.json_request('GET', '/task/skin-analysis/' + quote(task, safe=''), end)
                except SafeError as ex:
                    if not (getattr(ex, 'retryable', False) or ex.code == 'provider_transport_error'):
                        raise
                    self.wait(max(delay, getattr(ex, 'retry_after', 0)), end)
                    delay = min(delay * 1.5, 8)
                    continue
                status = result.get('task_status')
                if status == 'success':
                    metrics = self.results(result.get('results'), end)
                    return {'metrics': metrics, 'transform': transform, 'actions': list(ACTIONS),
                            'mode': 'SD', 'api_version': '2.1',
                            'units_actual': None, 'units_reserved': self.cfg.units_per_task,
                            'task_created': True, 'mask_alignment': 'unverified; separate display only'}
                if status == 'error':
                    raise SafeError('provider_image_or_task_rejected', task_known=True, provider_code=result.get('error'))
                if status not in ('running', 'queued', 'pending'):
                    raise SafeError('provider_schema_unknown', task_known=True)
                self.wait(delay, end)
                delay = min(delay * 1.5, 8)
            raise SafeError('provider_poll_limit', task_known=True)
        except SafeError as ex:
            if task:
                ex.task_known = True
                ex.task_id = task
            raise
        except Exception:
            raise SafeError('provider_schema_unknown') from None

    def wait(self, delay, end):
        if delay >= end - self.clock():
            raise SafeError('provider_deadline', task_known=True)
        self.sleep(delay)

    def read_status(self, task_id):
        """Diagnostics GET for an already known task. No upload/POST/retry."""
        if not self.cfg.key or self.cfg.auth_mode != 'bearer':
            raise SafeError('provider_not_configured')
        if not isinstance(task_id, str) or not task_id or len(task_id) > 512:
            raise SafeError('provider_task_unknown')
        result = self.json_request('GET', '/task/skin-analysis/'+quote(task_id, safe=''), self.clock()+30)
        status, code = result.get('task_status'), result.get('error')
        if status not in ('running','success','error','queued','pending'):
            raise SafeError('provider_schema_unknown')
        return dict(task_status=status, provider_code=engine_code(code))

    def mask(self, raw):
        try:
            with Image.open(io.BytesIO(raw)) as im:
                if im.format not in ('PNG', 'JPEG') or im.width * im.height > 8_000_000:
                    raise ValueError()
                clean = im.convert('RGBA')
                out = io.BytesIO()
                clean.save(out, 'PNG')
                if out.tell() > 8 * 1024 * 1024:
                    raise ValueError()
                return 'data:image/png;base64,' + base64.b64encode(out.getvalue()).decode('ascii')
        except Exception:
            raise SafeError('provider_mask_invalid') from None

    def results(self, obj, end):
        if not isinstance(obj, dict):
            raise SafeError('provider_schema_unknown')
        rows = obj.get('output')
        if not isinstance(rows, list) or len(rows) > 32:
            raise SafeError('provider_schema_unknown')
        selected = {}
        for row in rows:
            if isinstance(row, dict) and row.get('type') in ACTIONS:
                if row['type'] in selected:
                    raise SafeError('provider_schema_unknown')
                selected[row['type']] = row
        metrics = []
        for name in ACTIONS:
            row = selected.get(name, {})
            value = row.get('raw_score')
            valid = type(value) in (int, float) and math.isfinite(value) and 1 <= value <= 100
            metric = dict(metric_id=name, display_name=NAMES[name], value=value if valid else None,
                          score_kind='raw_score', scale=[1, 100], score_direction='higher_is_better' if valid else 'unknown',
                          mask=None, mask_status='absent')
            urls = row.get('mask_urls', [])
            if isinstance(urls, list) and urls:
                try:
                    metric['mask'] = self.mask(self.request('GET', urls[0], end, limit=8*1024*1024))
                    metric['mask_status'] = 'separate_unverified_coordinates'
                except SafeError:
                    metric['mask_status'] = 'unavailable'
            metrics.append(metric)
        if not selected or not any(m['value'] is not None for m in metrics):
            raise SafeError('provider_metrics_missing')
        return metrics

    # ZIP is deliberately unsupported in MVP: format=json only. Never extract
    # provider ZIPs or follow an undocumented result URL to guess the schema.
