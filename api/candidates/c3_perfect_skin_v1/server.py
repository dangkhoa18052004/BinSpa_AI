"""C3 + Perfect research gateway; localhost only, no model loading."""
import argparse
import atexit
import io
import json
import re
import sys
from pathlib import Path
from urllib.parse import urlsplit

import requests
from flask import Flask, Request, jsonify, request, send_from_directory

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from api.candidates.c3_perfect_skin_v1.config import Config, load_local_env
from api.candidates.c3_perfect_skin_v1.jobs import JobStore
from api.candidates.c3_perfect_skin_v1.provider import MAX_BYTES, PerfectClient, SafeError, decode


class C3Client:
    def __init__(self, cfg):
        self.cfg = cfg

    def health(self):
        try:
            with requests.Session() as s:
                s.trust_env = False
                with s.get(self.cfg.c3_url + '/health', timeout=(1, 2), allow_redirects=False) as r:
                    return r.status_code == 200 and r.json().get('service') == 'C3 S1T1 localhost'
        except Exception:
            return False

    def analyze(self, data, seed):
        try:
            with requests.Session() as s:
                s.trust_env = False
                with s.post(self.cfg.c3_url + '/api/analyze', files={'image': ('image.bin', data, 'application/octet-stream')},
                            data={'seed': str(seed)}, timeout=(10, 240), allow_redirects=False, stream=True) as r:
                    body = bytearray()
                    for chunk in r.iter_content(65536):
                        body.extend(chunk)
                        if len(body) > (8 * 1024 * 1024 if r.status_code == 200 else 64 * 1024):
                            raise SafeError('c3_response_too_large')
                    if r.status_code != 200:
                        # Translate only known fixed messages; never forward raw
                        # upstream HTML, traceback, paths or arbitrary error text.
                        if r.status_code == 503:
                            try:
                                failure = json.loads(body)
                            except (ValueError, TypeError):
                                failure = {}
                            gpu_messages = {
                                'GPU đang được một tiến trình tính toán khác sử dụng. Hãy thử lại khi job đó kết thúc.',
                                'Một demo C3 khác đang giữ GPU. Dùng phiên đang chạy hoặc dừng phiên đó trước.',
                                'GPU đang được một pipeline nghiên cứu khác sử dụng.',
                                'GPU vừa được phiên demo khác giữ.',
                            }
                            if isinstance(failure, dict) and failure.get('status') == 'technical_error' and failure.get('message') in gpu_messages:
                                raise SafeError('c3_gpu_busy')
                            raise SafeError('c3_inference_error')
                        raise SafeError('c3_unavailable')
                    result = json.loads(body)
                    if result.get('seed') != seed or not result.get('research_only') or result.get('threshold_profile') != 'FULL_VAL40_T1_NEW_IMAGE_RESEARCH':
                        raise SafeError('c3_contract_mismatch')
                    return result
        except SafeError:
            raise
        except Exception:
            raise SafeError('c3_unavailable') from None


def create_app(cfg=None, c3=None, provider=None):
    cfg = cfg or Config.from_env()
    c3 = c3 or C3Client(cfg)
    provider = provider or PerfectClient(cfg)
    app = Flask(__name__, static_folder=None)
    class RAMRequest(Request):
        # Werkzeug otherwise spools multipart images >500 KB to a temp file.
        def _get_file_stream(self, total_content_length, content_type, filename=None, content_length=None):
            return io.BytesIO()
    app.request_class = RAMRequest
    app.json.ensure_ascii = False
    app.config['MAX_CONTENT_LENGTH'] = MAX_BYTES + 128 * 1024
    jobs = JobStore(cfg, c3.analyze, provider)
    app.extensions['skin_jobs'] = jobs
    atexit.register(jobs.close)

    @app.before_request
    def origin_guard():
        # Explicit host check prevents DNS rebinding; no wildcard CORS.
        expected = {f'127.0.0.1:{cfg.port}', f'localhost:{cfg.port}'}
        if request.host not in expected:
            return jsonify(error='invalid_host'), 403
        if request.method not in ('GET', 'HEAD', 'OPTIONS'):
            origin = request.headers.get('Origin')
            allowed = {f'http://{h}' for h in expected}
            if origin not in allowed or request.headers.get('Sec-Fetch-Site') == 'cross-site':
                return jsonify(error='origin_required'), 403

    @app.after_request
    def privacy(response):
        response.headers['Cache-Control'] = 'no-store'
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['Referrer-Policy'] = 'no-referrer'
        response.headers['Content-Security-Policy'] = "default-src 'self'; img-src 'self' data: blob:; style-src 'self'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
        return response

    @app.get('/')
    def index():
        return send_from_directory(Path(__file__).parent, 'index.html')

    @app.get('/app.js')
    def js():
        return send_from_directory(Path(__file__).parent, 'app.js')

    @app.get('/style.css')
    def css():
        return send_from_directory(Path(__file__).parent, 'style.css')

    @app.get('/health')
    def health():
        return jsonify(gateway=True, c3_reachable=c3.health(), provider_configured=cfg.ready)

    @app.errorhandler(413)
    def too_large(ex):
        return jsonify(error='image_over_15_MiB', research_only=True), 413

    @app.post('/api/skin/jobs')
    def submit():
        try:
            if set(request.form) - {'seed', 'mode', 'provider_consent', 'request_id'}:
                raise SafeError('unknown_field')
            seed = int(request.form.get('seed', '2026'))
            mode = request.form.get('mode', 'local')
            consent = request.form.get('provider_consent', 'false') == 'true'
            rid = request.form.get('request_id', '')
            if seed not in (2026, 43, 44) or mode not in ('local', 'hybrid'):
                raise SafeError('invalid_seed_or_mode')
            if not re.fullmatch(r'[A-Za-z0-9_-]{8,128}', rid):
                raise SafeError('request_id_required')
            upload = request.files.get('image')
            if upload is None:
                raise SafeError('image_required')
            data = upload.read(MAX_BYTES + 1)
            decode(data)  # Structural validation only, no blur/face gate.
            jid, duplicate = jobs.submit(data, seed, mode, consent, rid)
            return jsonify(id=jid, duplicate=duplicate, research_only=True), 202
        except (ValueError, TypeError):
            return jsonify(error='invalid_form'), 400
        except SafeError as ex:
            code = 429 if ex.code in ('busy', 'retention_capacity') else 409 if ex.code == 'request_id_conflict' else 400
            return jsonify(error=ex.code, research_only=True), code

    @app.get('/api/skin/jobs/<jid>')
    def status(jid):
        result = jobs.get(jid)
        return (jsonify(result), 200) if result else (jsonify(error='job_expired_or_unknown'), 404)

    @app.get('/api/skin/jobs/<jid>/provider-status')
    def provider_status(jid):
        try:
            return jsonify(jobs.provider_status(jid))
        except SafeError as ex:
            return jsonify(error=ex.code), 409

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--env-file')
    args = parser.parse_args()
    if args.env_file:
        load_local_env(args.env_file)
    cfg = Config.from_env()
    app = create_app(cfg)
    print('C3 + Perfect · RESEARCH ONLY · http://127.0.0.1:8013', flush=True)
    # Werkzeug production warning is intentional for this local research server.
    from werkzeug.serving import make_server
    server = make_server('127.0.0.1', cfg.port, app, threaded=True)
    try:
        server.serve_forever()
    finally:
        app.extensions['skin_jobs'].close()
        server.server_close()


if __name__ == '__main__':
    main()
