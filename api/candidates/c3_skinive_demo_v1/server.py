"""C3 + Skinive research gateway; localhost 8014 only, no model loading.

C3 is reached over HTTP on 8012 using the unchanged Perfect-gateway C3Client
(same contract checks, same raw-bytes upload). Perfect itself is never
imported as a provider, configured or called from here.
"""
import argparse
import atexit
import io
import re
import sys
from pathlib import Path

from flask import Flask, Request, jsonify, request, send_from_directory

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from api.candidates.c3_perfect_skin_v1 import provider as _perfect_provider  # SafeError type of reused C3Client only
from api.candidates.c3_perfect_skin_v1.server import C3Client as _ReusedC3Client
from api.candidates.c3_skinive_demo_v1.config import Config, load_local_env
from api.candidates.c3_skinive_demo_v1.errors import SafeError
from api.candidates.c3_skinive_demo_v1.imaging import MAX_BYTES, decode
from api.candidates.c3_skinive_demo_v1.jobs import JobStore
from api.candidates.c3_skinive_demo_v1.provider import SkiniveClient

STATIC = Path(__file__).parent


class C3Client:
    """Thin adapter: identical HTTP call, error codes re-raised in this namespace."""

    def __init__(self, cfg):
        self.inner = _ReusedC3Client(cfg)

    def health(self):
        return self.inner.health()

    def analyze(self, data, seed):
        try:
            return self.inner.analyze(data, seed)
        except _perfect_provider.SafeError as ex:
            raise SafeError(ex.code) from None


def create_app(cfg=None, c3=None, provider=None):
    cfg = cfg or Config.from_env()
    c3 = c3 or C3Client(cfg)
    provider = provider or SkiniveClient(cfg)
    app = Flask(__name__, static_folder=None)

    class RAMRequest(Request):
        # Keep multipart uploads in RAM (Werkzeug spools >500 KB to disk).
        def _get_file_stream(self, total_content_length, content_type, filename=None, content_length=None):
            return io.BytesIO()

    app.request_class = RAMRequest
    app.json.ensure_ascii = False
    app.config['MAX_CONTENT_LENGTH'] = MAX_BYTES + 128 * 1024
    jobs = JobStore(cfg, c3.analyze, provider)
    app.extensions['skin_jobs'] = jobs
    app.extensions['skinive_provider'] = provider
    atexit.register(jobs.close)

    @app.before_request
    def origin_guard():
        expected = {f'127.0.0.1:{cfg.port}', f'localhost:{cfg.port}'}
        if request.host not in expected:
            return jsonify(error='invalid_host'), 403
        if request.method not in ('GET', 'HEAD', 'OPTIONS'):
            origin = request.headers.get('Origin')
            if origin not in {f'http://{h}' for h in expected} or request.headers.get('Sec-Fetch-Site') == 'cross-site':
                return jsonify(error='origin_required'), 403

    @app.after_request
    def privacy(response):
        response.headers['Cache-Control'] = 'no-store'
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['Referrer-Policy'] = 'no-referrer'
        response.headers['Content-Security-Policy'] = (
            "default-src 'self'; img-src 'self' data: blob:; style-src 'self'; script-src 'self'; "
            "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
        return response

    @app.get('/')
    def index():
        return send_from_directory(STATIC, 'index.html')

    @app.get('/app.js')
    def js():
        return send_from_directory(STATIC, 'app.js')

    @app.get('/style.css')
    def css():
        return send_from_directory(STATIC, 'style.css')

    @app.get('/health')
    def health():
        return jsonify(gateway=True, c3_reachable=c3.health(), provider_configured=cfg.ready,
                       provider_enabled=cfg.enabled, integration_mode=cfg.mode,
                       contract_status=cfg.contract.get('status', 'CONTRACT_PENDING'),
                       provider_reason=None if cfg.ready else cfg.not_ready_reason)

    @app.get('/api/skinive/receipts')
    def receipts():
        return jsonify(provider.ledger.summary(cfg.scan_cap))

    @app.get('/api/skinive/receipts/<rid>/scan')
    def reread(rid):
        """GET-only re-read of an already created scan (e.g. after restart)."""
        if not re.fullmatch(r'[a-f0-9]{32}', rid):
            return jsonify(error='receipt_unknown'), 404
        try:
            return jsonify(provider.read_scan(rid))
        except SafeError as ex:
            return jsonify(error=ex.code, provider_code=ex.provider_code), 409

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
            decode(data)  # structural validation only; no face/blur gate on C3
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

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--env-file')
    args = parser.parse_args()
    if args.env_file:
        load_local_env(args.env_file)
    cfg = Config.from_env()
    app = create_app(cfg)
    print(f'C3 + Skinive · RESEARCH ONLY · http://127.0.0.1:{cfg.port} · mode={cfg.mode} · '
          f'provider_ready={cfg.ready}', flush=True)
    from werkzeug.serving import make_server
    server = make_server('127.0.0.1', cfg.port, app, threaded=True)
    try:
        server.serve_forever()
    finally:
        app.extensions['skin_jobs'].close()
        server.server_close()


if __name__ == '__main__':
    main()
