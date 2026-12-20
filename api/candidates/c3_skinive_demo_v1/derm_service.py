"""Standalone Skinive second-opinion service for the Spa website (no model, no GPU).

The C3 research server (api/candidates/c3_s1t1_local_demo_v1/server.py, port 8012) stays untouched; the Spa website
calls this service for the optional per-lesion Skinive opinion. Same logic and ledger as the demo UI
(derm_ui.SecondOpinion: square region around one box, validate -> predict, reserved before sending, never retried,
hard cap UI_CALL_CAP calls shared with api/server.py /skinive).

  GET  /skinive/status   -> {"enabled", "calls_used", "cap", "blocked"}
  POST /skinive          multipart: "image" (the photo the box belongs to) + "bbox" "x1,y1,x2,y2" -> result

Binds 127.0.0.1. If SKINIVE_SERVICE_KEY is set, both routes need it in the X-API-Key header.
Usage: venv/Scripts/python.exe api/candidates/c3_skinive_demo_v1/derm_service.py [--port 8015]
"""
import argparse
import hmac
import os
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from flask import Flask, jsonify, request  # noqa: E402

MAX_MB = 15


def create_app(second_opinion=None):
    app = Flask(__name__)
    app.config['MAX_CONTENT_LENGTH'] = MAX_MB * 1024 * 1024
    app.json.ensure_ascii = False
    key = os.environ.get('SKINIVE_SERVICE_KEY')
    if second_opinion is None:
        from api.candidates.c3_skinive_demo_v1.derm_ui import SecondOpinion
        second_opinion = SecondOpinion()
    lock = threading.Lock()

    @app.before_request
    def check_key():
        if key and not hmac.compare_digest(request.headers.get('X-API-Key', ''), key):
            return jsonify(error='unauthorized'), 401

    @app.get('/skinive/status')
    def status():
        return jsonify(second_opinion.status())

    @app.post('/skinive')
    def ask():
        f = request.files.get('image')
        try:
            bbox = [float(v) for v in request.form.get('bbox', '').split(',')]
            if f is None or len(bbox) != 4:
                raise ValueError
        except ValueError:
            return jsonify(error='need file field "image" and form field "bbox" = x1,y1,x2,y2'), 400
        with lock:  # one outside call at a time keeps the call ledger simple
            try:
                return jsonify(second_opinion.ask(f.read(), bbox))
            except Exception as e:  # SafeError / LedgerError carry a safe .code; never echo anything else
                return jsonify(error=getattr(e, 'code', 'skinive_failed')), 400

    @app.errorhandler(413)
    def too_large(_):
        return jsonify(error=f'image_larger_than_{MAX_MB}MB'), 413

    return app


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--port', type=int, default=8015)
    a = p.parse_args()
    app = create_app()
    print(f'Skinive second-opinion service on http://127.0.0.1:{a.port}', flush=True)
    app.run(host='127.0.0.1', port=a.port, threaded=True, use_reloader=False)


if __name__ == '__main__':
    main()
