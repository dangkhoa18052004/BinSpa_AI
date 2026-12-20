"""Skinive Dermatology API as a per-lesion second opinion for the demo UI (api/server.py /skinive).

The user picks one box found by the BinSpa model; this cuts a square region around it from the EXIF-corrected
photo (never upscaled or sharpened), then runs the same validate -> predict flow as the CLI probe (derm_probe.Probe)
with its own durable ledger: every call is reserved before it is sent, never retried, and a call whose outcome is
unknown blocks further calls until someone checks the Skinive Dashboard. Hard cap UI_CALL_CAP calls in total
(the trial has 100 checks; paid budget is zero).

Stored (runs/c3_skinive_demo_v1/ui_skinive_*, gitignored): receipts and the filtered last result.
Never stored or returned: token, image bytes, image/S3 URLs, raw response.
"""
from pathlib import Path

from api.candidates.c3_skinive_demo_v1.config import ENV_FILE, Config, load_local_env
from api.candidates.c3_skinive_demo_v1.derm_probe import (RUN_DIR, Paths, Probe, SafeError, load_contract,
                                                           prepare_payload)
from api.candidates.c3_skinive_demo_v1.imaging import decode
from api.candidates.c3_skinive_demo_v1.provider import network
from api.candidates.c3_skinive_demo_v1.receipts import Ledger, LedgerError

UI_CALL_CAP = 20          # validate + predict = up to 2 calls per lesion -> at least 10 lesions
MIN_SIDE, CONTEXT = 224, 4  # region side = max(MIN_SIDE, CONTEXT x the box's longer side), clipped to the photo


def crop_around(bbox, width, height):
    """Square region centred on the box, at least MIN_SIDE px, inside the photo. Returns [x0, y0, x1, y1]."""
    x1, y1, x2, y2 = (float(v) for v in bbox)
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise SafeError('bbox_outside_image')
    side = int(round(min(max(MIN_SIDE, CONTEXT * max(x2 - x1, y2 - y1)), width, height)))
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    x0 = int(round(min(max(cx - side / 2, 0), width - side)))
    y0 = int(round(min(max(cy - side / 2, 0), height - side)))
    return [x0, y0, x0 + side, y0 + side]


class SecondOpinion:
    def __init__(self, env_file=ENV_FILE, run_dir=RUN_DIR, transport=network, cap=UI_CALL_CAP, contract=None):
        if env_file and Path(env_file).exists():
            load_local_env(env_file)
        self.token = Config.from_env().derm_token
        self.contract = contract or load_contract()
        self.paths = Paths(run_dir, prefix='ui_skinive')
        self.transport, self.cap = transport, cap

    def usage(self):
        s = Ledger(self.paths.ledger, hard_cap=self.cap).summary(self.cap)
        if 'attempts' not in s:
            return {'calls_used': None, 'cap': self.cap, 'blocked': s.get('ledger')}
        blocked = None
        if any(r['status'] in ('reserved', 'uncertain') for r in s['receipts']):
            blocked = 'previous_attempt_unreconciled'
        elif s['remaining_local'] <= 0:
            blocked = 'scan_budget_exhausted'
        return {'calls_used': s['attempts'], 'cap': self.cap, 'blocked': blocked}

    def status(self):
        return {'enabled': bool(self.token), 'reason': None if self.token else 'SKINIVE_DERM_API_TOKEN_empty',
                **self.usage()}

    def ask(self, image_bytes, bbox):
        if not self.token:
            raise SafeError('SKINIVE_DERM_API_TOKEN_empty')
        im, _ = decode(image_bytes)
        region = crop_around(bbox, im.width, im.height)
        payload, sha, transform, warnings = prepare_payload(image_bytes, region)
        r = Probe(self.token, self.contract, self.paths, self.transport, self.cap).run(payload, sha, transform, None)
        err = r['errors'][0] if r['errors'] else None
        v, p = r.get('validate') or {}, r.get('predict') or {}
        out = {'outcome': r['outcome'], 'region': region, 'region_size': transform['sent_size'], 'warnings': warnings,
               'calls_sent': r['calls_sent'], 'validate_ok': v.get('isgood'),
               'error': err and {k: err[k] for k in ('code', 'http_status', 'uncertain')},
               'predict': None, **self.usage()}
        if p:
            def pct(x):  # top-1 prob comes as 0-100, topn probs as 0-1
                return None if x is None else round(x * 100 if x <= 1 else x, 1)
            out['predict'] = {'class': p.get('class'), 'class_raw': p.get('class_raw'), 'probability': pct(p.get('prob')),
                              'risk_level': p.get('risk_level'), 'recommendation': p.get('short_recommendation'),
                              'top': [{'class': t.get('class'), 'class_raw': t.get('class_raw'),
                                       'probability': pct(t.get('prob')), 'risk_level': t.get('risk_level')}
                                      for t in (p.get('topn') or [])[:3]]}
        return out


__all__ = ['SecondOpinion', 'crop_around', 'UI_CALL_CAP', 'LedgerError', 'SafeError']
