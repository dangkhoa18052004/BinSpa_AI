"""Durable scan ledger + receipts for Skinive attempts.

* A slot is reserved (and fsync'd via atomic replace) BEFORE any scan-creating
  request leaves the machine; attempts never decrease automatically.
* A provider scan ID is persisted the moment it is received, so a restart can
  GET the same scan again instead of creating a new one.
* Stored: internal job id, receipt id, provider scan id (private local file,
  gitignored runs/), UTC timestamps, contract/config version, status,
  sanitized provider code, HTTP status, estimated/actual usage.
* Never stored: token, image bytes, signed URLs, user data, raw responses.
"""
import hashlib
import json
import os
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

STATES = ('reserved', 'created', 'uncertain', 'success', 'error', 'rejected_before_create')
CODE_RE = re.compile(r'[A-Za-z0-9_.:-]{1,80}')
MAX_NOTE = 160


class LedgerError(Exception):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def safe_code(value):
    """Keep bounded diagnostic identifiers even when outside a known enum."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        value = str(value)
    if isinstance(value, str):
        value = value.strip()[:80]
        if CODE_RE.fullmatch(value):
            return value
    return None


def safe_note(value):
    """Filtered, length-limited message: printable, no URLs/emails/long tokens."""
    if not isinstance(value, str):
        return None
    text = ''.join(ch for ch in value if ch.isprintable())
    text = re.sub(r'https?://\S+', '[url]', text)
    text = re.sub(r'\S+@\S+', '[email]', text)
    text = re.sub(r'[A-Za-z0-9_\-]{32,}', '[redacted]', text)
    return text[:MAX_NOTE] or None


def fingerprint(scan_id):
    return hashlib.sha256(scan_id.encode()).hexdigest()[:12] if scan_id else None


class Ledger:
    def __init__(self, path, hard_cap=5):
        self.path, self.hard_cap = Path(path), hard_cap
        self.lock = threading.RLock()

    # -- persistence -------------------------------------------------------
    def _read(self):
        if not self.path.exists():
            return {'schema': 1, 'attempts': 0, 'receipts': []}
        try:
            state = json.loads(self.path.read_text(encoding='utf-8'))
            if not isinstance(state, dict) or not isinstance(state.get('receipts'), list) or not isinstance(state.get('attempts'), int):
                raise ValueError
            return state
        except Exception:
            # A corrupt ledger blocks paid actions; it is never reset silently.
            raise LedgerError('ledger_unavailable') from None

    def _write(self, state):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + f'.{os.getpid()}.tmp')
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(state, f, indent=2, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path)

    # -- budget --------------------------------------------------------------
    def check(self, cap):
        with self.lock:
            state = self._read()
            if any(r['status'] in ('reserved', 'uncertain') for r in state['receipts']):
                # An unreconciled attempt blocks new scans until reviewed.
                raise LedgerError('previous_attempt_unreconciled')
            if state['attempts'] >= min(cap, self.hard_cap):
                raise LedgerError('scan_budget_exhausted')

    def reserve(self, cap, job_id, contract_version, usage_estimated=1):
        with self.lock:
            self.check(cap)
            state = self._read()
            rid = uuid.uuid4().hex
            state['attempts'] += 1
            state['receipts'].append(dict(
                receipt_id=rid, job_id=job_id, provider='skinive', created_utc=now(), updated_utc=now(),
                contract_version=contract_version, status='reserved', provider_scan_id=None,
                provider_correlation_id=None, provider_code=None, provider_note=None, http_status=None,
                usage_estimated=usage_estimated, usage_actual=None, events=['reserved_before_request']))
            self._write(state)
            return rid

    def update(self, rid, status=None, event=None, scan_id=None, correlation_id=None, provider_code=None,
               provider_note=None, http_status=None, usage_actual=None):
        with self.lock:
            state = self._read()
            row = next((r for r in state['receipts'] if r['receipt_id'] == rid), None)
            if row is None:
                raise LedgerError('receipt_unknown')
            if status:
                if status not in STATES:
                    raise LedgerError('receipt_state_invalid')
                row['status'] = status
            if scan_id is not None:
                if not isinstance(scan_id, str) or not 0 < len(scan_id) <= 256:
                    raise LedgerError('scan_id_invalid')
                row['provider_scan_id'] = scan_id
            if correlation_id is not None:
                row['provider_correlation_id'] = safe_code(correlation_id)
            if provider_code is not None:
                row['provider_code'] = safe_code(provider_code)
            if provider_note is not None:
                row['provider_note'] = safe_note(provider_note)
            if http_status is not None:
                row['http_status'] = int(http_status)
            if usage_actual is not None:
                row['usage_actual'] = usage_actual
            if event:
                row['events'].append(f'{now()} {event}'[:120])
            row['updated_utc'] = now()
            self._write(state)
            return dict(row)

    # -- read --------------------------------------------------------------
    def get(self, rid):
        with self.lock:
            return next((dict(r) for r in self._read()['receipts'] if r['receipt_id'] == rid), None)

    def summary(self, cap):
        """Public view: no provider scan IDs, only fingerprints."""
        with self.lock:
            try:
                state = self._read()
            except LedgerError as ex:
                return {'ledger': ex.code}
            rows = [{k: v for k, v in r.items() if k not in ('provider_scan_id', 'provider_correlation_id')}
                    | {'provider_scan_fingerprint': fingerprint(r.get('provider_scan_id'))} for r in state['receipts']]
            return {'attempts': state['attempts'], 'cap_current': min(cap, self.hard_cap), 'hard_cap': self.hard_cap,
                    'remaining_local': max(0, min(cap, self.hard_cap) - state['attempts']), 'receipts': rows,
                    'note': 'Local attempts only. Provider quota/usage must be reconciled in the Skinive account.'}
