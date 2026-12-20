"""Bounded RAM queue: C3 and Skinive are independent branches of one job.

Adapted from the Perfect gateway design (same queue/TTL/idempotency rules) but
kept in this namespace so the Perfect contract is not carried over.
"""
import copy
import hashlib
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

from .errors import SafeError

PROVIDER = 'Skinive'


class JobStore:
    def __init__(self, cfg, c3, provider, clock=time.monotonic):
        self.cfg, self.c3, self.provider, self.clock = cfg, c3, provider, clock
        self.jobs, self.requests, self.pending = {}, {}, []
        self.lock = threading.RLock()
        self.stopped = threading.Event()
        self.worker = threading.Thread(target=self.run, daemon=True, name='skinive-job')
        self.worker.start()

    def cleanup(self):
        with self.lock:
            expired = [jid for jid, j in self.jobs.items()
                       if j.get('_finished') is not None and self.clock() - j['_finished'] >= self.cfg.ttl]
            for jid in expired:
                del self.jobs[jid]
            self.requests = {k: v for k, v in self.requests.items() if v[0] in self.jobs}

    def submit(self, data, seed, mode, consent, request_id):
        digest = hashlib.sha256(data + f'|{seed}|{mode}|{consent}'.encode()).hexdigest()
        with self.lock:
            self.cleanup()
            if self.stopped.is_set():
                raise SafeError('gateway_stopping')
            if request_id in self.requests:
                jid, old = self.requests[request_id]
                if digest != old:
                    raise SafeError('request_id_conflict')
                return jid, True
            if sum(j['status'] in ('queued', 'running') for j in self.jobs.values()) >= 3:
                raise SafeError('busy')
            if len(self.jobs) >= 32:
                raise SafeError('retention_capacity')
            jid = uuid.uuid4().hex
            cloud = mode == 'hybrid' and consent and self.cfg.ready
            reason = ('local_mode' if mode == 'local' else 'consent_missing' if not consent
                      else self.cfg.not_ready_reason)
            self.jobs[jid] = dict(
                id=jid, status='queued', research_only=True, seed=seed, mode=mode,
                c3=dict(status='queued', source='C3 localhost', elapsed_ms=None),
                skin_api=dict(status='queued' if cloud else 'skipped', source=PROVIDER, elapsed_ms=None,
                              reason=None if cloud else reason),
                _data=data, _finished=None, _created=self.clock())
            self.requests[request_id] = (jid, digest)
            self.pending.append(jid)
            return jid, False

    def get(self, jid):
        with self.lock:
            self.cleanup()
            j = self.jobs.get(jid)
            return copy.deepcopy({k: v for k, v in j.items() if not k.startswith('_')}) if j else None

    def branch(self, jid, name, fn, data, seed):
        start = self.clock()
        with self.lock:
            if jid not in self.jobs:
                return
            self.jobs[jid][name]['status'] = 'running'
        try:
            result = fn(data, seed) if name == 'c3' else fn(data, job_id=jid)
            update = dict(status='success', result=result)
        except SafeError as ex:
            update = dict(status='error', error=ex.code, scan_known=ex.scan_known,
                          scan_creation_uncertain=ex.uncertain, provider_code=ex.provider_code,
                          provider_note=ex.provider_note, http_status=ex.http_status, receipt_id=ex.receipt_id,
                          note='Local timeout/error does not cancel a cloud scan or establish quota usage.')
        except Exception:
            update = dict(status='error', error='internal_branch_error')
        with self.lock:
            if jid in self.jobs:
                self.jobs[jid][name].update(update, elapsed_ms=round((self.clock() - start) * 1000, 3))

    def run(self):
        while not self.stopped.wait(.05):
            self.cleanup()
            with self.lock:
                if not self.pending:
                    continue
                jid = self.pending.pop(0)
                j = self.jobs[jid]
                j['status'] = 'running'
                data, seed = j['_data'], j['seed']
                cloud = j['skin_api']['status'] == 'queued'
            # Two HTTP branches; no model is loaded in this process.
            with ThreadPoolExecutor(max_workers=2, thread_name_prefix='skinive-http') as pool:
                fs = [pool.submit(self.branch, jid, 'c3', self.c3, data, seed)]
                if cloud:
                    fs.append(pool.submit(self.branch, jid, 'skin_api', self.provider.analyze, data, seed))
                for f in fs:
                    f.result()
            with self.lock:
                if jid in self.jobs:
                    j = self.jobs[jid]
                    statuses = [j['c3']['status'], j['skin_api']['status']]
                    ok = statuses.count('success')
                    cloud_skipped = j['mode'] == 'hybrid' and j['skin_api']['status'] == 'skipped'
                    j['status'] = ('success' if ok and 'error' not in statuses and not cloud_skipped
                                   else 'partial' if ok else 'error')
                    j['_data'] = None
                    j['_finished'] = self.clock()
                    j['elapsed_ms'] = round((self.clock() - j['_created']) * 1000, 3)
            data = None

    def close(self):
        self.stopped.set()
        with self.lock:
            self.pending.clear()
            self.jobs.clear()
            self.requests.clear()
        self.worker.join(timeout=.2)
