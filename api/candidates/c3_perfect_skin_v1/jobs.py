"""Bounded RAM queue with independent branches and session idempotency."""
import copy
import hashlib
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

from .provider import SafeError

TERMINAL = {'success', 'error', 'skipped'}


class JobStore:
    def __init__(self, cfg, c3, provider, clock=time.monotonic):
        self.cfg, self.c3, self.provider, self.clock = cfg, c3, provider, clock
        self.jobs, self.requests, self.pending = {}, {}, []
        self.lock = threading.RLock()
        self.stopped = threading.Event()
        self.worker = threading.Thread(target=self.run, daemon=True, name='skin-job')
        self.worker.start()

    def cleanup(self):
        with self.lock:
            expired = [jid for jid, j in self.jobs.items() if j.get('_finished') is not None and self.clock() - j['_finished'] >= self.cfg.ttl]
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
                jid, old_digest = self.requests[request_id]
                if digest != old_digest:
                    raise SafeError('request_id_conflict')
                return jid, True
            active = sum(j['status'] in ('queued', 'running') for j in self.jobs.values())
            if active >= 3:
                raise SafeError('busy')
            # TTL alone cannot bound a high-throughput server's retained RAM.
            if len(self.jobs) >= 32:
                raise SafeError('retention_capacity')
            jid = uuid.uuid4().hex
            cloud = mode == 'hybrid' and consent and self.cfg.ready
            reason = 'local_mode' if mode == 'local' else 'consent_missing' if not consent else 'provider_disabled' if not self.cfg.enabled else 'provider_not_configured'
            self.jobs[jid] = dict(id=jid, status='queued', research_only=True, seed=seed, mode=mode,
                                 c3=dict(status='queued', source='C3 localhost', elapsed_ms=None),
                                 skin_api=dict(status='queued' if cloud else 'skipped', source='Perfect Corp',
                                               elapsed_ms=None, reason=None if cloud else reason),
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
            result = fn(data, seed) if name == 'c3' else fn(data)
            update = dict(status='success', result=result)
        except SafeError as ex:
            update = dict(status='error', error=ex.code, task_known=ex.task_known,
                          provider_code=ex.provider_code,
                          task_creation_uncertain=ex.uncertain,
                          note='Local timeout/error does not cancel a cloud task or establish billing.')
            if name == 'skin_api' and ex.task_id:
                with self.lock:
                    if jid in self.jobs:
                        self.jobs[jid]['_provider_task_id'] = ex.task_id
        except Exception:
            update = dict(status='error', error='internal_branch_error')
        with self.lock:
            if jid in self.jobs:
                self.jobs[jid][name].update(update, elapsed_ms=round((self.clock()-start)*1000, 3))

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
            # No model imports here. These are two HTTP branches, not GPU workers.
            with ThreadPoolExecutor(max_workers=2, thread_name_prefix='skin-http') as pool:
                fs = [pool.submit(self.branch, jid, 'c3', self.c3, data, seed)]
                if cloud:
                    fs.append(pool.submit(self.branch, jid, 'skin_api', self.provider.analyze, data, seed))
                for f in fs:
                    f.result()
            with self.lock:
                if jid in self.jobs:
                    j = self.jobs[jid]
                    statuses = [j['c3']['status'], j['skin_api']['status']]
                    success = statuses.count('success')
                    requested_cloud_skipped = j['mode'] == 'hybrid' and j['skin_api']['status'] == 'skipped'
                    j['status'] = 'success' if success and 'error' not in statuses and not requested_cloud_skipped else 'partial' if success else 'error'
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
        # In-flight bounded HTTP cannot be revoked; late callbacks cannot recreate jobs.
        self.worker.join(timeout=.2)

    def provider_status(self, jid):
        with self.lock:
            self.cleanup()
            task = self.jobs.get(jid, {}).get('_provider_task_id')
        if not task:
            raise SafeError('provider_task_unknown')
        return self.provider.read_status(task)
