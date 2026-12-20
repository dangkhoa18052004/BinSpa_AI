"""Run the benchmark jobs (queue_jobs.py) one after another on the GPU; safe to stop and start again.

- Skips jobs whose `done` file exists; an interrupted job resumes from its own last checkpoint when re-run.
- A failing job is retried once (resume); a second failure stops the queue (nothing later runs on a broken chain).
- One queue at a time (runs/bench_v1/queue.lock holds the PID). Logs: runs/bench_v1/logs/<job>.log;
  progress: runs/bench_v1/queue_status.json (current job, finished jobs with hours, failures).
Start detached (survives closing the terminal):
  Start-Process -WindowStyle Hidden venv\\Scripts\\python.exe -ArgumentList '-u','scripts\\bench_v1\\run_queue.py'
Stop: create runs/bench_v1/STOP (the queue stops after the current job) or end the python processes.
"""
import importlib
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import queue_jobs  # noqa: E402
from common_bench import ROOT, RUNS, read_json, write_json  # noqa: E402

LOCK, STATUS, STOP, LOGS = RUNS / 'queue.lock', RUNS / 'queue_status.json', RUNS / 'STOP', RUNS / 'logs'


def now():
    return datetime.now(timezone.utc).isoformat()


def pid_alive(pid):
    try:
        out = subprocess.run(['tasklist', '/FI', f'PID eq {pid}', '/NH'], capture_output=True, text=True).stdout
        return str(pid) in out
    except OSError:
        return False


def main():
    RUNS.mkdir(parents=True, exist_ok=True)
    if LOCK.exists() and pid_alive(int(LOCK.read_text().strip() or 0)):
        raise SystemExit(f'another queue is running (pid {LOCK.read_text().strip()})')
    LOCK.write_text(str(os.getpid()))
    status = read_json(STATUS) if STATUS.exists() else dict(finished=[], failures=[])
    status.update(pid=os.getpid(), started_utc=now(), state='running')
    try:
        while True:
            if STOP.exists():
                status.update(state='stopped by STOP file', current=None)
                break
            importlib.reload(queue_jobs)
            todo = [j for j in queue_jobs.jobs() if not Path(j['done']).exists()]
            status['remaining'] = [j['name'] for j in todo]
            if not todo:
                status.update(state='all jobs done', current=None)
                break
            job = todo[0]
            ok = False
            for attempt in (1, 2):
                status.update(current=dict(name=job['name'], attempt=attempt, started_utc=now()))
                write_json(STATUS, status)
                LOGS.mkdir(exist_ok=True)
                t0 = time.time()
                with open(LOGS / f"{job['name']}.log", 'a', encoding='utf-8') as log:
                    log.write(f'\n===== {now()} attempt {attempt}: {" ".join(job["cmd"])}\n')
                    log.flush()
                    rc = subprocess.call(job['cmd'], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                         env=dict(os.environ, PYTHONIOENCODING='utf-8'))
                hours = (time.time() - t0) / 3600
                if rc == 0 and Path(job['done']).exists():
                    status['finished'].append(dict(name=job['name'], hours=round(hours, 3), finished_utc=now(), attempt=attempt))
                    ok = True
                    break
                status['failures'].append(dict(name=job['name'], rc=rc, attempt=attempt, hours=round(hours, 3), utc=now()))
                write_json(STATUS, status)
            if not ok:
                status.update(state=f"stopped: {job['name']} failed twice (see logs/{job['name']}.log)", current=None)
                break
            write_json(STATUS, status)
    finally:
        status['ended_utc'] = now()
        write_json(STATUS, status)
        LOCK.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
