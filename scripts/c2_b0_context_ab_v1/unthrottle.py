"""PL4 (execution only): Windows applied power throttling (EcoQoS) to the background trainer process; epochs went from ~55-60 s
(dry runs, A42 epoch 1) to ~145-190 s. This watcher opts every running process of THIS round (trainer / infer) out of
execution-speed and timer-resolution throttling via SetProcessInformation(ProcessPowerThrottling). It changes no code, data,
numerics or system-wide setting (per-process flag on our own processes only). Runs until the runner state is final.
  python -m scripts.c2_b0_context_ab_v1.unthrottle"""
import ctypes
import time
from ctypes import wintypes
import psutil
from .common import *

K = ctypes.WinDLL('kernel32', use_last_error=True)


class S(ctypes.Structure):
    _fields_ = [('Version', wintypes.ULONG), ('ControlMask', wintypes.ULONG), ('StateMask', wintypes.ULONG)]


def optout(pid):
    h = K.OpenProcess(0x0200 | 0x0400, False, pid)
    if not h:
        return False
    st = S(1, 0x1 | 0x4, 0)
    ok = bool(K.SetProcessInformation(h, 4, ctypes.byref(st), ctypes.sizeof(st)))
    K.CloseHandle(h)
    return ok


def main():
    done, log = set(), RF/'unthrottle_log.jsonl'
    while True:
        for p in psutil.process_iter(['pid', 'cmdline']):
            cmd = ' '.join(p.info['cmdline'] or [])
            if p.info['pid'] not in done and ('scripts.c2_b0_context_ab_v1.trainer' in cmd or 'scripts.c2_b0_context_ab_v1.infer' in cmd):
                ok = optout(p.info['pid'])
                done.add(p.info['pid'])
                with open(log, 'a', encoding='utf-8') as f:
                    f.write(json.dumps(dict(at=now(), pid=p.info['pid'], cmd=cmd[-90:], optout=ok))+'\n')
        st = UF/'runner_state.json'
        if st.exists() and read_json(st).get('status') in ('ALL_COMPLETE', 'INCOMPLETE_RESOURCE', 'STOPPED_TRAIN_FAILURE', 'STOPPED_INFER_FAILURE'):
            return
        time.sleep(5)


if __name__ == '__main__':
    main()
