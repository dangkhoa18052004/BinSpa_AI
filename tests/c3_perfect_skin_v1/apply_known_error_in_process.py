"""Apply the observed safe error code to the existing RAM job; no POST/network.

Uses the installed debugger bridge so the current job need not be restarted.
"""
import gc
import sys

JOB = 'ac635de6944e41d190b75a54866314f4'
CODE = 'error_src_face_out_of_bound'
module = sys.modules['api.candidates.c3_perfect_skin_v1.provider']
module.ENGINE_CODES = module.ENGINE_CODES | frozenset({CODE})
stores = [o for o in gc.get_objects() if type(o).__name__=='JobStore'
          and type(o).__module__=='api.candidates.c3_perfect_skin_v1.jobs']
if len(stores)!=1:raise RuntimeError('Expected known gateway store')
store=stores[0]
with store.lock:
    job=store.jobs.get(JOB)
    if not job or job['skin_api'].get('status')!='error':raise RuntimeError('Known error job unavailable')
    job['skin_api']['provider_code']=CODE
    store.cfg.enabled=False
