"""Separate continuation outputs; completed technical-stop artifacts are immutable."""
from .common import *
from .common import RF as PARENT_REPORT,UF as PARENT_RUN

RF=PARENT_REPORT/'continuation_01'
UF=PARENT_RUN/'continuation_01'

def used_gpu():
    initial=read_json(RF/'training_checks.json')['GPU_phase_wall_seconds_prior_plus_this']+30
    path=RF/'gpu_sessions.json'
    return initial+sum(r['seconds'] for r in read_json(path))
