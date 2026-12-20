"""c3_classifier_b_v1: does a second-stage crop classifier (8 lesion types + "not a lesion") improve C3?

C3 itself is read only. Path globals of scripts.c3_rf_lr_ab_v1.common are rebound before its other modules are imported; no historical file is edited.
"""
import scripts.c3_rf_lr_ab_v1.common as base

VERSION = 'c3_classifier_b_v1'
CF, RF, UF, CODE = [base.ROOT/x/VERSION for x in ('configs', 'reports', 'runs', 'scripts')]
LIMITS = dict(GPU_wall_seconds=8*3600, CPU_wall_seconds=3*3600, artifact_bytes=6*2**30, reserve_bytes=15*2**30)
for _k, _v in dict(VERSION=VERSION, CF=CF, RF=RF, UF=UF, CODE=CODE, LIMITS=LIMITS).items():
    setattr(base, _k, _v)
from scripts.c3_rf_lr_ab_v1.common import *  # noqa: E402,F401,F403  (after rebinding)

CROPS = ROOT/'datasets/skin_multicondition_v1/crops_v1'
BG = ROOT/'datasets'/VERSION
C3_PRED = OLD_C3/'predictions/C3_S1.jsonl'
OLD_CLF = {k: ROOT/f'runs/skin_multicondition_v1/skin_multicondition_v1_clf_{k}_s42_full_20261111_01/best.pt' for k in ('C4_B', 'C2_A')}
CLASSES = [*LABELS, 'not_a_lesion']
SEED = 2026
TRAIN = dict(arch='swin_t', weights='IMAGENET1K_V1', classes=9, epochs=15, batch=64, lr=6e-5, weight_decay=.05, label_smoothing=.1, EMA_decay=.999,
             warmup_epochs=1, sampler='inverse sqrt class frequency', checkpoint='EMA after the last epoch; no early stopping, no selection on val')
PY = ROOT/'.cache/skin_multicondition_v1/envs/rfdetr/Scripts/python.exe'
