"""c3_acne04_pretrain_v1: does ACNE04 localization pretraining help the C3 RF-DETR?

arm A = existing C3 RF-DETR : COCO -> ACNE-DET (reused, not retrained)
arm B = this round          : COCO -> ACNE04 (one class) -> ACNE-DET (same recipe/order/seed as A)
Only the starting weights of the ACNE-DET stage differ. Historical modules are reused by rebinding the path
globals of scripts.c3_rf_lr_ab_v1.common BEFORE its other modules are imported; no historical file is edited.
"""
import scripts.c3_rf_lr_ab_v1.common as base

VERSION = 'c3_acne04_pretrain_v1'
CF, RF, UF, CODE = [base.ROOT/x/VERSION for x in ('configs', 'reports', 'runs', 'scripts')]
LIMITS = dict(GPU_wall_seconds=16*3600, CPU_wall_seconds=3*3600, artifact_bytes=8*2**30, reserve_bytes=15*2**30)
for _k, _v in dict(VERSION=VERSION, CF=CF, RF=RF, UF=UF, CODE=CODE, LIMITS=LIMITS).items():
    setattr(base, _k, _v)
from scripts.c3_rf_lr_ab_v1.common import *  # noqa: E402,F401,F403  (after rebinding)

ACNE04_LIST = ROOT/'reports/skin_multicondition_v3/A1_stageA.jsonl'
SEED = 2026
STAGE1 = dict(name='stage1', epochs=10, slots=4)          # 1 full + 3 tiles per image per epoch; final EMA, no selection
HEAD_PREFIXES = ('class_embed.', 'transformer.enc_out_class_embed.')
PY = ROOT/'.cache/skin_multicondition_v1/envs/rfdetr/Scripts/python.exe'
