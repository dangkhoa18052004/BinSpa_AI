"""c3_classifier_b_seeds_v1: repeat c3_classifier_b_v1 with new seeds. Its locked code runs unchanged; only SEED and the output folders are rebound."""
import scripts.c3_classifier_b_v1.common as C

ROOT, VERSION, SEEDS, OLD_SEED = C.ROOT, 'c3_classifier_b_seeds_v1', (2027, 2028), 2026
CF, CODE, REP, RUN = ROOT/'configs'/VERSION, ROOT/'scripts'/VERSION, ROOT/'reports'/VERSION, ROOT/'runs'/VERSION
OLD_RF, OLD_UF, OLD_CODE, BG = C.RF, C.UF, C.CODE, C.BG


def bind(name, seed=None):
    """Call before importing train / classify / evaluate of the old package."""
    for m in (C, C.base):
        m.CF, m.CODE, m.RF, m.UF = CF, CODE, REP/name, RUN/name
    if seed is not None: C.SEED = seed
    return C
