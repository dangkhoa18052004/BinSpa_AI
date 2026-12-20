"""Val inference for arm B with the unchanged historical predictor (it first re-checks A's cached outputs)."""
from .common import *
import scripts.c3_rf_lr_ab_v1.infer as hist
assert hist.RF == RF and hist.UF == UF
if __name__ == '__main__':
    hist.main()
