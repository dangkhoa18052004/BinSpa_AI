"""CPU evaluation with the unchanged c3_rf_lr_ab_v1 evaluator: --mode reference, then --mode final."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
from .common import *
import scripts.c3_rf_lr_ab_v1.evaluate as hist
assert hist.RF == RF and hist.UF == UF and hist.c3search.RF == RF and hist.hsearch.OUT == RF
if __name__ == '__main__':
    hist.main()
