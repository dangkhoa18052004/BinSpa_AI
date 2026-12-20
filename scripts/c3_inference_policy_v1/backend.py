"""Reuse tested CPU-only raw loaders and immutable historical evaluators."""
from .common import *
from scripts.c3_nb2_b0_nodule_v1.run import load_raw,select,merge,core_record,subset,compare_metrics,Cache,merge_trace,record,gate,torch,np
import scripts.nb2_rfdetr_context_v1.evaluate_01 as historical_search
from scripts.skin_multicondition_v4.objective import Objective
from scripts.skin_multicondition_v4.common import THRESHOLDS
from scripts.skin_multicondition_v1.evaluation.evaluator import coco_metrics,validate_predictions
historical_search.OUT=RF # provenance binding only; source file is unchanged

def anchored_results(folds):
    folder=ROOT/'reports/c2_ft2_b0_routing_v1/threshold_search'
    return {n:read_json(folder/f'C2_{n}/result.json') for n in ['full']+[f['name'] for f in folds]}
