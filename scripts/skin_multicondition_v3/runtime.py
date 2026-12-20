"""Frozen research runtime; no changes to active serving."""
from .common import read_json,sha
from scripts.skin_multicondition_v2.inference import Predictor
from scripts.skin_multicondition_v1.candidate_runtime import CandidateEngine

class Engine:
    def __init__(self,bundle_path):
        self.bundle=read_json(bundle_path)
        assert self.bundle['status']=='FROZEN_V3_RESEARCH'
        assert sha(self.bundle['weights'])==self.bundle['weights_sha256']
        self.predictor=Predictor(self.bundle['weights'],self.bundle['profile'])
    def raw_predict(self,img,image_id=0):return self.predictor.raw_predict(img,image_id)[0]
    def analyze(self,img):
        result=CandidateEngine.analyze(self,img);result['policy_version']='v3_val_frozen';return result
