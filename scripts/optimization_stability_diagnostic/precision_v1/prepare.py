import torch,ultralytics
from .common import *

def main():
    assert not (CD/'protocol.json').exists(),'Do not overwrite locked precision revision'
    for p in [RD,CD,UD]:p.mkdir(parents=True,exist_ok=True)
    with session('cpu','revision_protection_and_lock'):
        protected=read_json(OLD_RD/'protected_files.json')['hashes']
        for root in [OLD_RD,OLD_CD,OLD_UD,ROOT/'scripts/optimization_stability_diagnostic']:
            for p in root.rglob('*'):
                if p.is_file() and 'precision_v1' not in p.relative_to(root).parts and '__pycache__' not in p.parts:protected[str(p)]=sha(p)
        write_json(RD/'protected_files.json',dict(at=now(),hashes=protected))
        cfg=read_json(OLD_CD/'protocol.json')
        for p,h in cfg['input_hashes'].items():assert sha(p)==h
        cfg.update(revision='precision_v1',revision_at=now(),parent_protocol_sha256=sha(OLD_CD/'protocol.json'),user_authorized_continuation=True,
            precision_correction=dict(inference='FP32 model/input; CUDA AMP FP16 feature/decode cache',cache_validation=['all feature shapes','feature dtype','feature device','anchor/stride layout/dtype/device'],implementation='temporary instance wrapper only, native decode/forward/postprocess untouched',applies_to=['B0','A1000','B1000','M1000','all BN variants','L live/EMA evaluation'],training_forward='unchanged native training path',BN_calibration='FP32 as originally locked'))
        cfg['evaluator_hashes']={str(ROOT/p):sha(ROOT/p) for p in ['scripts/context_detail_diagnostic/scoring.py','scripts/context_detail_diagnostic/tensor_inference.py','scripts/small_lesion_scale_diagnostic_shifted/evaluation.py','scripts/skin_multicondition_v4/cache.py','scripts/skin_multicondition_v1/evaluation/evaluator.py']}
        write_json(CD/'protocol.json',cfg)
        write_json(CD/'bn_order.json',read_json(OLD_CD/'bn_order.json'))
        write_json(RD/'protocol_lock.json',dict(at=now(),sha256=sha(CD/'protocol.json'),bn_order_sha256=sha(CD/'bn_order.json'),wrapper_sha256=sha(Path(__file__).with_name('inference.py')),parent_protocol_sha256=cfg['parent_protocol_sha256'],before_inference=True))
        write_json(RD/'preflight.json',dict(at=now(),torch=torch.__version__,ultralytics=ultralytics.__version__,GPU=command(['nvidia-smi']),remaining_GPU_seconds=10800-used('gpu'),remaining_CPU_seconds=7200-used('cpu'),storage=storage(),old_D4_preserved=True,single_agent=True))
        task(0,'DONE','revision preflight; all previous reports protected, shared cumulative budget')
        task(1,'DONE','precision revision protocol and exact BN schedule locked before inference')
        protected_check()
    print('PRECISION REVISION LOCKED',flush=True)

if __name__=='__main__':main()
