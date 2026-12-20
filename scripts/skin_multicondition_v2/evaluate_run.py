import argparse
from .common import *
from .inference import measure


def main():
    p=argparse.ArgumentParser();p.add_argument('--run-id',required=True);a=p.parse_args();run=RUNS/a.run_id;m=read_json(run/'run_manifest.json')
    assert m['status']=='COMPLETE';cfg=read_json(CONFIG/'protocol.yaml');out=REPORT/'runs'/a.run_id
    if (out/'metrics.json').exists():
        assert read_json(out/'metrics.json')['weights_sha256']==sha(run/'weights/best.pt');return
    with gpu_lock('v2_evaluate_'+a.run_id):result=measure(run/'weights/best.pt',cfg['validation_profile'],out,read_json(REPORT/'baseline.json'))
    assert abs(result['AP500']['AP50_95']-m['best_AP500'])<1e-6,'Best checkpoint differs from training validation'
    print(a.run_id,'recall',result['point']['micro_recall'] if result['point'] else None,'keep',result['keep'],flush=True)


if __name__=='__main__':main()
