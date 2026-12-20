"""Separate localhost candidate; reuse the checked upload/UI contract without changing v1."""
import argparse
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from scripts.skin_multicondition_v2.common import gpu_lock
from scripts.skin_multicondition_v2.runtime import Engine
from api.candidates.skin_multicondition_v1.server import create_app


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--port',type=int,default=8011)
    parser.add_argument('--bundle',default=str(ROOT/'models/candidates/skin_multicondition_v2/bundle.json'));args=parser.parse_args()
    with gpu_lock('skin_multicondition_v2_candidate_server'):
        create_app(engine=Engine(args.bundle),bundle_path=args.bundle).run(host='127.0.0.1',port=args.port,debug=False)
