"""CPU-only: decide A reuse from QA_GPU.json + REFERENCE_REPRODUCTION.json, and pre-register evaluation code.

A_DECISION: REUSE only if every GPU and CPU A-reuse check passed; otherwise RERUN (A main in this namespace before B).
CODE_PREREGISTERED: hashes of evaluation/inference/post-main code before any B quality output exists.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
from .common import *


def main():
    protocol_check()
    assert not (RF/'A_DECISION.json').exists()
    with session('gate_A_and_register', 'CPU'):
        qa = read_json(RF/'QA_GPU.json'); ref = read_json(RF/'REFERENCE_REPRODUCTION.json')
        reuse = qa['A_reuse_GPU_checks'] == 'PASS' and ref['status'] == 'PASS'
        dec = dict(at=now(), A='REUSE' if reuse else 'RERUN', A_is_R=reuse, A_checkpoint=A_CKPT.relative_to(ROOT).as_posix() if reuse else None,
                   A_checkpoint_sha256=A_CKPT_SHA if reuse else None, GPU_checks=qa['A_reuse_GPU_checks'], reference=ref['status'],
                   failed=[k for k, v in ref['checks'].items() if not v], B_QA=qa['B_checks'], QA_status=qa['status'],
                   budget_ok=qa['budget_ok_if_A_reused'] if reuse else qa['budget_ok_if_A_rerun'],
                   projection=qa['projection'], rule='PROTOCOL.json A_reuse_conditions')
        write_once(RF/'A_DECISION.json', dec)
        if reuse:
            # A is a historical run: provide its summary in the arm layout used by later scripts (read-only pointer).
            (RF/'arm_A').mkdir(exist_ok=True)
            hist = read_json(A_REP/'training_summary.json')
            write_once(RF/'arm_A/training_summary.json', dict(status='COMPLETE', reused_historical=True, checkpoint=A_CKPT.relative_to(ROOT).as_posix(),
                checkpoint_sha256=A_CKPT_SHA, calls=hist['calls'], successful_updates=hist['successful_updates'], AMP_skips=hist['AMP_skips'],
                EMA_updates=hist['EMA_updates'], total_main_seconds=hist['total_main_seconds'], source=(A_REP/'training_summary.json').relative_to(ROOT).as_posix()))
        files = ['evaluate.py', 'infer.py', 'post_main.py', 'gate_a.py', 'common.py', 'engine.py', 'train.py']
        write_once(RF/'CODE_PREREGISTERED.json', dict(at=now(), B_quality_outputs_exist=False, files={f: sha(CODE/f) for f in files},
                   evaluate_sha256=sha(CODE/'evaluate.py'), note='registered before B main/inference; any later change needs a dated amendment before B outputs'))
        print('A_DECISION', dec['A'], 'budget_ok', dec['budget_ok'], flush=True)


if __name__ == '__main__':
    main()
