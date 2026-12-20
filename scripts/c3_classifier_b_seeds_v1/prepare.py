"""Write and lock the protocol before any new training result exists."""
from .bind import *
from scripts.c3_classifier_b_v1.common import sha, read_json, write_json, now

PROTOCOL = dict(version=VERSION, question='Does the B9 filter gain over C3 repeat when the classifier is trained again with other seeds?',
    seeds=list(SEEDS), train='identical to c3_classifier_b_v1 (same locked code, crops, 15 epochs, final EMA); only SEED differs',
    PRIMARY='filter: score=sqrt(s*(1-p[not_a_lesion])), type kept. rescore and rename are exploratory here; the PRIMARY role printed by the old evaluate.py refers to the previous round',
    seed_pass='VAL40, refit thresholds: recall, precision and macro-F1 all above C3, and small_recall >= C3 - .01',
    decision=dict(CONFIRMED='both new seeds pass and the paired bootstrap CI of macro-F1 (counts averaged over the two new seeds) is above 0', WEAK='both pass, CI includes 0', NOT_CONFIRMED='otherwise'),
    known_limit='same VAL40 images on which filter was found to be best: this tests training randomness, not new images. Seed 2026 is shown but not counted', test45='never read')

if __name__ == '__main__':
    assert not REP.exists()
    write_json(CF/'PROTOCOL.json', PROTOCOL)
    files = [*sorted(CODE.glob('*.py')), *sorted(OLD_CODE.glob('*.py')), ROOT/'scripts/c3_rf_lr_ab_v1/evaluate.py', ROOT/'scripts/c3_rf_lr_ab_v1/common.py']
    lock = dict(at=now(), sha256=sha(CF/'PROTOCOL.json'), locked_files={p.relative_to(ROOT).as_posix(): sha(p) for p in files if p.name != 'run_all.py'})
    prot = dict(read_json(OLD_RF/'protected_files.json')['hashes'])
    for p in (OLD_UF/'train/final_EMA.pt', OLD_UF/'probs_B9.npz', OLD_RF/'DECISION_B9.json', BG/'background.jsonl'): prot[p.relative_to(ROOT).as_posix()] = sha(p)
    for n in [*(f'seed_{s}' for s in SEEDS), 'summary']:
        for f in ('PROTOCOL.sha256.json', 'protocol_lock.json'): write_json(REP/n/f, lock)
        write_json(REP/n/'protected_files.json', dict(at=now(), hashes=prot))
    print('LOCKED', lock['sha256'])
