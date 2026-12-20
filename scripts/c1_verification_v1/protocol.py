"""C1-05: final protocol lock (before any cohort inference or metric)."""
from .common import *


def main():
    protected_check()
    assert not (CR/'protocol.json').exists() and not (UR/'raw').exists() and not (RR/'metrics.json').exists()
    rep = read_json(RR/'reproduction.json')
    assert rep['offline_pass'] and rep['online_val3']['all_exact']
    dec = read_json(RR/'branch_decision.json')
    cohort = read_json(RR/'cohort_lock.json')
    task('C1-05', 'IN_PROGRESS', 'protocol lock')
    with session('cpu', 'C1-05_protocol'):
        p = dict(
            at=now(), version=VERSION, plan_sha256=sha(PLAN), branch=dec['branch'], evidence_type=dec['evidence_type'],
            claim_limit='retrospective comparison on the historical test (viewed before); not independent confirmation; no promotion/deploy',
            candidate=read_json(RR/'candidate_lock.json'), thresholds={k: v['vector'] for k, v in read_json(RR/'threshold_lock.json')['policies'].items()},
            cohort=dict(lock=str(RR/'cohort_lock.json'), lock_sha256=sha(RR/'cohort_lock.json'), cohort_sha256=cohort['cohort_sha256'], images=cohort['counts']['images'], GT=cohort['counts']['GT'],
                        annotations_sha256=cohort['annotation_file']['sha256'], filtering='none (all 45)'),
            inference=dict(profile='P0: full + tile1920 overlap25%, imgsz1280 rect, fused FP16 one2one, floor .001, head cap 2000, remap/clip to source',
                           runs='B0 once and NB1 once per image (single GPU session); B0 raw reused for both B0 policies and for C1',
                           labels_in_inference=False, stored='pass-level raw npz per model/image (+ final records)',
                           cache_key='cohort_sha256 + image sha256 + checkpoint sha256 + profile hash',
                           old_test_cache='not reused (V1 test predictions are final top500 of a different pipeline; no pass-level raw)'),
            merge=dict(C1='route on raw (B0 classes 0,3,4,5,6,7 from B0; 1,2 from NB1; B0 first) -> class-aware NMS .70 -> cap2000 -> stable global top500 before thresholds',
                       B0='same merge on all B0 raw proposals'),
            scoring=dict(policies=POLICIES, matching='greedy class-wise IoU .5 (skin_multicondition_v4.cache.Cache)', AP='coco_metrics on raw top500 floor .001 (cap 500); B0 policies share AP',
                         tiny='lt8px by size_bin at full 1280 scale', report=['TP', 'FP', 'FN', 'GT', 'recall', 'small_recall', 'precision', 'FP_per_image', 'macro_acne_recall', 'macro_F1', 'AP50', 'AP50_95@500', 'per class', 'per size'],
                         no_refit=True, no_new_folds=True),
            gates=dict(function='skin_multicondition_v4.gates.gate (sha ded5c464…, unchanged)', comparisons={'C1_vs_B0_deployed': 'new_weights=False', 'C1_vs_B0_valfit': 'new_weights=True'},
                       aggregate='PASS only if both pass; any None check -> NOT_ESTIMABLE detail and aggregate INSUFFICIENT_SUPPORT', absolute_val_targets_used=False),
            analysis=dict(transitions='all GT by annotation ID for C1 vs B0_deployed and C1 vs B0_valfit; both/lost/gained/neither by source, class, size',
                          protected_loss_mechanism='for B0-routed GT lost: box absent after shared cap / present but below threshold / matching changed',
                          per_group='8 inferred source groups', multilabel='cross-class above-threshold pairs IoU>=.5 (no new NMS)',
                          bootstrap='paired, 2000 repeats, seed 2026, resample the 8 inferred groups, recompute pooled TP/FP/denominators; CI95 + valid repeats; image bootstrap only exploratory if needed',
                          panel='<=24 cases: losses before gains; nodule, melasma, hypertrophic, atrophic, tiny, then others; sorted by annotation id; vs B0_deployed'),
            runtime=dict(latency='reuse valid routing-round measurement (run 3); no new timing session planned', cache_vs_online='online val parity (C1-04) + offline re-merge of cohort raw must equal stored records'),
            budget=dict(GPU_hours=1, CPU_hours=2, artifact_GiB=3, reserve_GiB=15),
            forbidden=['training', 'threshold search/refit', 'other routing/model/checkpoint', 'score calibration/cross-class NMS/quota', 'filtering images', 'editing labels', 'deploy/serving change', 'commit/push'])
        write_json(CR/'protocol.json', p)
        write_json(RR/'protocol_lock.json', dict(at=now(), protocol_sha256=sha(CR/'protocol.json'), code=code_hashes(), cohort_metrics_seen=False, cohort_inference_started=False))
        write_json(RR/'execution_manifest.json', dict(
            at=now(), protocol_sha256=sha(CR/'protocol.json'), branch=dec['branch'],
            hashes=dict(B0=B0_SHA, NB1=NB1_SHA, gates=sha(GATES), cohort=cohort['cohort_sha256'], cohort_lock=sha(RR/'cohort_lock.json'), annotations=cohort['annotation_file']['sha256'],
                        threshold_lock=sha(RR/'threshold_lock.json'), candidate_lock=sha(RR/'candidate_lock.json'), reproduction=sha(RR/'reproduction.json')),
            steps=['C1-06 infer (GPU, once)', 'C1-07 evaluate', 'C1-08 analysis', 'C1-09 runtime/package', 'C1-10 report', 'C1-11 handoff'],
            commands=['.\\venv\\Scripts\\python.exe -m scripts.c1_verification_v1.infer', '.\\venv\\Scripts\\python.exe -m scripts.c1_verification_v1.evaluate',
                      '.\\venv\\Scripts\\python.exe -m scripts.c1_verification_v1.analysis', '.\\venv\\Scripts\\python.exe -m scripts.c1_verification_v1.package',
                      '.\\venv\\Scripts\\python.exe -m scripts.c1_verification_v1.report']))
    task('C1-05', 'DONE', f"configs/c1_verification_v1/protocol.json sha {sha(CR/'protocol.json')[:12]}; protocol_lock.json; execution_manifest.json")
    print('PROTOCOL', sha(CR/'protocol.json'), flush=True)


if __name__ == '__main__':
    main()
