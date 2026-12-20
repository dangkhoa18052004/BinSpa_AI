"""C1-09: cache vs re-merge check on the cohort (offline from stored pass-level raw), runtime/cost ledger, C1 candidate manifest.
Also records the direct visual review of the C1-08 panel (technical observations only). No new metric, no timing session."""
import numpy as np
from .common import *
from .route import routed, alone, record, tag
from scripts.post_pilot_inference_audit_v1.engine import unpack

VISUAL_NOTES = {
    'atrophic_lost': 'B0_deployed has a red same-class box on the GT; in C1 the same B0 box is no longer drawn (score between B0 0.1949 and C1 0.1974 atrophic threshold). In slot 1 an other-class (orange) box sits on the GT in C1. Not a cap or source effect.',
    'tiny_lost_open_comedo': 'Mostly NB1 has no same-class box above its 0.368 open_comedo threshold where B0 (0.137) had one; in several slots (6, 7, 9) a magenta NB1 box exists but is offset/larger than the tiny GT so IoU < 0.5. Slot 4/10: other-class box near the GT in C1.',
    'tiny_lost_closed_comedo': 'Slots 5 and 11: B0 box on GT disappears in C1 because the C1 closed_comedo threshold (0.1394) is above B0 (0.1343).',
    'tiny_gained': 'Magenta NB1 box overlaps a tiny open_comedo/papule GT that B0_deployed missed; slot 16: B0 only had other-class (orange) boxes on the GT.',
    'open_comedo_or_papule_lost': 'Slots 22-23 (papule 8-32px): B0 red box(es) on GT; C1 has no NB1 papule box above 0.328 there; other-class boxes remain nearby.',
    'general': 'Panel built by the fixed rule (no nodule/melasma/hypertrophic losses exist; carry passed to tiny). Colours: lime GT, red B0-source same class, magenta NB1 same class, orange other class. No diagnosis confirmed or changed; no relabel; GT boxes look aligned with visible lesions at this crop scale but annotation completeness is not assessed.',
}


def main():
    protected_check()
    assert_locked()
    task('C1-09', 'IN_PROGRESS', 'runtime/package')
    with session('cpu', 'C1-09_package'):
        cohort = read_json(RR/'cohort_lock.json')
        led = read_json(RR/'inference_ledger.json')
        b0r = {r['image_id']: r for r in read_jsonl(RR/'predictions/B0_predictions.jsonl')}
        c1r = {r['image_id']: r for r in read_jsonl(RR/'predictions/C1_predictions.jsonl')}
        ok_b, ok_c, raw_hash_ok = [], [], []
        for iid in cohort['image_ids']:
            meta = cohort['images'][str(iid)]
            zb, zn = UR/'raw/B0'/f'{iid}.npz', UR/'raw/NB1'/f'{iid}.npz'
            raw_hash_ok.append(sha(zb) == led['raw_files'][f'B0/{iid}.npz'] and sha(zn) == led['raw_files'][f'NB1/{iid}.npz'])
            b = unpack(np.load(zb))
            n = unpack(np.load(zn))
            s, k, c, t = alone(b)
            ok_b.append(record(iid, [meta['width'], meta['height']], s, t) == b0r[iid])
            s, k, c, t = routed(tag(b, 'B0'), tag(n, 'NB1'))
            ok_c.append(record(iid, [meta['width'], meta['height']], s, t) == c1r[iid])
        perf = read_json(OLD/'performance.json')
        gpu = read_json(RR/'gpu_sessions.json')
        cpu = read_json(RR/'cpu_sessions.json')
        inf = led['rows']
        rc = dict(at=now(), cache_vs_remerge=dict(images=len(ok_c), B0_exact=sum(ok_b), C1_exact=sum(ok_c), raw_hashes_match_ledger=all(raw_hash_ok),
                                                  method='records rebuilt from stored pass-level raw npz with the locked merge; float coordinates/scores/sources compared exactly'),
                  online_parity=dict(source='reproduction.json online_val3 (fresh GPU passes on val 6,7,8 equal stored raw and old records exactly)', all_exact=read_json(RR/'reproduction.json')['online_val3']['all_exact']),
                  cohort_inference_timing_not_latency=dict(B0_seconds_mean=float(np.mean([r['B0_seconds'] for r in inf])), NB1_seconds_mean=float(np.mean([r['NB1_seconds'] for r in inf])),
                                                           B0_passes_mean=float(np.mean([r['B0_passes'] for r in inf])), NB1_passes_mean=float(np.mean([r['NB1_passes'] for r in inf])),
                                                           note='per-model predict_image wall time inside the inference loop (no warmup, no CUDA-sync protocol, excludes merge); descriptive only, NOT a latency claim'),
                  latency_reference=dict(source=str(OLD/'performance.json'), method=perf['method'], B0=perf['B0_alone'], C1=perf['B0+NB1_routed'], ratio_p50=perf['ratio_p50'], ratio_p95=perf['ratio_p95'],
                                         VRAM_after_both_loaded_GiB=perf['VRAM_after_both_loaded_GiB'], new_timing_session=False,
                                         reason='valid routing-round run 3 (GPU free, interleaved, warmup 5, CUDA sync) reused per plan; no extra session needed'),
                  cost=dict(GPU_hours=sum(r.get('seconds', 0) for r in gpu)/3600, CPU_hours=sum(r.get('seconds', 0) for r in cpu)/3600, storage=storage(),
                            limits=dict(GPU_hours=1, CPU_hours=2, artifact_GiB=3, reserve_GiB=15)))
        write_json(RR/'runtime_check.json', rc)
        th = read_json(RR/'threshold_lock.json')
        write_json(RR/'candidate_manifest.json', dict(
            at=now(), candidate='C1 (B0 + NB1 class routing)', status='RESEARCH_CANDIDATE_NOT_PROMOTED', serving_changed=False, weights_copied=False,
            checkpoints=read_json(RR/'candidate_lock.json')['checkpoints'], routing=read_json(RR/'candidate_lock.json')['routing'],
            thresholds=dict(C1_valfit=th['policies']['C1_valfit']['vector'], source=th['policies']['C1_valfit']['primary_source']),
            pipeline=read_json(CR/'protocol.json')['merge'], profile=read_json(CR/'protocol.json')['inference']['profile'],
            code=dict(route=dict(path='scripts/c1_verification_v1/route.py', sha256=sha(CODE/'route.py')), engine=dict(path='scripts/post_pilot_inference_audit_v1/engine.py', sha256=sha(ROOT/'scripts/post_pilot_inference_audit_v1/engine.py'))),
            reproduction=dict(val_offline=read_json(RR/'reproduction.json')['offline_pass'], val_online3=read_json(RR/'reproduction.json')['online_val3']['all_exact'],
                              cohort_cache_vs_remerge=f'{sum(ok_c)}/{len(ok_c)}'),
            cost=dict(latency_ratio_p50=perf['ratio_p50'], latency_ratio_p95=perf['ratio_p95'], passes_per_image=perf['B0+NB1_routed']['passes_per_image'], VRAM_both_GiB=perf['VRAM_after_both_loaded_GiB']),
            evidence=dict(val='development (routing chosen after viewing val)', cohort=read_json(RR/'branch_decision.json')['evidence_type'], gate_aggregate=read_json(RR/'gates.json')['aggregate'])))
        vr = read_json(RR/'visual_review.json')
        vr.update(status='REVIEWED', reviewed_at=now(), reviewer='agent (direct view of panel image; technical only)', notes=VISUAL_NOTES)
        write_json(RR/'visual_review.json', vr)
    task('C1-08', 'DONE', 'GT_transitions.csv, per_group.csv, paired_bootstrap.json, analysis.json, panel/, visual_review.json (reviewed)')
    ok = all(ok_b) and all(ok_c) and all(raw_hash_ok)
    task('C1-09', 'DONE' if ok else 'BLOCKED', f"runtime_check.json (re-merge exact B0 {sum(ok_b)}/45, C1 {sum(ok_c)}/45), candidate_manifest.json; latency reused from routing run 3")
    print('PACKAGE', sum(ok_b), sum(ok_c), all(raw_hash_ok), rc['cost'], flush=True)


if __name__ == '__main__':
    main()
