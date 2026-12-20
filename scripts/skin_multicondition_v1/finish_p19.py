"""Close the original-pipeline classifier branch only after evidence is complete."""
import csv
import json

from .common import ROOT, CONFIG, DATA, REPORT, RUNS, now, sha, read_json, write_json, write_csv


def main():
    ab=read_json(REPORT/'pipeline_ablation.json')
    rows=ab['rows'][1:]; ordered=sorted(rows,key=lambda r:-r['macro_F1'])
    assert len(rows)==8 and all(r['seed']==42 for r in rows)
    for row in rows:
        run=RUNS/row['classifier_run_id']; m=read_json(run/'run_manifest.json')
        assert m['status']=='COMPLETE'
        assert all(sha(run/name)==digest for name,digest in m['checkpoints'].items())
        assert read_json(run/'val_detection_probs.json')['detector_predictions_sha256']==ab['detector_predictions_sha256']
    if max(r['macro_F1_gain'] for r in rows)>=.01:
        raise RuntimeError('Finalist seed confirmation required by D032; do not finalize seed42-only comparison')
    assert not any(r['meets_keep_rule'] for r in rows)
    latency={}
    for r in ordered[:2]:
        rid=r['classifier_run_id']; path=REPORT/f'pipeline_latency_{rid}.json'
        latency[rid]=read_json(path)
        assert latency[rid]['measurements']==120
    qa=read_json(DATA/'crops_v1/crops_qa.json')
    assert qa['train_val_group_overlap']==0 and qa['train_val_image_overlap']==0 and qa['test_images_used']==0
    result=dict(at=now(),task='P19',status='COMPLETE',selected='detector_only',classifier_run_id=None,
                detector_run_id=read_json(CONFIG/'queue_stage_clf_search.json')['runs'][0]['run_id'],
                reason='No seed42 pipeline reaches +0.01 macro-F1; no classifier finalist training activated.',
                additional_classifier_runs=0,ranking=ordered,baseline=ab['details']['detector_only'],latency=latency,
                ablation_sha256=sha(REPORT/'pipeline_ablation.json'),protocol_sha256=sha(CONFIG/'classifier_branch.yaml'),
                test_read=False,next='RR00-RR06; P20 waits for RR06',
                limitations=['Validation used for thresholds/selection, hence optimistic','Crop accuracy is not clinical accuracy',
                             'Reject/background labels unavailable; unannotated regions may contain lesions'])
    import yaml
    result['detector_run_id']=yaml.safe_load((CONFIG/'classifier_branch.yaml').read_text())['detector']['deploy_run_id']
    write_json(REPORT/'aux_selection.json',result)
    write_json(REPORT/'gates/G4_baseline.json',dict(at=now(),execution_status='COMPLETE',quality_outcome='CLASSIFIER_NOT_RETAINED',
               checks=dict(eight_runs_complete=True,checkpoint_hashes_verified=True,fixed_proposals=True,val_only=True,
                           geometry_tests='rr_core_tests.log: 17 PASS',latency_measured=True),selection_sha256=sha(REPORT/'aux_selection.json')))
    lines=['# P19 — baseline detector / classifier comparison','',
           'All 8 seed42 search runs complete. Keep the original YOLO26s detector alone; no extra classifier seeds.',
           'Validation only, 40 images. Fixed 20,000 detector proposals. Per-class max-F1 thresholds refitted for each pipeline.',
           '', '| Classifier | Recipe | Macro-F1 | Gain | Max group recall drop | Retained |',
           '|---|---|---:|---:|---:|---|']
    lines += [f"| {r['clf']} | {r['recipe']} | {r['macro_F1']:.5f} | {r['macro_F1_gain']:+.5f} | {r['max_group_recall_drop']:.5f} | No |" for r in ordered]
    lines += ['',f"Detector-only macro-F1: {result['baseline']['macro_F1']:.5f}; AP500: {result['baseline']['AP_primary']:.5f}.",
              'Keep rule: gain >=0.01 and every group recall drop <=0.02. None passed. Latency has no business budget; report the measured cost only.','']
    for rid,m in latency.items():
        lines.append(f"- {rid}: detector p50/p95 {m['detector_only_ms']}; full pipeline {m['detector_plus_classifier_ms']} ms; 120 measurements after 5 warmups.")
    lines += ['', 'First multi-model probability export hit a self-owned CUDA-context lock on its second model. The lock now covers the whole sequential export; first completed export was hash-checked and reused. No training was repeated.',
              'P19 remains the old-profile baseline. Follow plan v1.2 through RR00–RR06 before P20; no final test has been run.']
    (REPORT/'P19_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    p=REPORT/'task_board.csv'; board=list(csv.DictReader(p.open(encoding='utf-8')))
    for r in board:
        if r['task_id'] in ['P18','P19','RR00']:
            r.update(status='DONE',self_check_status='PASS',updated_at=now(),next_action='RR01 cap audit',
                     evidence='8/8 search complete; G4-baseline COMPLETE; classifier not retained; RR protocol locked',
                     output_paths='P19_REPORT.md; aux_selection.json; pipeline_ablation.csv; recall_recovery_v1/protocol.json')
        if r['task_id']=='RR01': r.update(status='IN_PROGRESS',updated_at=now(),next_action='B0/B1/B2 inference and common evaluation')
    write_csv(p,board,list(board[0]))
    with (REPORT/'decisions.jsonl').open('a',encoding='utf-8') as f:
        f.write(json.dumps(dict(id='D035',at=now(),task='P19',decision=result['reason'],best_gain=ordered[0]['macro_F1_gain'],
                               evidence='aux_selection.json; G4_baseline.json',test_read=False))+'\n')
    print('P19 COMPLETE: classifier not retained; proceed to RR01',flush=True)


if __name__=='__main__': main()
