from .common import *

def main():
    assert read_json(RD/'baseline_manifest.json')['status']=='PASS'
    manifest=read_json(RD/'bn_manifest.json');assert len(manifest['models'])==3 and all(m['status']=='DONE' for m in manifest['models'])
    assert read_json(RD/'bn_state_diff.json')['status']=='PASS'
    base=read_json(RD/'baseline/canvas/M1000_AplusB/metrics.json');new=read_json(RD/'canvas/M1000_BN_AplusB/metrics.json')
    old_native=[read_json(RD/'baseline/native'/f'M1000_{a}/metrics.json')['AP50'] for a in ['A','B']]
    new_native=[read_json(RD/'native'/f'M1000_BN_{a}/metrics.json')['AP50'] for a in ['A','B']]
    c=new['cohorts'];p=new['points']['0.1'];b=base['points']['0.1'];g={}
    g['native_gain_or_nodule_gain']=(sum(new_native)-sum(old_native))/2>=.05 or c['nodule']['TP']-base['cohorts']['nodule']['TP']>=4
    for k,n in [('tiny',82),('nodule',12),('atrophic_scar',144),('hypertrophic_scar',26)]:g[k+'_floor']=c[k]['TP']>=n
    g['native_A_not_drop02']=new_native[0]>=old_native[0]-.02;g['native_B_not_drop02']=new_native[1]>=old_native[1]-.02
    g['precision_drop_max01']=p['precision']>=b['precision']-.01;g['FP_increase_max5pct']=p['FP_per_canvas']<=b['FP_per_canvas']*1.05
    g['learned_state_and_evaluator']=True
    useful=all(g.values());decision='SKIP_L_BN_SIGNAL' if useful else 'RUN_L'
    remaining=10800-used('gpu')
    # Native D3 M completed in well under one hour; reserve a full hour for the one L run plus final analysis.
    if not useful and (remaining<3600 or 7200-used('cpu')<600):decision='INCOMPLETE_BUDGET'
    write_json(RD/'pre_L_decision.json',dict(at=now(),decision=decision,BN_SIGNAL_USEFUL=useful,gates=g,
        native_original=old_native,native_BN=new_native,native_mean_AP50_gain=(sum(new_native)-sum(old_native))/2,
        original_canvas=base['cohorts'],BN_canvas=c,precision_original=b['precision'],precision_BN=p['precision'],FP_original=b['FP_per_canvas'],FP_BN=p['FP_per_canvas'],
        remaining_GPU_seconds=remaining,remaining_CPU_seconds=7200-used('cpu'),reason='Locked original D4 gate applied to corrected baseline; no thresholds changed',BN_passes=3,L_runs=0))
    task(5,'DONE','pre_L_decision '+decision)
    if decision=='SKIP_L_BN_SIGNAL':
        task(6,'SKIPPED_WITH_REASON','M BN meets useful gate; no LR change under D4 design');task(7,'SKIPPED_WITH_REASON','SKIP_L_BN_SIGNAL')
    print('PRE_L',decision,'gates',g,flush=True)

if __name__=='__main__':main()
